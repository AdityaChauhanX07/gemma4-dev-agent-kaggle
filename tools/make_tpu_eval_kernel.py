#!/usr/bin/env python3
"""Generate a TPU eval kernel: vLLM-TPU serves the bf16 QAT model on the TPU VM, the official harness runs our
bundles against it (external-server mode, harness-only install in a Python 3.12 venv).

python3 tools/make_tpu_eval_kernel.py --slug g4a-tpu-31b-q1 --model 31b --bundle a=bundles/X --bundle b=bundles/Y \
    --n-tasks 12 --seed 11 --concurrency 2 --time-scale 1.0 --max-hours 3
Quality comparisons only: TPU timing does not transfer to the scorer's 4x L4.
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_eval_kernel import MODELS, ROOT, USER, read_bundle  # noqa: E402

BF16 = {"31b": "gemma-4-31b-it-qat-q4_0-unquantized", "e4b": "gemma-4-e4b-it-qat-q4_0-unquantized"}
L4_DECODE = {"31b": 36.4, "e4b": 98.0}   # scorer single-stream decode tok/s, 4x L4 w4a16 (g4a-measure)
TP = {"31b": 8, "e4b": 2}   # E4B bf16 (~16 GB with per-layer embeddings) does not fit one 16 GB v5e chip; 2 KV heads -> TP 2

RUN_EVAL = r'''


def calibrate(conc: int) -> float:
    """Per-stream decode speed at the eval's concurrency vs the scorer's single-stream speed on 4x L4 (w4a16):
    the time cap is scaled so the agent gets about the scorer's token budget (floor 0.75 keeps tool time unsqueezed)."""
    rates: list = []

    def one(i: int) -> None:
        rr, ss = post({"model": SERVED, "temperature": 0.0, "max_tokens": 384, "ignore_eos": True,
                       "messages": [{"role": "user", "content": f"Essay {i}: write at length about rivers."}],
                       "chat_template_kwargs": {"enable_thinking": False}})
        rates.append(rr["usage"]["completion_tokens"] / max(ss, 1e-6))
    rounds = []
    for _ in range(2):   # the first round may include compilation for this batch shape; keep the second
        rates.clear()
        th = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
        [x.start() for x in th]
        [x.join() for x in th]
        rounds.append(round(sum(rates) / max(len(rates), 1), 1))
    d = rounds[-1]
    scale = round(min(3.0, max(0.75, L4_DECODE / max(d, 1e-6))), 2)
    RES["stages"]["calibration"] = {"concurrency": conc, "per_stream_tok_s_rounds": rounds,
                                    "l4_single_stream_tok_s": L4_DECODE, "time_scale": scale}
    log("calibration: per-stream", rounds, "tok/s at concurrency", conc, "-> time_scale", scale)
    save()
    return scale


def run_eval(scale: float) -> None:
    uv = sh("command -v uv || echo ~/.local/bin/uv").splitlines()[-1]
    log("harness venv:", sh(f"{uv} venv /tmp/hv --seed --python 3.12 2>&1 | tail -2", timeout=900))
    # the wheelhouse is an overlay for the scorer's GPU image (installed --no-deps): give the fresh venv the harness's
    # third-party deps first, pinned to the versions of the local rig where this mode was tested (no torch/CUDA)
    pathlib.Path("/tmp/hv_reqs.txt").write_text(HV_REQS)
    log("harness deps:", sh(f"{uv} pip install --python /tmp/hv/bin/python -r /tmp/hv_reqs.txt 2>&1 | tail -3",
                            timeout=1800))
    pathlib.Path("/tmp/g4a_eval.py").write_text(EVAL_SOURCE)
    env = {**os.environ, "G4A_HARNESS_ONLY": "1", "G4A_TIME_SCALE": str(scale)}
    p = subprocess.Popen(["/tmp/hv/bin/python", "/tmp/g4a_eval.py"], env=env)
    try:
        p.wait(timeout=(MAX_HOURS + 1.0) * 3600)   # hard stop: never let a stuck eval burn the TPU session
    except subprocess.TimeoutExpired:
        log("eval did not exit in time; killing it")
        p.kill()
        p.wait()
    log("eval exit code", p.returncode)


if __name__ == "__main__":
    srv = None
    try:
        mdir = stage1()
        stage2()
        srv = stage3(mdir)
        try:
            stage4()   # the spike's request checks (speed, tool call, thinking budget), recorded in tpu_spike.json
        except Exception as e:  # noqa: BLE001
            log("checks failed (continuing to the eval):", repr(e)[:500])
            RES["stages"]["checks_error"] = repr(e)[:2000]
            save()
        try:
            scale = calibrate(CONCURRENCY)
        except Exception as e:  # noqa: BLE001
            scale = 1.0
            log("calibration failed, time_scale 1.0:", repr(e)[:500])
        run_eval(scale)
    except BaseException as e:  # noqa: BLE001
        log("ERROR", repr(e)[:2000])
    finally:
        if srv is not None:
            srv.kill()
        save()
        log("done")
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--model", required=True, choices=sorted(BF16))
    ap.add_argument("--bundle", action="append", required=True, help="name=path")
    ap.add_argument("--n-tasks", type=int, default=12)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--ids", default="")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--sets", default="", help='JSON list of task sets, e.g. [{"source":"fresh","split":"issue","n":20,"max_per_repo":3}]')
    ap.add_argument("--extra-dataset", action="append", default=[])
    a = ap.parse_args()
    bundles = {}
    for spec in a.bundle:
        name, path = spec.split("=", 1)
        bundles[name] = read_bundle(ROOT / path)
    if a.sets:
        tasks = {"sets": json.loads(a.sets)}
    else:
        tasks = {"ids": [i for i in a.ids.split(",") if i]} if a.ids else {"n": a.n_tasks, "seed": a.seed}
    served = MODELS[a.model]
    run_config = {"model": served, "tasks": tasks, "concurrency": a.concurrency, "time_scale": a.time_scale,
                  "max_hours": a.max_hours, "interleave": True,
                  "external_server": {"url": "http://127.0.0.1:8000/v1", "served": served}}
    eval_source = ((ROOT / "g4a" / "eval_runner.py").read_text()
                   + "\n\nRUN_CONFIG = json.loads(" + repr(json.dumps(run_config)) + ")\nBUNDLES = json.loads("
                   + repr(json.dumps(bundles)) + ")\n"
                   + "RUN_CONFIG['time_scale'] = float(os.environ.get('G4A_TIME_SCALE') or RUN_CONFIG['time_scale'])\n"
                   + "\nif __name__ == '__main__':\n    main(RUN_CONFIG, BUNDLES)\n")
    compile(eval_source, "g4a_eval.py", "exec")
    reqs = (ROOT / "g4a" / "tpu_harness_reqs.txt").read_text()
    assert "litellm==" in reqs and "torch==" not in reqs
    head = (f"SERVED = {served!r}\nMODEL_DIRNAME = {BF16[a.model]!r}\nTP = {TP[a.model]}\n"
            f"L4_DECODE = {L4_DECODE[a.model]}\nCONCURRENCY = {a.concurrency}\nMAX_HOURS = {a.max_hours}\n"
            "HV_REQS = " + repr(reqs) + "\nEVAL_SOURCE = " + repr(eval_source) + "\n")
    spike = (ROOT / "g4a" / "tpu_spike.py").read_text()
    spike = spike.split('\nif __name__ == "__main__":')[0]
    # keep `from __future__` first: put our constants right after the module docstring/imports
    marker = "T0 = time.time()"
    assert marker in spike
    script = spike.replace(marker, head + marker, 1) + RUN_EVAL
    compile(script, "run.py", "exec")
    out = ROOT / "kaggle" / a.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(script)
    meta = {"id": f"{USER}/{a.slug}", "title": a.slug.replace("-", " ").title(), "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": True,
            "enable_internet": True, "machine_shape": "TpuV5E8",
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse",
                                "zbigniewkirchner/gemma-4-agent-local-eval-pythons",
                                "zbigniewkirchner/gemma-4-agent-local-eval-wheels", *a.extra_dataset],
            "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [],
            "model_sources": [f"google/gemma-4/Transformers/{BF16[a.model]}/2"]}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: model={a.model} (bf16 QAT, TP={TP[a.model]}) bundles={list(bundles)} tasks={tasks}")


if __name__ == "__main__":
    main()
