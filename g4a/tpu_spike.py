"""TPU feasibility spike: can Kaggle's TPU v5e-8 serve Gemma 4 31B (bf16 QAT weights) with vLLM's TPU backend
and the scorer's parsers (gemma4 tool-call + reasoning), and how fast is it?

Stages: 1 environment probe, 2 install vllm-tpu into its own venv (internet on), 3 `vllm serve` with TP=8,
4 request checks (chat, decode speed, tool call, thinking budget, 4 concurrent streams). Results: tpu_spike.json.
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

T0 = time.time()
OUT = pathlib.Path("/kaggle/working")
RES: dict = {"stages": {}}
SERVED = globals().get("SERVED", "gemma-4-31b-it-qat-w4a16-ct")
MODEL_DIRNAME = globals().get("MODEL_DIRNAME", "gemma-4-31b-it-qat-q4_0-unquantized")
TP = globals().get("TP", 8)
PORT = 8000


def log(*a) -> None:
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def sh(cmd: str, timeout: float | None = None) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"(timeout after {timeout}s)"


def save() -> None:
    (OUT / "tpu_spike.json").write_text(json.dumps(RES, indent=1, default=str))


def stage1() -> pathlib.Path:
    env = {"python": sys.version.split()[0], "nproc": sh("nproc"), "mem": sh("free -g | sed -n 2p"),
           "disk": sh("df -h /kaggle/working /tmp | tail -2"),
           "pkgs": sh("pip list 2>/dev/null | grep -iE 'jax|torch|vllm|libtpu|tpu|uv ' | head -20"),
           "tpu": sh("python3 -c 'import jax; print(jax.devices())'", timeout=300)[-1500:]}
    for k, v in env.items():
        log(f"{k}: {v}")
    cfgs = glob.glob(f"/kaggle/input/**/{MODEL_DIRNAME}/**/config.json", recursive=True)
    env["model_configs"] = cfgs
    RES["stages"]["env"] = env
    save()
    assert cfgs, "bf16 31B model not attached"
    return pathlib.Path(cfgs[0]).parent


def stage2() -> str:
    t = time.time()
    out = sh(f"{sys.executable} -m pip install -q uv 2>&1 | tail -3", timeout=600)
    uv = sh("command -v uv || echo ~/.local/bin/uv").splitlines()[-1]
    out += "\n" + sh(f"{uv} venv /tmp/vt --python 3.12 2>&1 | tail -3", timeout=900)
    out += "\n" + sh(f"{uv} pip install --python /tmp/vt/bin/python vllm-tpu 2>&1 | tail -15", timeout=2400)
    ver = sh("/tmp/vt/bin/python -c 'import vllm, sys; print(vllm.__version__)' 2>&1 | tail -2", timeout=600)
    tpu_inf = sh("/tmp/vt/bin/python -m pip show tpu-inference 2>/dev/null | head -3; "
                 "/tmp/vt/bin/python -c 'import tpu_inference; print(\"tpu_inference ok\")' 2>&1 | tail -1", timeout=600)
    RES["stages"]["install"] = {"seconds": round(time.time() - t), "log_tail": out[-3000:], "vllm": ver, "tpu_inference": tpu_inf}
    log("install:", round(time.time() - t), "s | vllm", ver, "|", tpu_inf.replace("\n", " "))
    save()
    assert os.path.exists("/tmp/vt/bin/vllm"), "vllm-tpu install failed"
    return ver


def start_server(mdir: pathlib.Path, with_reasoning_cfg: bool) -> subprocess.Popen:
    cmd = ["/tmp/vt/bin/vllm", "serve", str(mdir), "--served-model-name", SERVED, "--tensor-parallel-size", str(TP),
           "--max-model-len", "32768", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
           "--reasoning-parser", "gemma4", "--host", "127.0.0.1", "--port", str(PORT), "--dtype", "bfloat16"]
    if with_reasoning_cfg:
        cmd += ["--reasoning-config", json.dumps({"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"})]
    logf = open(OUT / f"vllm_tpu_{int(with_reasoning_cfg)}.log", "w")
    log("starting:", " ".join(cmd[:4]), "... reasoning_config =", with_reasoning_cfg)
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env={**os.environ, "VLLM_NO_USAGE_STATS": "1"})


def wait_ready(p: subprocess.Popen, limit_s: float) -> bool:
    import urllib.request
    t = time.time()
    while time.time() - t < limit_s:
        if p.poll() is not None:
            return False
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(10)
    return False


def stage3(mdir: pathlib.Path) -> subprocess.Popen:
    t = time.time()
    for with_cfg in (True, False):
        p = start_server(mdir, with_cfg)
        ok = wait_ready(p, 45 * 60)
        tail = sh(f"tail -c 2500 {OUT}/vllm_tpu_{int(with_cfg)}.log")
        if ok:
            RES["stages"]["serve"] = {"seconds": round(time.time() - t), "reasoning_config": with_cfg,
                                      "kv_lines": sh(f"grep -iE 'KV cache|concurrency|HBM|memory' {OUT}/vllm_tpu_{int(with_cfg)}.log | tail -8")}
            log("server up in", round(time.time() - t), "s; reasoning_config =", with_cfg)
            save()
            return p
        log("server failed (reasoning_config =", with_cfg, "):", tail[-1200:])
        RES["stages"].setdefault("serve_failures", []).append({"reasoning_config": with_cfg, "tail": tail})
        save()
        p.kill()
        time.sleep(20)
    raise SystemExit("server did not start")


def post(body: dict, timeout: float = 600) -> tuple[dict, float]:
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), time.time() - t


def stage4() -> None:
    checks = {}
    base = {"model": SERVED, "temperature": 0.0}
    r, s = post({**base, "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 4,
                 "chat_template_kwargs": {"enable_thinking": False}})
    checks["first_request_s"] = round(s, 1)
    for n in (64, 512):
        r, s = post({**base, "messages": [{"role": "user", "content": "Write a long story about a lighthouse keeper."}],
                     "max_tokens": n, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})
        out = r["usage"]["completion_tokens"]
        checks[f"decode_{n}"] = {"tokens": out, "s": round(s, 2), "tok_per_s": round(out / max(s, 1e-6), 1)}
    tools = [{"type": "function", "function": {"name": "run_command", "description": "Run a shell command.",
                                               "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                              "required": ["command"]}}},
             {"type": "function", "function": {"name": "edit_file", "description": "Replace text in a file.",
                                               "parameters": {"type": "object", "properties": {
                                                   "filepath": {"type": "string"}, "old_string": {"type": "string"},
                                                   "new_string": {"type": "string"}},
                                                   "required": ["filepath", "old_string", "new_string"]}}}]
    r, s = post({**base, "tools": tools, "tool_choice": "auto", "max_tokens": 300,
                 "messages": [{"role": "user", "content": "In file pkg/m.py replace the line `    return len(o)` with "
                                                          "`    return len(o) if o is not None else 0`. Use a tool."}],
                 "chat_template_kwargs": {"enable_thinking": False}})
    msg = r["choices"][0]["message"]
    checks["tool_call"] = {"s": round(s, 1), "tool_calls": msg.get("tool_calls"), "content": (msg.get("content") or "")[:300]}
    try:
        r, s = post({**base, "temperature": 0.6, "max_tokens": 1500, "thinking_token_budget": 128,
                     "messages": [{"role": "user", "content": "Is 9.11 bigger than 9.9? Think, then answer in one word."}],
                     "chat_template_kwargs": {"enable_thinking": True}})
        m = r["choices"][0]["message"]
        checks["thinking_budget_128"] = {"s": round(s, 1), "completion_tokens": r["usage"]["completion_tokens"],
                                         "reasoning_chars": len(m.get("reasoning_content") or m.get("reasoning") or ""),
                                         "content": (m.get("content") or "")[:200]}
    except Exception as e:  # noqa: BLE001
        checks["thinking_budget_128"] = {"error": str(e)[:500]}
    res = []

    def one(i: int) -> None:
        rr, ss = post({**base, "messages": [{"role": "user", "content": f"Story {i}: a long tale about a robot."}],
                       "max_tokens": 400, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False}})
        res.append((rr["usage"]["completion_tokens"], ss))
    t = time.time()
    th = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    [x.start() for x in th]
    [x.join() for x in th]
    wall = time.time() - t
    checks["concurrent4"] = {"wall_s": round(wall, 1), "aggregate_tok_per_s": round(sum(r[0] for r in res) / wall, 1)}
    long_prompt = "lorem ipsum dolor sit amet " * 2500
    r, s = post({**base, "messages": [{"role": "user", "content": long_prompt + "\nSummarize in 3 words."}],
                 "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": False}})
    checks["prefill"] = {"prompt_tokens": r["usage"]["prompt_tokens"], "s": round(s, 1),
                         "tok_per_s": round(r["usage"]["prompt_tokens"] / max(s, 1e-6))}
    RES["stages"]["checks"] = checks
    for k, v in checks.items():
        log(k, json.dumps(v, default=str)[:400])
    save()


if __name__ == "__main__":
    p = None
    try:
        mdir = stage1()
        stage2()
        p = stage3(mdir)
        stage4()
        RES["ok"] = True
    except BaseException as e:  # noqa: BLE001
        RES["error"] = repr(e)[:2000]
        log("ERROR", repr(e)[:2000])
    finally:
        RES["elapsed_s"] = round(time.time() - T0)
        save()
        if p is not None:
            p.kill()
        log("done")
