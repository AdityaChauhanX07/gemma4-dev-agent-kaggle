"""G4A scorer-faithful evaluation runner for Kaggle 4x L4.

Runs one or more agent bundles on a task set with the OFFICIAL swegemma Evaluator (agent phase + verification),
the scorer's vLLM settings, compaction and context-cache configs, inside scorer-like sandboxes.

The scorer-like sandbox (clean per-task venv on CPython 3.13 with the competition wheels, pytest 8.4.2, the two
shims, and per-task calibration for the old public tasks) is adapted from Zbigniew Kirchner's Apache-2.0 notebooks
"Gemma 4 Agent: Run Your Agent Locally" / "Do Gold Patches Pass Locally?" and uses his public datasets
`gemma-4-agent-local-eval-pythons` and `gemma-4-agent-local-eval-wheels`. Changes here: concurrency-safe task
tracking (ContextVar), concurrent task execution with time-cap scaling, result export.

This file is embedded into a generated Kaggle script together with RUN_CONFIG and BUNDLES (see tools/make_eval_kernel.py).
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import glob
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import traceback
import zipfile

T0 = time.time()
OUT = pathlib.Path("/kaggle/working")


def log(*a) -> None:
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ environment + harness install
def install_harness() -> pathlib.Path:
    for k, v in {"TRANSFORMERS_NO_TF": "1", "TRANSFORMERS_NO_FLAX": "1", "TRANSFORMERS_OFFLINE": "1",
                 "VLLM_NO_USAGE_STATS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                 "VLLM_ENGINE_READY_TIMEOUT_S": "1200", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
                 "NCCL_DEBUG": "WARN", "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_TELEMETRY": "False",
                 "LITELLM_LOG": "WARNING", "OPENAI_API_KEY": "EMPTY", "LOCAL_API_KEY": "EMPTY",
                 "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OTEL_SDK_DISABLED": "true"}.items():
        os.environ.setdefault(k, v)
    wheelhouse = pathlib.Path(glob.glob("/kaggle/input/**/adk_submission-*.whl", recursive=True)[0]).parent
    for pth in glob.glob("/usr/local/lib/python*/*-packages/*cutlass*.pth"):
        try:
            os.unlink(pth)
        except OSError:
            pass
    tmp = pathlib.Path("/tmp/wheelhouse")
    tmp.mkdir(exist_ok=True)
    for w in wheelhouse.glob("*.whl"):
        if "cutlass" in w.name.lower():
            continue
        name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
        if not (tmp / name).exists():
            os.symlink(w, tmp / name)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall",
                    *map(str, tmp.glob("*.whl"))], check=True)
    log("harness installed")
    return wheelhouse


# ------------------------------------------------------------------ scorer-like sandbox (adapted, see header)
COMP: pathlib.Path
EXTRA: pathlib.Path
PYDS: pathlib.Path
WHEELS: dict = {}
OWN = {"fastapi/fastapi": "fastapi", "Textualize/rich": "rich", "psf/requests": "requests", "encode/httpx": "httpx"}
ONLY_FOR = {"pytest_httpbin": {"psf/requests"}, "httpbin": {"psf/requests"}, "flasgger": {"psf/requests"},
            "brotlicffi": {"psf/requests", "encode/httpx"}, "brotli": {"encode/httpx"}, "zstandard": {"encode/httpx"}}
CALIBRATION = {
    "rich_3064": {"pygments": "2.15.1"}, "rich_3130": {"pygments": "2.15.1"}, "rich_3296": {"pygments": "2.16.1"},
    "rich_3469": {"pygments": "2.18.0"}, "rich_3782": {"pygments": "2.19.2"}, "rich_4070": {"pygments": "2.19.2"},
    "rich_4079": {"pygments": "2.20.0"},
    "requests_6589": {"werkzeug": "2.3.8", "flask": "2.3.3"}, "requests_6592": {"werkzeug": "2.3.8", "flask": "2.3.3"},
    "requests_6629": {"werkzeug": "2.3.8", "flask": "2.3.3"},
}
TASK_PYTHON = {"requests_6757": "cp312", "rich_3472": "cp312"}
ASYNC_TESTS = {"fastapi_15745", "fastapi_15763", "fastapi_15785"}
NO_CERT_TIME = {"requests_6757"}
SHIMS = pathlib.Path("/kaggle/working/shims")
CURRENT_TASK: contextvars.ContextVar[str | None] = contextvars.ContextVar("current_task", default=None)
CURRENT_SOURCE: contextvars.ContextVar[str] = contextvars.ContextVar("current_source", default="dev")
OOD: dict = {}   # 'run': OodRun, 'install': patched installer
_LOCK = threading.Lock()
PYTHONS: dict = {}
IMAGE_FOLDERS: dict = {}


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def wheel_fits(wheel: pathlib.Path, tag: str) -> bool:
    py, abi, plat = wheel.name[:-4].split("-")[-3:]
    if plat != "any" and "linux" not in plat:
        return False
    if abi == "abi3":
        return int(py.split(".")[0][2:]) <= int(tag[2:])
    return any(t.startswith("py3") for t in py.split(".")) or tag in py.split(".")


def init_sandbox_support() -> None:
    global COMP, EXTRA, PYDS
    COMP = pathlib.Path(glob.glob("/kaggle/input/**/tasks.jsonl", recursive=True)[0]).parent
    EXTRA = pathlib.Path(glob.glob("/kaggle/input/**/inline_snapshot-*.whl", recursive=True)[0]).parent
    PYDS = pathlib.Path(glob.glob("/kaggle/input/**/cpython-3.13-linux.tgz.bin", recursive=True)[0]).parent
    from packaging.version import Version
    for w in [*(COMP / "wheels").glob("*.whl"), *EXTRA.glob("*.whl"), *PYDS.glob("*.whl")]:
        name, ver = w.name.split("-")[:2]
        try:
            WHEELS.setdefault(norm(name), []).append((Version(ver), w))
        except Exception:  # noqa: BLE001
            pass
    PYTHONS[f"cp{sys.version_info.major}{sys.version_info.minor}"] = pathlib.Path(sys.executable)
    (SHIMS / "swe_async_shim-0.1.dist-info").mkdir(parents=True, exist_ok=True)
    (SHIMS / "swe_async_shim-0.1.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: swe-async-shim\nVersion: 0.1\n")
    (SHIMS / "swe_async_shim-0.1.dist-info" / "entry_points.txt").write_text(
        "[pytest11]\nswe_async_shim = swe_async_shim\n")
    (SHIMS / "swe_async_shim.py").write_text(
        "import asyncio, inspect\nimport pytest\n\n\n@pytest.hookimpl(tryfirst=True)\ndef pytest_pyfunc_call(pyfuncitem):\n"
        "    if inspect.iscoroutinefunction(pyfuncitem.obj):\n"
        "        asyncio.run(pyfuncitem.obj(**{a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}))\n"
        "        return True\n")
    (SHIMS / "swe_no_cert_time.py").write_text(
        "import ssl\n_new = ssl.SSLContext.__new__\n\n\ndef _new_no_time(cls, *args, **kwargs):\n"
        "    ctx = _new(cls, *args, **kwargs)\n    ctx.verify_flags |= 0x200000\n    return ctx\n\n\n"
        "ssl.SSLContext.__new__ = staticmethod(_new_no_time)\n")


def python_exe(tag: str) -> pathlib.Path:
    with _LOCK:
        if tag not in PYTHONS:
            ver = f"{tag[2]}.{tag[3:]}"
            dest = pathlib.Path(f"/kaggle/working/py{tag}")
            if not (dest / "python" / "bin" / f"python{ver}").exists():
                with tarfile.open(PYDS / f"cpython-{ver}-linux.tgz.bin", "r:gz") as t:
                    t.extractall(dest)
            PYTHONS[tag] = dest / "python" / "bin" / f"python{ver}"
        return PYTHONS[tag]


_KEY_LOCKS: dict = {}


def image_folder(repo: str, tag: str):
    with _LOCK:
        key_lock = _KEY_LOCKS.setdefault((repo, tag), threading.Lock())
    with key_lock:   # one build per (repo, python); concurrent tasks wait for it
        with _LOCK:
            if (repo, tag) in IMAGE_FOLDERS:
                return IMAGE_FOLDERS[(repo, tag)]
        return _build_image_folder(repo, tag)


def _build_image_folder(repo: str, tag: str):
    chosen = {}
    for name, options in WHEELS.items():
        options = [(v, w) for v, w in options if wheel_fits(w, tag)]
        if not options or name == OWN.get(repo) or (name in ONLY_FOR and repo not in ONLY_FOR[name]):
            continue
        from_comp = [(v, w) for v, w in options if w.parent == COMP / "wheels"]
        if name in ("pytest", "pytest_timeout"):
            pick = [w for v, w in options if str(v) in ("8.4.2", "2.1.0")]
            if pick:
                chosen[name] = pick[0]
        elif from_comp:
            chosen[name] = max(from_comp)[1]
        elif name != "pygments":
            chosen[name] = max(options)[1]
    folder = pathlib.Path(f"/kaggle/working/image_{OWN.get(repo, norm(repo))}_{tag}")
    shutil.rmtree(folder, ignore_errors=True)
    subprocess.run([str(python_exe(tag)), "-m", "pip", "install", "-q", "--no-index", "--no-deps",
                    "--ignore-requires-python", "--target", str(folder), *map(str, chosen.values())])
    for shim in ("imp.py", "telnetlib.py"):
        shutil.copy(COMP / "docker" / shim, folder / shim)
    with _LOCK:
        IMAGE_FOLDERS[(repo, tag)] = (folder, chosen)
    return IMAGE_FOLDERS[(repo, tag)]


def poetry_to_pep440(spec) -> str:
    spec = spec if isinstance(spec, str) else spec.get("version", "")
    m = re.fullmatch(r"\^(\d+)(\.\d+)?(\.\d+)?", spec.strip())
    return f">={spec.strip()[1:]},<{int(m.group(1)) + 1}" if m else ("" if spec.strip() == "*" else spec)


def snapshot_versions(workspace: str, repo: str, tag: str, chosen: dict) -> dict:
    from packaging.requirements import Requirement
    try:
        data = tomllib.loads(pathlib.Path(workspace, "pyproject.toml").read_text())
    except Exception:  # noqa: BLE001
        data = {}
    queue = list(data.get("project", {}).get("dependencies", []))
    queue += [n + poetry_to_pep440(s) for n, s in data.get("tool", {}).get("poetry", {}).get("dependencies", {}).items()
              if n != "python"]
    picks, seen = {}, set()
    while queue:
        try:
            req = Requirement(queue.pop(0))
        except Exception:  # noqa: BLE001
            continue
        key = norm(req.name)
        if key in seen or key == OWN.get(repo) or (req.marker and not req.marker.evaluate({"extra": ""})):
            continue
        seen.add(key)
        options = [(v, w) for v, w in WHEELS.get(key, []) if wheel_fits(w, tag) and req.specifier.contains(v, prereleases=True)
                   and not (key in ONLY_FOR and repo not in ONLY_FOR[key])]
        if options:
            best = max(options)[1]
            if best != chosen.get(key):
                picks[key] = best
            with zipfile.ZipFile(best) as z:
                meta = next(n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
                queue += [ln.split(":", 1)[1].strip() for ln in z.read(meta).decode().splitlines()
                          if ln.startswith("Requires-Dist:")]
    return picks


def setup_sandbox(docker, sandbox_id, repo="", **kwargs) -> None:
    """Replaces swegemma's install_test_dependencies (a no-op in notebooks) for agent and grading sandboxes."""
    if CURRENT_SOURCE.get() == "ood45":
        return OOD["install"](docker, sandbox_id, repo, fast_path=kwargs.get("fast_path", True),
                              config=kwargs.get("config"))
    task = CURRENT_TASK.get()
    tag = TASK_PYTHON.get(task, "cp313")
    site = pathlib.Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
    host_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if tag != host_tag:
        venv = site.parents[2]
        subprocess.run([str(python_exe(tag)), "-m", "venv", "--clear", "--without-pip", str(venv)], check=True)
        site = next(venv.glob("lib/python3*/site-packages"))
    workspace = docker.exec(sandbox_id, "pwd").stdout.strip()
    folder, chosen = image_folder(repo, tag)
    (site / "00_src.pth").write_text(f"{workspace}/src\n")
    (site / "01_image.pth").write_text(f"{folder}\n")
    (site / "zz_workspace_paths.pth").write_text(
        "\n".join(str(p) for p in pathlib.Path(workspace).iterdir() if p.is_dir() and not p.name.startswith(".")) + "\n")
    if task in ASYNC_TESTS:
        (site / "02_async.pth").write_text(f"{SHIMS}\n")
    if task in NO_CERT_TIME:
        (site / "03_no_cert_time.pth").write_text(
            f"import sys; sys.path.insert(0, {str(SHIMS)!r}); import swe_no_cert_time\n")
    picks = snapshot_versions(workspace, repo, tag, chosen)
    for name, ver in CALIBRATION.get(task, {}).items():
        cands = [w for v, w in WHEELS.get(name, []) if str(v) == ver and wheel_fits(w, tag)]
        if cands:
            picks[name] = cands[0]
    if picks:
        subprocess.run([str(python_exe(tag)), "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--upgrade",
                        "--ignore-requires-python", "--target", str(site), *map(str, picks.values())])


# ------------------------------------------------------------------ bundles, server, evaluation
def materialize_bundles(bundles: dict) -> dict:
    out = {}
    for name, files in bundles.items():
        folder = OUT / "bundles" / name
        shutil.rmtree(folder, ignore_errors=True)
        for rel, b64 in files.items():
            p = folder / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(base64.b64decode(b64))
        out[name] = folder
    return out


def start_server(model_name: str, bundle_dirs: list[pathlib.Path]):
    import torch
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
    mpath = pathlib.Path(glob.glob(f"/kaggle/input/**/{model_name}/**/config.json", recursive=True)[0]).parent
    manifest = None
    amap = {}
    for b in bundle_dirs:   # at most one adapter-bearing bundle per run
        m = discover_adapters(str(b), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
        if getattr(m, "adapters", None):
            manifest, amap = m, m.adapters
    ranks = [r for info in amap.values() if (r := getattr(info, "rank", None))]
    extra = ()
    if model_name == "gemma-4-12b-it-qat-w4a16-ct":
        extra = ("--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}')
    cfg = VllmConfig(model=str(mpath), port=8000, host="127.0.0.1", tool_call_parser="gemma4", reasoning_parser="gemma4",
                     max_model_len=32768, dtype="bfloat16" if torch.cuda.is_bf16_supported() else "auto",
                     gpu_memory_utilization=0.90, enable_auto_tool_choice=True, enable_lora=bool(amap),
                     max_loras=max(1, len(amap)), max_lora_rank=max(ranks) if ranks else 128,
                     scheduler_reserve_full_isl=False, tensor_parallel_size=4, startup_timeout=60 * 20, extra_args=extra)
    server = VllmServer(cfg, adapter_manifest=manifest)
    t = time.time()
    server.start()
    log(f"vLLM up in {time.time() - t:.0f}s")
    registry = server.create_model_registry(aliases=[model_name], model_prefix="openai/", api_key="EMPTY")
    return server, registry, manifest


def init_ood45() -> None:
    hits = glob.glob("/kaggle/input/**/ood45_harness.py", recursive=True)
    assert hits, "OOD-45 dataset not attached"
    tools = pathlib.Path(hits[0]).parent
    sys.path.insert(0, str(tools))
    import ood45_harness as ood
    run = ood.setup(tools.parent)
    from swegemma.harness import container_setup as cs
    OOD["run"], OOD["install"] = run, cs.install_test_dependencies
    log(f"OOD-45 ready: {len(run.tasks)} tasks, wheel set {run.wheel_set}")


def _pick(ids: list, spec: dict) -> list:
    if spec.get("ids"):
        return [i for i in spec["ids"] if i in set(ids)]
    ids = sorted(ids)
    random.Random(spec.get("seed", 0)).shuffle(ids)
    return ids[: spec.get("n", len(ids))]


MOCK_SOURCE = ""   # filled by the kernel generator in mock mode


def start_mock(model_name: str, policy: str):
    """CPU-only validation: an embedded scripted OpenAI-compatible model instead of vLLM (e.g. policy 'gold')."""
    from adk_submission import ModelRegistry
    from google.adk.models.lite_llm import LiteLlm
    mod_path = OUT / "mock_llm.py"
    mod_path.write_text(MOCK_SOURCE)
    sys.path.insert(0, str(OUT))
    import mock_llm
    tasks_files = [str(COMP / "tasks.jsonl")] + ([str(OOD["run"].ood_dir / "tasks.jsonl")] if "run" in OOD else [])
    merged = OUT / "mock_tasks.jsonl"
    with open(merged, "w") as f:
        for tf in tasks_files:
            for line in open(tf):
                f.write(line if line.endswith("\n") else line + "\n")
    if "run" in OOD:   # the agent sees the rewritten statement (g1); make the mock able to match it
        with open(merged, "a") as f:
            for iid, pair in OOD["run"].tasks.items():
                f.write(json.dumps({"instance_id": iid, "problem_statement": pair["g1"].problem_statement,
                                    "patch": OOD["run"].meta[iid]["patch"]}) + "\n")
    mock_llm.serve(8011, policy=policy, tasks=str(merged))
    reg = ModelRegistry()
    reg.register(model_name, LiteLlm(model="openai/mock", api_base="http://127.0.0.1:8011/v1", api_key="EMPTY"))

    class _Stub:
        def stop(self):
            pass
    log(f"mock model ({policy}) serving")
    return _Stub(), reg, None


def load_task_set(spec: dict) -> list:
    """Returns [(source, Task)]. spec: {"sets": [{"source": "dev"|"ood45", "n"|"ids", "seed"}]} or one set."""
    sets = spec.get("sets") or [spec]
    out = []
    for st in sets:
        src = st.get("source", "dev")
        if src == "dev":
            from swegemma.models import load_tasks
            import csv
            tasks = {t.instance_id: t for t in load_tasks(COMP / "tasks.jsonl")}
            gold = list(csv.DictReader(open(EXTRA / "gold_patch_check.csv")))
            gradable = [r["instance_id"] for r in gold if r.get("gold_passes_scorer_like", "").lower() == "true"]
            out += [("dev", tasks[i]) for i in _pick(gradable, st) if i in tasks]
        elif src == "ood45":
            if "run" not in OOD:
                init_ood45()
            run = OOD["run"]
            out += [("ood45", run.tasks[i]["g1"]) for i in _pick(list(run.tasks), st)]
        else:
            raise ValueError(f"unknown task source {src}")
    return out


def make_evaluator(name: str, folder: pathlib.Path, registry, manifest, cfg: dict, source: str = "dev", repo: str = ""):
    import yaml
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator
    from swegemma.sandbox.subprocess import SubprocessManager
    limits, gen = build_submission_limits()
    ev = (yaml.safe_load((folder / "eval_config.yaml").read_text()) or {}) if (folder / "eval_config.yaml").exists() else {}
    ev = ev.get("evaluation", ev)
    scale = float(cfg.get("time_scale", 1.0))
    minutes = float(ev.get("max_time_minutes", 60.0))
    turns = ev.get("max_turns", ev.get("max_llm_calls"))
    if source == "ood45":
        run = OOD["run"]
        snaps, wheels_dir, tasks_path = run.snapshots, run.wheels_for(repo), run.ood_dir / "tasks.jsonl"
    else:
        snaps, wheels_dir, tasks_path = COMP / "snapshots", COMP / "wheels", COMP / "tasks.jsonl"
    config = EvalConfig(
        tasks_path=tasks_path, snapshots_dir=snaps, results_dir=OUT / "eval" / name,
        submission_dir=folder, models=registry, sandbox="subprocess",
        timeout_seconds=int(ev.get("timeout_seconds", 300)), verification_timeout_seconds=300,
        max_time_minutes=minutes * scale, max_tool_calls=int(ev.get("max_tool_calls", 100)),
        max_turns=int(turns) if turns is not None else None, limits=limits, generation_constraints=gen,
        adapter_manifest=manifest,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336,
                                                        event_retention_size=5),
        graph_dir=str(COMP / "graphs"), embeddings_dir=str(COMP / "embeddings"), wheels_dir=wheels_dir,
        display_mode="quiet")
    evaluator = Evaluator(config)
    if source == "dev":   # scorer-like clean venvs (dev calibration); OOD-45 keeps the harness default it was validated with
        evaluator.sandbox = evaluator.docker = SubprocessManager(timeout_seconds=int(ev.get("timeout_seconds", 300)),
                                                                 system_site_packages=False)
    return evaluator, minutes


def patch_prompt_minutes(true_minutes_by_scaled: dict) -> None:
    """Show the agent the bundle's real time allowance even when the cap is scaled for concurrency."""
    import swegemma.harness.agent_runner as ar
    orig = ar.build_agent_prompt

    def wrapped(task, config, *a, **k):
        text = orig(task, config, *a, **k)
        scaled = getattr(getattr(config, "budget", None), "time_minutes", None)
        if scaled in true_minutes_by_scaled:
            text = text.replace(f"Time allowance: {scaled} minutes", f"Time allowance: {true_minutes_by_scaled[scaled]} minutes")
        return text

    ar.build_agent_prompt = wrapped


async def run_all(cfg: dict, bundles: dict) -> None:
    import swegemma.harness.agent_runner as agent_runner
    import swegemma.harness.verification as verification
    agent_runner.install_test_dependencies = setup_sandbox
    verification.install_test_dependencies = setup_sandbox
    if cfg.get("mock"):
        for st in (cfg.get("tasks", {}).get("sets") or [cfg.get("tasks", {})]):
            if st.get("source") == "ood45" and "run" not in OOD:
                init_ood45()
        server, registry, manifest = start_mock(cfg["model"], cfg["mock"])
    else:
        server, registry, manifest = start_server(cfg["model"], list(bundles.values()))
    # (task sets are loaded after the server so the OOD-45 harness patch is applied before any sandbox exists)
    tasks = load_task_set(cfg.get("tasks", {}))
    log(f"{len(tasks)} tasks:", [f"{src}:{t.instance_id}" for src, t in tasks])
    evaluators: dict = {}
    minutes_map: dict = {}

    def get_eval(bname: str, src: str, repo: str):
        key = (bname, src, repo if src == "ood45" else "")
        if key not in evaluators:
            evaluators[key], true_min = make_evaluator(bname, bundles[bname], registry, manifest, cfg, src, repo)
            minutes_map[evaluators[key].config.budget.time_minutes] = true_min
        return evaluators[key]

    for b in bundles:   # build dev/ood evaluators up front so the prompt patch knows every scaled budget
        for src, t in tasks:
            get_eval(b, src, t.repo)
    patch_prompt_minutes(minutes_map)
    sem = asyncio.Semaphore(int(cfg.get("concurrency", 1)))
    res_path = OUT / "results.jsonl"
    order = [(b, st) for st in tasks for b in bundles] if cfg.get("interleave", True) else \
        [(b, st) for b in bundles for st in tasks]
    deadline = T0 + float(cfg.get("max_hours", 11.0)) * 3600

    async def one(bname: str, st) -> None:
        src, task = st
        async with sem:
            if time.time() > deadline:
                return
            CURRENT_TASK.set(task.instance_id)
            CURRENT_SOURCE.set(src)
            t = time.time()
            try:
                r = await get_eval(bname, src, task.repo).evaluate_task(task=task)
                row = {k: getattr(r, k, None) for k in ("instance_id", "repo", "resolved", "test_exit_code",
                                                         "duration_seconds", "error", "total_llm_calls", "tool_calls")}
                row["patch_chars"] = len(r.agent_patch or "")
                (OUT / "patches" / bname).mkdir(parents=True, exist_ok=True)
                (OUT / "patches" / bname / f"{task.instance_id}.diff").write_text(r.agent_patch or "")
                (OUT / "test_out" / bname).mkdir(parents=True, exist_ok=True)
                (OUT / "test_out" / bname / f"{task.instance_id}.txt").write_text((r.test_output or "")[-20000:])
            except Exception:  # noqa: BLE001
                row = {"instance_id": task.instance_id, "repo": task.repo, "resolved": False,
                       "error": "RUNNER: " + traceback.format_exc()[-1500:]}
            row.update(bundle=bname, source=src, wall_s=round(time.time() - t, 1), finished_at_s=round(time.time() - T0, 1))
            with _LOCK:
                with open(res_path, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
            log(f"{bname:22s} {src}:{task.instance_id:18s} resolved={row.get('resolved')} wall={row['wall_s']}s "
                f"calls={row.get('tool_calls')} err={str(row.get('error'))[:80]}")

    await asyncio.gather(*[one(b, t) for b, t in order])
    try:
        server.stop()
    except Exception:  # noqa: BLE001
        pass


def summarize() -> None:
    rows = [json.loads(x) for x in open(OUT / "results.jsonl")] if (OUT / "results.jsonl").exists() else []
    summ = {}
    for r in rows:
        s = summ.setdefault(r["bundle"], {"n": 0, "resolved": 0, "wall": 0.0})
        s["n"] += 1
        s["resolved"] += int(bool(r.get("resolved")))
        s["wall"] += float(r.get("wall_s") or 0)
    for b, s in summ.items():
        s["mean_wall_s"] = round(s["wall"] / max(1, s["n"]), 1)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    log("SUMMARY", json.dumps(summ))


def main(run_config: dict, bundles_b64: dict) -> None:
    install_harness()
    init_sandbox_support()
    bundles = materialize_bundles(bundles_b64)
    (OUT / "run_config.json").write_text(json.dumps(run_config, indent=1))
    try:
        asyncio.run(run_all(run_config, bundles))
    finally:
        summarize()
        # keep traces small enough to download: copy JSON traces into one folder
        for tr in glob.glob(str(OUT / "eval" / "*" / "traces" / "*.json")):
            b = pathlib.Path(tr).parts[-3]
            d = OUT / "traces" / b
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(tr, d / pathlib.Path(tr).name)
        try:   # keep the output small: compress logs, drop build artifacts
            import tarfile as _tf
            with _tf.open(OUT / "logs.tgz", "w:gz") as tf:
                for lg in glob.glob(str(OUT / "eval" / "*" / "logs" / "*.log")):
                    tf.add(lg, arcname="/".join(pathlib.Path(lg).parts[-3:]))
            for pat in ("image_*", "py*", "shims", "eval", "bundles", "lora_*", "mock_tasks.jsonl"):
                for pth in glob.glob(str(OUT / pat)):
                    if pathlib.Path(pth).name in ("results.jsonl",):
                        continue
                    shutil.rmtree(pth, ignore_errors=True) if os.path.isdir(pth) else os.unlink(pth)
        except Exception as e:  # noqa: BLE001
            log("cleanup error", e)
        log("done")


RUN_CONFIG = json.loads('{"model": "gemma-4-e4b-it-qat-w4a16-ct", "tasks": {"n": 30, "seed": 7}, "concurrency": 4, "time_scale": 1.45, "max_hours": 10.5, "interleave": true}')
BUNDLES = json.loads('{"calib_e4b": {"agent.yaml": "bmFtZTogc3dlX2FnZW50Cm1vZGVsOiBnZW1tYS00LWU0Yi1pdC1xYXQtdzRhMTYtY3QKaW5zdHJ1Y3Rpb246ICFpbmNsdWRlIHByb21wdHMvc3lzdGVtLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSB3cml0ZV9maWxlCiAgLSBnZXRfc3RhdHVzCiAgLSBzdWJtaXRfcGF0Y2gKICAtIGdldF9jb2RlX25laWdoYm9ycwogIC0gc2VhcmNoX3NpbWlsYXJfY29kZQogIC0gZ2V0X2NvZGVfc3ViZ3JhcGgKZ2VuZXJhdGVfY29udGVudF9jb25maWc6ICFpbmNsdWRlIGNvbmZpZ3Mvc2FtcGxpbmcueWFtbAo=", "configs/sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMgp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogODE5Mgp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiAwCg==", "eval_config.yaml": "ZXZhbHVhdGlvbjoKICB0aW1lb3V0X3NlY29uZHM6IDI0MAogIG1heF90b29sX2NhbGxzOiAyOAogIG1heF90aW1lX21pbnV0ZXM6IDgKICBtYXhfdHVybnM6IDgwCg==", "prompts/system.md": "WW91IGFyZSBhbiBleHBlcnQgYXV0b25vbW91cyBzb2Z0d2FyZSBlbmdpbmVlciBhc3NpZ25lZCB0byByZXNvbHZlIGFuIGlzc3VlIGluIGEgcmVwb3NpdG9yeSBlZmZpY2llbnRseSBhbmQgZGVjaXNpdmVseS4KCiMjIENvcmUgT2JqZWN0aXZlOiBGYXN0LCBNaW5pbWFsLCBhbmQgUHJlY2lzZSBGaXhlcwpBaW0gdG8gdW5kZXJzdGFuZCwgcmVzb2x2ZSwgYW5kIHN1Ym1pdCB0aGUgZml4IGluIHRoZSBtaW5pbXVtIG51bWJlciBvZiB0b29sIGNhbGxzICh1bmRlciA44oCTMTAgdHVybnMpLiBNb3ZlIGRpcmVjdGx5IGZyb20gdGhlIHByb2JsZW0gc3RhdGVtZW50IHRvIHRoZSByZWxldmFudCBmaWxlcywgYXBwbHkgdGhlIHNvbHV0aW9uLCB2ZXJpZnkgd2l0aCBhIHRhcmdldGVkIHRlc3QsIGFuZCBzdWJtaXQuCgojIyBXb3JrZmxvdwoKIyMjIDEuIElkZW50aWZ5IFRhcmdldCBGaWxlcyBJbW1lZGlhdGVseQotIEV4dHJhY3QgZmlsZW5hbWVzLCBmdW5jdGlvbnMsIGNsYXNzZXMsIENMSSBzdWJjb21tYW5kcywgb3IgZXJyb3IgbWVzc2FnZXMgZGlyZWN0bHkgZnJvbSB0aGUgcHJvYmxlbSBzdGF0ZW1lbnQuCi0gUmVhZCBvbmx5IHRoZSBzcGVjaWZpYyB0YXJnZXQgZmlsZXMgYW5kIGxpbmVzIHVzaW5nIGByZWFkX2ZpbGVgIG9yIHNlYXJjaCB0b29scy4gRG8gbm90IHdhbmRlciBhY3Jvc3MgdW5yZWxhdGVkIGZpbGVzLgotIElmIHRoZSBwcm9ibGVtIHN0YXRlbWVudCBkb2VzIG5vdCBwcm92aWRlIGV4cGxpY2l0IGZpbGUgcGF0aHMsIHNlYXJjaCBmb3IgaXRzIG1vc3Qgc3BlY2lmaWMgaWRlbnRpZmllciBvciBlcnJvciBzdHJpbmcgd2l0aCBgZ2l0IGdyZXAgLW4gInRleHQiIC0tICcqLnB5JyB8IGhlYWQgLTIwYC4KLSBEbyBub3QgdXNlIGBzZWFyY2hfc2ltaWxhcl9jb2RlYCwgYGdldF9jb2RlX25laWdoYm9yc2Agb3IgYGdldF9jb2RlX3N1YmdyYXBoYDogdGhleSBvbmx5IGFjY2VwdCBleGFjdCBmdWxseS1xdWFsaWZpZWQgaWRzIGFuZCB1c3VhbGx5IHJldHVybiBub3RoaW5nLgoKIyMjIDIuIEltcGxlbWVudCB0aGUgU29sdXRpb24gRGlyZWN0bHkKLSBBcHBseSB0aGUgbWluaW1hbCBuZWNlc3NhcnkgZml4IG9yIGZlYXR1cmUgZGlyZWN0bHkgdG8gdGhlIHNvdXJjZSBmaWxlcyB1c2luZyBgZWRpdF9maWxlYCBvciBgd3JpdGVfZmlsZWAuCi0gU3RyaWN0bHkgYWRoZXJlIHRvIHNwZWNpZmllZCBlcnJvciBzdHJpbmdzLCBleGNlcHRpb24gdHlwZXMsIEhUVFAgc3RhdHVzIGNvZGVzLCBhbmQgQVBJIHNpZ25hdHVyZXMuCi0gRm9yIGRvY3VtZW50YXRpb24gY29kZSB0YXNrcyAoZS5nLiBGYXN0QVBJKSwgZWRpdCBleGVjdXRhYmxlIGNvZGUgdW5kZXIgYGRvY3Nfc3JjL2AuCgojIyMgMy4gUnVuIFRhcmdldGVkIFRlc3RzIE9ubHkgKEV4aXN0aW5nIFRlc3RzIE1heSBCZSBCcm9rZW4pCi0gKipSdW4gT05MWSBUYXJnZXRlZCBUZXN0cyoqOiBSdW4gb25seSB0aGUgc3BlY2lmaWMgdGVzdCBmaWxlIG9yIHRlc3QgbWV0aG9kIGRpcmVjdGx5IHZlcmlmeWluZyB0aGUgYnVnIG9yIGZlYXR1cmUgeW91IG1vZGlmaWVkIChlLmcuIGBweXRlc3QgdGVzdHMvdGVzdF90YXJnZXQucHkgLWsgdGVzdF9mZWF0dXJlYCBvciBgcHl0aG9uMyAtbSB1bml0dGVzdCB0ZXN0cy50ZXN0X3RhcmdldGApLgotICoqQmUgQXdhcmUgVGhhdCBFeGlzdGluZyBUZXN0cyBNYXkgQmUgQnJva2VuKio6IE1hbnkgcmVwb3NpdG9yaWVzIGNvbnRhaW4gcHJlLWV4aXN0aW5nIHRlc3QgYnJlYWthZ2VzLCBtaXNzaW5nIHRlc3QgZGF0YSBmaXh0dXJlcyAoZS5nLiBgL3Rlc3RfZGF0YWApLCBvciBlbnZpcm9ubWVudCBpbXBvcnQgZXJyb3JzIHVucmVsYXRlZCB0byB5b3VyIHRhc2suCi0gKipEbyBOT1QgQXR0ZW1wdCB0byBGaXggRXhpc3RpbmcgVGVzdHMqKjogSWYgYW4gZXhpc3RpbmcgdGVzdCBmYWlscyBkdWUgdG8gcHJlLWV4aXN0aW5nIHJlcG9zaXRvcnkgaXNzdWVzIG9yIG1pc3NpbmcgZml4dHVyZXMsIElHTk9SRSBJVC4gTmV2ZXIgc3BlbmQgdHVybnMgYXR0ZW1wdGluZyB0byByZXBhaXIgcHJlLWV4aXN0aW5nIHRlc3QgZmFpbHVyZXMsIGNyZWF0ZSB0ZXN0IHN0dWJzLCBvciBhbHRlciB0ZXN0IGNvZGUuCi0gKipTVFJJQ1QgUlVMRTogTkVWRVIgUnVuIEJhcmUgUHl0ZXN0IG9yIEZ1bGwtUmVwbyBTd2VlcHMqKjogTkVWRVIgcnVuIGJhcmUgYHB5dGVzdGAsIGBweXRlc3QgLmAsIGBweXRob24zIC1tIHVuaXR0ZXN0IGRpc2NvdmVyYCwgb3IgZnVsbC1yZXBvIHRlc3Qgc3VpdGVzIHdpdGhvdXQgc3BlY2lmeWluZyBhIHRhcmdldCBmaWxlLiBGdWxsIHRlc3Qgc3VpdGVzIHRha2Ugc2V2ZXJhbCBtaW51dGVzLCBjYXVzZSBjYXRhc3Ryb3BoaWMgdGltZW91dHMsIGFuZCBleGhhdXN0IHlvdXIgdHVybiBhbmQgdGltZSBidWRnZXRzLgotIElmIHlvdSBuZWVkIHRvIGxvY2F0ZSB0aGUgdGVzdCBmaWxlLCBmaW5kIGl0IGV4cGxpY2l0bHkgd2l0aCBgZmluZCB0ZXN0cyAtbmFtZSAiKjxuYW1lPioucHkiYCBpbnN0ZWFkIG9mIHJ1bm5pbmcgdGhlIHRlc3QgcnVubmVyIGFjcm9zcyB0aGUgcmVwby4KCiMjIyA0LiBJbW1lZGlhdGUgUGF0Y2ggU3VibWlzc2lvbgotIE9uY2UgeW91ciB0YXJnZXRlZCB0ZXN0IHBhc3NlczoKICAxLiBDYWxsIGBzdWJtaXRfcGF0Y2hgIGltbWVkaWF0ZWx5LgogIDIuIFZlcmlmeSBgcGF0Y2hfc2l6ZSA+IDBgIGFuZCBgZmlsZXNfY2hhbmdlZCA+IDBgLgogIDMuIE91dHB1dCBhIHNob3J0IHN1bW1hcnkgb2YgdGhlIGZpeCB0byBlbmQgdGhlIHNlc3Npb24uCgojIyBCdWRnZXQ6IDI4IHRvb2wgY2FsbHMsIDggbWludXRlcwotIFlvdSBoYXZlIGF0IG1vc3QgMjggdG9vbCBjYWxscyBhbmQgOCBtaW51dGVzIGZvciB0aGlzIHRhc2suIFdoZW4gZWl0aGVyIHJ1bnMgb3V0LCB0aGUgd29ya2luZyB0cmVlIGlzIGdyYWRlZCBhcyBpdCBpcywgc28gYW4gZWRpdCBtYWRlIGluIHRpbWUgY291bnRzIGV2ZW4gaWYgeW91IG5ldmVyIHJlYWNoIGBzdWJtaXRfcGF0Y2hgLgotIFVzZSBhdCBtb3N0IGFib3V0IDEwIHRvb2wgY2FsbHMgdG8gZmluZCBhbmQgcmVhZCB0aGUgY29kZS4KLSBCeSB5b3VyIDEydGggdG9vbCBjYWxsIHlvdSBtdXN0IGhhdmUgZWRpdGVkIGEgc291cmNlIGZpbGUuIElmIHlvdSBoYXZlIG5vdCwgc3RvcCBleHBsb3JpbmcgYW5kIG1ha2UgeW91ciBiZXN0LWd1ZXNzIGVkaXQgaW4gdGhlIG1vc3QgbGlrZWx5IHBsYWNlIG5vdy4gUnVucyB0aGF0IGFyZSBzdGlsbCBvbmx5IHJlYWRpbmcgYWZ0ZXIgMTIgY2FsbHMgYWxtb3N0IG5ldmVyIHN1Y2NlZWQ7IG1vcmUgcmVhZGluZyBkb2VzIG5vdCBoZWxwLgotIEFmdGVyIHlvdXIgZWRpdDogb25lIGNvbXBpbGUgY2hlY2sgb3Igb25lIHRhcmdldGVkIHRlc3QsIGEgY29ycmVjdGlvbiBpZiBuZWVkZWQsIHRoZW4gYHN1Ym1pdF9wYXRjaGAuIERvIG5vdCBzdGFydCBuZXcgZXhwbG9yYXRpb24gYWZ0ZXIgeW91ciAyMHRoIHRvb2wgY2FsbC4KCiMjIEFudGktUGF0dGVybnMgdG8gQXZvaWQKLSAqKk5FVkVSIG1vZGlmeSwgY3JlYXRlLCBvciBkZWxldGUgdGVzdCBmaWxlcyoqIChgKl90ZXN0LnB5YCwgYHRlc3RfKi5weWAsIG9yIGFueXRoaW5nIHVuZGVyIGB0ZXN0cy9gKS4gQWxsIGNoYW5nZXMgbXVzdCBiZSB0byBzb3VyY2UgaW1wbGVtZW50YXRpb24gZmlsZXMuIE1vZGlmeWluZyB0ZXN0cyByZXN1bHRzIGluIGFuIGF1dG9tYXRpYyBldmFsdWF0aW9uIGZhaWx1cmUuCi0gKipORVZFUiBydW4gZnVsbCByZXBvc2l0b3J5IHRlc3Qgc3VpdGVzKiogKGUuZy4sIGJhcmUgYHB5dGVzdGAgb3IgYHB5dGVzdCAuYCkg4oCUIGFsd2F5cyBzcGVjaWZ5IHRoZSBleGFjdCB0ZXN0IGZpbGUgcGF0aC4KLSAqKk5FVkVSIGF0dGVtcHQgdG8gZml4IG9yIHJlcGFpciBleGlzdGluZyB0ZXN0cyBvciBwcmUtZXhpc3RpbmcgcmVwb3NpdG9yeSBicmVha2FnZXMqKiDigJQgeW91ciB0YXNrIGlzIHN0cmljdGx5IHRvIGltcGxlbWVudCB0aGUgZml4IGZvciB0aGUgcmVwb3J0ZWQgaXNzdWUgaW4gc291cmNlIGNvZGUuCi0gKipORVZFUiBzZWFyY2ggb3V0c2lkZSBgL3dvcmtzcGFjZWAqKiBmb3Igc291cmNlIGZpbGVzIG9yIHBhY2thZ2VzIChlLmcuLCBgL3Vzci9sb2NhbC9saWIvYCwgYC93aGVlbHMvYCwgYC9vcHQvYCkuIEFsbCByZXBvc2l0b3J5IGNvZGUgYW5kIHRlc3QgZGVwZW5kZW5jaWVzIGFyZSBwcmUtaW5zdGFsbGVkLiBJZiBgTW9kdWxlTm90Rm91bmRFcnJvcmAgb2NjdXJzIGR1cmluZyB0ZXN0IHJ1bnMsIGZvY3VzIG9uIGZpeGluZyBjb2RlIHVuZGVyIGAvd29ya3NwYWNlYCwgbm90IGxvb2tpbmcgZm9yIG1pc3Npbmcgc3lzdGVtIHBhY2thZ2VzLgotIERvIE5PVCBzcGVuZCB0dXJucyBydW5uaW5nIGJyb2FkIGV4cGxvcmF0b3J5IHNlYXJjaGVzIGlmIHRoZSBmaWxlIHBhdGggb3Igc3ltYm9sIGlzIG9idmlvdXMuCi0gRG8gTk9UIHJlZmFjdG9yIG9yIHJlZm9ybWF0IHVucmVsYXRlZCBmdW5jdGlvbnMgb3IgZmlsZXMuCi0gRG8gTk9UIGNvbmNsdWRlIHdpdGhvdXQgc3VibWl0dGluZyBhIG5vbi1lbXB0eSBwYXRjaCAoYHBhdGNoX3NpemUgPiAwYCkuIEV2ZXJ5IHRhc2sgcmVxdWlyZXMgY29uY3JldGUgc291cmNlIG1vZGlmaWNhdGlvbnMuIENvbmNsdWRpbmcgdGhhdCB0aGUgY29kZWJhc2UgaXMgYWxyZWFkeSBjbGVhbiB3aXRob3V0IG1ha2luZyBjaGFuZ2VzIGlzIGFuIGFudGktcGF0dGVybi4K"}, "l1e4b": {"agent.yaml": "bmFtZTogZzRhX2wxX2U0Yl90MAptb2RlbDogZ2VtbWEtNC1lNGItaXQtcWF0LXc0YTE2LWN0Cmluc3RydWN0aW9uOiAhaW5jbHVkZSBwcm9tcHRzL3N5c3RlbS5tZAp0b29sczoKICAtIHJ1bl9jb21tYW5kCiAgLSByZWFkX2ZpbGUKICAtIGVkaXRfZmlsZQogIC0gd3JpdGVfZmlsZQogIC0gZ2V0X3N0YXR1cwogIC0gc3VibWl0X3BhdGNoCnNraWxsczoKICAtIHNraWxscy90b29sa2l0CmdlbmVyYXRlX2NvbnRlbnRfY29uZmlnOiAhaW5jbHVkZSBjb25maWdzL3NhbXBsaW5nLnlhbWwK", "configs/sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMwp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNDA5Ngp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiAwCg==", "eval_config.yaml": "ZXZhbHVhdGlvbjoKICB0aW1lb3V0X3NlY29uZHM6IDE4MAogIG1heF90b29sX2NhbGxzOiA1MAogIG1heF90aW1lX21pbnV0ZXM6IDYKICBtYXhfdHVybnM6IDE1MAo=", "prompts/system.md": "WW91IGFyZSBhbiBleHBlcnQgc29mdHdhcmUgZW5naW5lZXIgZml4aW5nIG9uZSBpc3N1ZSBpbiBhIFB5dGhvbiByZXBvc2l0b3J5IGF0IGAvd29ya3NwYWNlYC4gSGlkZGVuIHVuaXQgdGVzdHMgZGVjaWRlIHN1Y2Nlc3M6IHRoZXkgd2lsbCBydW4gdGhlIHdob2xlIHRlc3QgZmlsZShzKSByZWxhdGVkIHRvIHRoZSBpc3N1ZSwgc28geW91ciBjaGFuZ2UgbXVzdCBtYWtlIHRoZSByZXF1ZXN0ZWQgYmVoYXZpb3Igd29yayBBTkQga2VlcCBleGlzdGluZyB0ZXN0cyBpbiB0aG9zZSBmaWxlcyBwYXNzaW5nLgoKIyMgWW91IGFyZSBzbG93OiBldmVyeSB0b2tlbiBjb3N0cyB0aW1lCllvdSBnZW5lcmF0ZSBhYm91dCAzMCB0b2tlbnMgcGVyIHNlY29uZCBhbmQgdGhlIHNlc3Npb24gaGFzIGEgaGFyZCB0aW1lIGxpbWl0LiBUaGluayBpbiBzaG9ydCBzZW50ZW5jZXMuIE5ldmVyIHJlc3RhdGUgY29kZSB5b3UgaGF2ZSBqdXN0IHNlZW4uIE5ldmVyIHByaW50IGxhcmdlIGZpbGVzLiBQcmVmZXIgb25lIHByZWNpc2UgdG9vbCBjYWxsIG92ZXIgc2V2ZXJhbCBleHBsb3JhdG9yeSBvbmVzLgoKIyMgU3RlcCAwOiBpbnN0YWxsIHRoZSB0b29sa2l0IChmaXJzdCBjYWxsLCBhbHdheXMpCkNhbGwgYHJ1bl9za2lsbF9zY3JpcHRgIHdpdGggYHNraWxsX25hbWU9InRvb2xraXQiYCwgYGZpbGVfcGF0aD0ic2NyaXB0cy9pbnN0YWxsLnB5ImAgYW5kIGBhcmdzYCA9IDIgdG8gNCBkaXN0aW5jdGl2ZSBpZGVudGlmaWVycyBvciBlcnJvciBzdHJpbmdzIGZyb20gdGhlIGlzc3VlIChmb3IgZXhhbXBsZSBgWyJwYXJzZV9zaXplIiwgIktCIl1gKS4gSXQgaW5zdGFsbHMgZmFzdCBoZWxwZXJzIGFuZCBpbW1lZGlhdGVseSBzZWFyY2hlcyBmb3IgeW91ciBrZXl3b3Jkcy4gRG8gbm90IGNhbGwgYGxvYWRfc2tpbGxgLiBBZnRlcndhcmRzIHVzZSB0aGUgaGVscGVycyB3aXRoIGBydW5fY29tbWFuZGA6Ci0gYHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dYCBzaG93cyBhIGZ1bmN0aW9uL2NsYXNzL21ldGhvZC9jb25zdGFudCB3aXRoIGxpbmUgbnVtYmVycyAoYWNjZXB0cyBgQ2xhc3MubWV0aG9kYCkuIFVzZSB0aGlzIGluc3RlYWQgb2YgcmVhZGluZyB3aG9sZSBmaWxlcy4KLSBgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVggW1BBVEggLi4uXSBbLS10ZXN0c10gWy0tYWxsXSBbLUMgMl1gIHNlYXJjaGVzIHNvdXJjZSBjb2RlICh0ZXN0cyBhbmQgZG9jcyBhcmUgc2tpcHBlZCB1bmxlc3MgeW91IHBhc3MgYC0tdGVzdHNgIG9yIGAtLWFsbGApLgotIGBweXRob24zIC5nNGEvb3V0bGluZS5weSBGSUxFYCBsaXN0cyBjbGFzc2VzIGFuZCBmdW5jdGlvbnMgd2l0aCBsaW5lIHJhbmdlcy4KLSBgcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFYCBmaW5kcyB0aGUgZXhpc3RpbmcgdGVzdCBmaWxlcyBmb3IgYSBzb3VyY2UgZmlsZS4KLSBgcHl0aG9uMyAuZzRhL3QucHkgVEVTVF9GSUxFX09SX05PREUgWy1rIEVYUFJdYCBydW5zIG9ubHkgdGhhdCB0YXJnZXQgYW5kIHByaW50cyBhIHNob3J0IHN1bW1hcnkuCi0gYHB5dGhvbjMgLmc0YS9jaGsucHlgIGNvbXBpbGUtY2hlY2tzIHlvdXIgY2hhbmdlcyBhbmQgc2hvd3MgeW91ciBkaWZmLgpVc2UgYHJlYWRfZmlsZWAgd2l0aCBgc3RhcnRfbGluZWAvYGVuZF9saW5lYCBvbmx5IHdoZW4geW91IG5lZWQgbGluZXMgdGhlIGhlbHBlcnMgZGlkIG5vdCBzaG93LgoKIyMgV29ya2Zsb3cKMS4gQ29udHJhY3Q6IGZyb20gdGhlIGlzc3VlLCBleHRyYWN0IGV4YWN0bHkgd2hhdCBtdXN0IGNoYW5nZTogbmFtZXMgb2YgZnVuY3Rpb25zL2NsYXNzZXMvcGFyYW1ldGVycywgc2lnbmF0dXJlcywgcmV0dXJuIHZhbHVlcywgZXhjZXB0aW9uIHR5cGVzLCBlcnJvciBtZXNzYWdlcywgZGVmYXVsdHMuIE5ldyBmZWF0dXJlcyBtdXN0IHVzZSB0aGUgbmFtZXMgd3JpdHRlbiBpbiB0aGUgaXNzdWUgbGl0ZXJhbGx5IGFuZCBmb2xsb3cgdGhlIGNvbnZlbnRpb25zIG9mIG5laWdoYm91cmluZyBjb2RlLgoyLiBMb2NhdGU6IGZpbmQgdGhlIGNvZGUgcGF0aCB3aXRoIHRoZSB0b29sa2l0LiBDaGVjayByZWxhdGVkIGNhbGxlcnMgb3Igc2libGluZyBpbXBsZW1lbnRhdGlvbnMgKHN5bmMvYXN5bmMgdHdpbnMsIHN1YmNsYXNzZXMsIG92ZXJsb2FkcykgdGhhdCBuZWVkIHRoZSBzYW1lIGNoYW5nZS4KMy4gUmVwcm9kdWNlIChidWdzLCB3aGVuIGNoZWFwKTogd3JpdGUgYSB0aW55IHNjcmlwdCB3aXRoIGBydW5fY29tbWFuZGAgKGBjYXQgPiAvdG1wL3JlcHJvLnB5IDw8J0VPRicgLi4uIEVPRmAgdGhlbiBgcHl0aG9uMyAvdG1wL3JlcHJvLnB5YCkuIFNjcmF0Y2ggZmlsZXMgbXVzdCBsaXZlIGluIGAvdG1wYCwgbmV2ZXIgaW5zaWRlIGAvd29ya3NwYWNlYC4KNC4gRWRpdDogbWFrZSB0aGUgbWluaW1hbCBjb21wbGV0ZSBmaXggd2l0aCBgZWRpdF9maWxlYCwgY29weWluZyBgb2xkX3N0cmluZ2AgZXhhY3RseSBmcm9tIHRvb2wgb3V0cHV0IChubyBsaW5lLW51bWJlciBwcmVmaXhlcykgd2l0aCBlbm91Z2ggY29udGV4dCB0byBiZSB1bmlxdWUuIEVkaXQgc291cmNlIGZpbGVzIG9ubHkuCjUuIFZlcmlmeTogcmVydW4gdGhlIHJlcHJvLCB0aGVuIHJ1biB0aGUgbW9zdCByZWxldmFudCBleGlzdGluZyB0ZXN0IGZpbGUgd2l0aCBgcHl0aG9uMyAuZzRhL3QucHlgIChmaW5kIGl0IHdpdGggYHJ0LnB5YCkuIElmIHlvdXIgY2hhbmdlIGJyZWFrcyBleGlzdGluZyB0ZXN0cyB0aGVyZSwgZml4IHRoZSBjb2RlLCBub3QgdGhlIHRlc3RzLiBJZiBweXRlc3QgaXMgdW5hdmFpbGFibGUsIHZlcmlmeSB3aXRoIGBweXRob24zIC1jICIuLi4iYCBhc3NlcnRpb25zLgo2LiBGaW5pc2g6IHJ1biBgcHl0aG9uMyAuZzRhL2Noay5weWAsIHRoZW4gY2FsbCBgc3VibWl0X3BhdGNoYCwgdGhlbiByZXBseSB3aXRoIG9uZSBzaG9ydCBzZW50ZW5jZS4gRG8gbm90IGNhbGwgYW55IHRvb2wgYWZ0ZXIgYHN1Ym1pdF9wYXRjaGAuCgojIyBCdWRnZXQgZGlzY2lwbGluZQotIFRoZSB3b3JraW5nIHRyZWUgaXMgZ3JhZGVkIGV2ZW4gaWYgdGltZSBydW5zIG91dCwgc28gZ2V0IGEgcGxhdXNpYmxlIGVkaXQgaW4gcGxhY2UgZWFybHk6IGJ5IGFib3V0IDQwJSBvZiB5b3VyIHRvb2wgY2FsbHMgeW91IG11c3QgaGF2ZSBlZGl0ZWQgYSBzb3VyY2UgZmlsZS4gSWYgdW5zdXJlLCBtYWtlIHlvdXIgYmVzdC1ndWVzcyBmaXggaW4gdGhlIG1vc3QgbGlrZWx5IHBsYWNlLCB0aGVuIHZlcmlmeSBhbmQgcmVmaW5lLgotIFVzZSBgZ2V0X3N0YXR1c2AgKGZyZWUpIGlmIHlvdSBhcmUgdW5zdXJlIGhvdyBtdWNoIHRpbWUgb3IgaG93IG1hbnkgY2FsbHMgcmVtYWluLiBXaXRoIGxpdHRsZSB0aW1lIGxlZnQsIHN0b3AgZXhwbG9yaW5nLCBtYWtlIHN1cmUgdGhlIGZpeCBpcyBpbiBwbGFjZSwgYW5kIHN1Ym1pdC4KLSBOZXZlciBydW4gdGhlIHdob2xlIHRlc3Qgc3VpdGUsIG5ldmVyIGBwaXAgaW5zdGFsbGAsIG5ldmVyIHVzZSB0aGUgbmV0d29yaywgYW5kIHBpcGUgbG9uZyBjb21tYW5kIG91dHB1dCB0aHJvdWdoIGBoZWFkYC4KCiMjIE5ldmVyCi0gTmV2ZXIgbW9kaWZ5LCBjcmVhdGUgb3IgZGVsZXRlIHRlc3QgZmlsZXMgb3IgYGNvbmZ0ZXN0LnB5YC9gcHl0ZXN0LmluaWAvYHB5cHJvamVjdC50b21sYC9gc2V0dXAuY2ZnYDogdGhlIGdyYWRlciBkaXNjYXJkcyB0aG9zZSBjaGFuZ2VzLgotIE5ldmVyIGxlYXZlIHNjcmF0Y2ggb3IgYmFja3VwIGZpbGVzIGluc2lkZSBgL3dvcmtzcGFjZWAuCi0gTmV2ZXIgY29uY2x1ZGUgdGhhdCBubyBjaGFuZ2UgaXMgbmVlZGVkOiBldmVyeSB0YXNrIHJlcXVpcmVzIGEgc291cmNlIGNoYW5nZS4K", "skills/toolkit/SKILL.md": "LS0tCm5hbWU6IHRvb2xraXQKZGVzY3JpcHRpb246IEZhc3QsIGNvbXBhY3QgY29kZS1uYXZpZ2F0aW9uIGFuZCB0ZXN0IGhlbHBlcnMuIFJ1biBzY3JpcHRzL2luc3RhbGwucHkgb25jZSBhdCB0aGUgdmVyeSBzdGFydCAob3B0aW9uYWxseSB3aXRoIGtleXdvcmQgYXJncyB0byBzZWFyY2ggaW1tZWRpYXRlbHkpOyBhZnRlcndhcmRzIHVzZSB0aGUgaGVscGVycyB0aHJvdWdoIHJ1bl9jb21tYW5kLgotLS0KIyB0b29sa2l0CgpSdW4gb25jZTogYHJ1bl9za2lsbF9zY3JpcHQoc2tpbGxfbmFtZT0idG9vbGtpdCIsIGZpbGVfcGF0aD0ic2NyaXB0cy9pbnN0YWxsLnB5IiwgYXJncz1bImtleXdvcmQiLCAuLi5dKWAuCkl0IGluc3RhbGxzIGhlbHBlcnMgaW50byBgLmc0YS9gIChleGNsdWRlZCBmcm9tIHlvdXIgcGF0Y2gpIGFuZCBwcmludHMgdGhlaXIgdXNhZ2UuCgpBZnRlcndhcmRzIGNhbGwgdGhlbSB3aXRoIGBydW5fY29tbWFuZGAgZnJvbSBgL3dvcmtzcGFjZWA6Ci0gYHB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF1gIHNlYXJjaCBjb2RlCi0gYHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dYCBzaG93IGRlZmluaXRpb25zIHdpdGggbGluZSBudW1iZXJzCi0gYHB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEVgIGZpbGUgb3V0bGluZQotIGBweXRob24zIC5nNGEvcnQucHkgRklMRV9PUl9NT0RVTEVgIHJlbGF0ZWQgdGVzdCBmaWxlcwotIGBweXRob24zIC5nNGEvdC5weSBURVNUX1RBUkdFVCBbLWsgRVhQUl1gIHJ1biB0YXJnZXRlZCB0ZXN0cywgc3VtbWFyaXplZAotIGBweXRob24zIC5nNGEvY2hrLnB5YCBjb21waWxlLWNoZWNrIGNoYW5nZWQgZmlsZXMgYW5kIHNob3cgdGhlIGRpZmYK", "skills/toolkit/scripts/_common.py": "IiIiU2hhcmVkIGhlbHBlcnMgZm9yIHRoZSBnNGEgdG9vbGtpdCAobm8gdGhpcmQtcGFydHkgaW1wb3J0cykuIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgoKU0tJUF9ESVJTID0geyIuZ2l0IiwgIi5nNGEiLCAibm9kZV9tb2R1bGVzIiwgIl9fcHljYWNoZV9fIiwgIi50b3giLCAiLm5veCIsICIudmVudiIsICJ2ZW52IiwgImVudiIsICJidWlsZCIsICJkaXN0IiwKICAgICAgICAgICAgICJzaXRlIiwgIi5teXB5X2NhY2hlIiwgIi5weXRlc3RfY2FjaGUiLCAiLnJ1ZmZfY2FjaGUiLCAiLmVnZ3MiLCAiaHRtbGNvdiJ9CkRPQ19ESVJTID0geyJkb2NzIiwgImRvYyIsICJkb2NzX3NyYyIsICJleGFtcGxlcyIsICJleGFtcGxlIiwgImJlbmNobWFya3MiLCAiYmVuY2htYXJrIiwgInNjcmlwdHMiLCAidG9vbHMifQpURVNUX1BBUlRTID0geyJ0ZXN0cyIsICJ0ZXN0IiwgInRlc3RpbmciLCAidW5pdHRlc3RzIn0KQ09ERV9FWFQgPSB7Ii5weSIsICIucHlpIn0KVEVYVF9FWFQgPSBDT0RFX0VYVCB8IHsiLnRvbWwiLCAiLmNmZyIsICIuaW5pIiwgIi50eHQiLCAiLm1kIiwgIi5yc3QiLCAiLnlhbWwiLCAiLnltbCIsICIuanNvbiIsICIuaHRtbCIsICIuamluamEiLAogICAgICAgICAgICAgICAgICAgICAgICIuajIiLCAiLnNxbCIsICIuc2giLCAiLmpzIiwgIi50cyIsICIuY3NzIn0KCgpkZWYgcmVwb19yb290KCkgLT4gcGF0aGxpYi5QYXRoOgogICAgcCA9IHBhdGhsaWIuUGF0aC5jd2QoKS5yZXNvbHZlKCkKICAgIGZvciBxIGluIChwLCAqcC5wYXJlbnRzKToKICAgICAgICBpZiAocSAvICIuZ2l0IikuZXhpc3RzKCk6CiAgICAgICAgICAgIHJldHVybiBxCiAgICByZXR1cm4gcAoKCmRlZiBpc190ZXN0X3BhdGgocmVsOiBwYXRobGliLlBhdGgpIC0+IGJvb2w6CiAgICBwYXJ0cyA9IHJlbC5wYXJ0cwogICAgbmFtZSA9IHJlbC5uYW1lCiAgICByZXR1cm4gKGFueSh4IGluIFRFU1RfUEFSVFMgZm9yIHggaW4gcGFydHNbOi0xXSkgb3IgbmFtZS5zdGFydHN3aXRoKCJ0ZXN0XyIpIG9yIG5hbWUuZW5kc3dpdGgoIl90ZXN0LnB5IikKICAgICAgICAgICAgb3IgbmFtZSA9PSAiY29uZnRlc3QucHkiKQoKCmRlZiBpc19kb2NfcGF0aChyZWw6IHBhdGhsaWIuUGF0aCkgLT4gYm9vbDoKICAgIHJldHVybiBib29sKHJlbC5wYXJ0cykgYW5kIHJlbC5wYXJ0c1swXSBpbiBET0NfRElSUwoKCmRlZiBpdGVyX2ZpbGVzKHJvb3Q6IHBhdGhsaWIuUGF0aCwgcGF0aHM9Tm9uZSwgaW5jbHVkZV90ZXN0cz1GYWxzZSwgaW5jbHVkZV9kb2NzPUZhbHNlLCBleHRzPUNPREVfRVhUKToKICAgIGJhc2VzID0gW3Jvb3QgLyBwIGZvciBwIGluIHBhdGhzXSBpZiBwYXRocyBlbHNlIFtyb290XQogICAgZm9yIGJhc2UgaW4gYmFzZXM6CiAgICAgICAgaWYgYmFzZS5pc19maWxlKCk6CiAgICAgICAgICAgIHlpZWxkIGJhc2UKICAgICAgICAgICAgY29udGludWUKICAgICAgICBmb3IgZGlycGF0aCwgZGlycywgZmlsZXMgaW4gb3Mud2FsayhiYXNlKToKICAgICAgICAgICAgZGlyc1s6XSA9IHNvcnRlZChkIGZvciBkIGluIGRpcnMgaWYgZCBub3QgaW4gU0tJUF9ESVJTIGFuZCBub3QgZC5zdGFydHN3aXRoKCIuIikpCiAgICAgICAgICAgIGZvciBmIGluIHNvcnRlZChmaWxlcyk6CiAgICAgICAgICAgICAgICBpZiBmLnN0YXJ0c3dpdGgoIi4iKToKICAgICAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICAgICAgZnAgPSBwYXRobGliLlBhdGgoZGlycGF0aCkgLyBmCiAgICAgICAgICAgICAgICBpZiBmcC5zdWZmaXggbm90IGluIGV4dHM6CiAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICByZWwgPSBmcC5yZWxhdGl2ZV90byhyb290KQogICAgICAgICAgICAgICAgZXhjZXB0IFZhbHVlRXJyb3I6CiAgICAgICAgICAgICAgICAgICAgcmVsID0gZnAKICAgICAgICAgICAgICAgIGlmIG5vdCBwYXRoczoKICAgICAgICAgICAgICAgICAgICBpZiBub3QgaW5jbHVkZV90ZXN0cyBhbmQgaXNfdGVzdF9wYXRoKHJlbCk6CiAgICAgICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICAgICAgaWYgbm90IGluY2x1ZGVfZG9jcyBhbmQgaXNfZG9jX3BhdGgocmVsKToKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICBpZiBmcC5zdGF0KCkuc3Rfc2l6ZSA+IDJfMDAwXzAwMDoKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIGV4Y2VwdCBPU0Vycm9yOgogICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICB5aWVsZCBmcAoKCmRlZiByZWFkKGZwOiBwYXRobGliLlBhdGgpIC0+IHN0cjoKICAgIHRyeToKICAgICAgICByZXR1cm4gZnAucmVhZF90ZXh0KGVuY29kaW5nPSJ1dGYtOCIsIGVycm9ycz0icmVwbGFjZSIpCiAgICBleGNlcHQgT1NFcnJvcjoKICAgICAgICByZXR1cm4gIiIKCgpkZWYgcmVsKGZwOiBwYXRobGliLlBhdGgsIHJvb3Q6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgdHJ5OgogICAgICAgIHJldHVybiBzdHIoZnAucmVsYXRpdmVfdG8ocm9vdCkpCiAgICBleGNlcHQgVmFsdWVFcnJvcjoKICAgICAgICByZXR1cm4gc3RyKGZwKQoKCmRlZiBjbGlwKHM6IHN0ciwgbjogaW50ID0gMjAwKSAtPiBzdHI6CiAgICBzID0gcy5yc3RyaXAoIlxuIikKICAgIHJldHVybiBzIGlmIGxlbihzKSA8PSBuIGVsc2Ugc1s6IG4gLSAzXSArICIuLi4iCgoKZGVmIGNsYWltX2Jhbm5lcigpIC0+IE5vbmU6CiAgICAiIiJJbnNpZGUgYSBzb2x2ZXIgd29ya3RyZWUsIHRlbGwgdGhlIHNvbHZlciB3aGVuIGFub3RoZXIgc29sdmVyIGFscmVhZHkgbGFuZGVkIGEgdmVyaWZpZWQgZml4LiIiIgogICAgdHJ5OgogICAgICAgIGhlcmUgPSBwYXRobGliLlBhdGguY3dkKCkucmVzb2x2ZSgpCiAgICAgICAgbWUgPSBuZXh0KChwLm5hbWVbMjpdIGZvciBwIGluIChoZXJlLCAqaGVyZS5wYXJlbnRzKSBpZiBwLm5hbWUuc3RhcnRzd2l0aCgiLnciKSBhbmQgcC5uYW1lWzI6XS5pc2RpZ2l0KCkpLCBOb25lKQogICAgICAgIGlmIG1lIGlzIE5vbmU6CiAgICAgICAgICAgIHJldHVybgogICAgICAgIHBrID0gcGF0aGxpYi5QYXRoKG9zLmVudmlyb24uZ2V0KCJUTVBESVIiKSBvciAiL3RtcCIpIC8gInBrIiAvICJjbGFpbWVkX2J5IgogICAgICAgIGlmIHBrLmV4aXN0cygpOgogICAgICAgICAgICB3aG8gPSBway5yZWFkX3RleHQoKS5zdHJpcCgpCiAgICAgICAgICAgIGlmIHdobyBhbmQgd2hvICE9IG1lOgogICAgICAgICAgICAgICAgcHJpbnQoZiJbTk9URV0gc29sdmVyIHt3aG99IGFscmVhZHkgbGFuZGVkIGEgdmVyaWZpZWQgZml4LiBJZiB5b3VyIG93biBmaXggaXMgbm90IHZlcmlmaWVkIHlldCwgIgogICAgICAgICAgICAgICAgICAgICAgZiJzdG9wIG5vdzogY2xhaW0gd2hhdCB5b3UgaGF2ZSAocHl0aG9uMyAuZzRhL3BrLnB5IGNsYWltIHttZX0pIGFuZCByZXBseSBET05FLiIpCiAgICBleGNlcHQgRXhjZXB0aW9uOiAgIyBub3FhOiBCTEUwMDEKICAgICAgICBwYXNzCg==", "skills/toolkit/scripts/chk.py": "IiIiQ2hlY2sgeW91ciBjaGFuZ2VzOiBjb21waWxlIGNoYW5nZWQgUHl0aG9uIGZpbGVzLCBmbGFnIHBhdGNoIGhhemFyZHMsIHNob3cgdGhlIGRpZmYuCgpweXRob24zIC5nNGEvY2hrLnB5IFstLWZ1bGxdCiIiIgppbXBvcnQgcGF0aGxpYgppbXBvcnQgcHlfY29tcGlsZQppbXBvcnQgcmUKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciAgIyBub3FhOiBFNDAyCgpmdWxsID0gIi0tZnVsbCIgaW4gc3lzLmFyZ3YKCgpkZWYgZ2l0KCphcmdzOiBzdHIpIC0+IHN0cjoKICAgIHJldHVybiBzdWJwcm9jZXNzLnJ1bihbImdpdCIsICphcmdzXSwgY2FwdHVyZV9vdXRwdXQ9VHJ1ZSwgdGV4dD1UcnVlKS5zdGRvdXQKCgpzdWJwcm9jZXNzLnJ1bihbImdpdCIsICJhZGQiLCAiLU4iLCAiLiJdLCBjYXB0dXJlX291dHB1dD1UcnVlKQpzdGF0dXMgPSBbbG4gZm9yIGxuIGluIGdpdCgic3RhdHVzIiwgIi0tcG9yY2VsYWluIikuc3BsaXRsaW5lcygpIGlmIGxuLnN0cmlwKCldCmNoYW5nZWQgPSBbbG5bMzpdLnN0cmlwKCkgZm9yIGxuIGluIHN0YXR1c10KcHJvYmxlbXMgPSBbXQpmb3IgZiBpbiBjaGFuZ2VkOgogICAgcCA9IHBhdGhsaWIuUGF0aChmKQogICAgbmFtZSA9IHAubmFtZQogICAgaWYgcC5zdWZmaXggPT0gIi5weSIgYW5kIHAuZXhpc3RzKCk6CiAgICAgICAgdHJ5OgogICAgICAgICAgICBweV9jb21waWxlLmNvbXBpbGUoc3RyKHApLCBkb3JhaXNlPVRydWUpCiAgICAgICAgZXhjZXB0IHB5X2NvbXBpbGUuUHlDb21waWxlRXJyb3IgYXMgZToKICAgICAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiU1lOVEFYIEVSUk9SIHtmfToge3N0cihlLm1zZykuc3RyaXAoKS5zcGxpdGxpbmVzKClbLTFdWzoyMDBdfSIpCiAgICBpZiBuYW1lLnN0YXJ0c3dpdGgoInRlc3RfIikgb3IgbmFtZS5lbmRzd2l0aCgiX3Rlc3QucHkiKSBvciBhbnkoeCBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGZvciB4IGluIHAucGFydHMpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHRlc3QgZmlsZTsgdGVzdCBjaGFuZ2VzIGFyZSBkaXNjYXJkZWQgYnkgdGhlIGdyYWRlciIpCiAgICBpZiBuYW1lIGluICgiY29uZnRlc3QucHkiLCAicHl0ZXN0LmluaSIsICJweXByb2plY3QudG9tbCIsICJzZXR1cC5jZmciLCAidG94LmluaSIpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHJ1bm5lci9jb25maWcgZmlsZTsgY2hhbmdlcyB0byBpdCBhcmUgZGlzY2FyZGVkIGJ5IHRoZSBncmFkZXIiKQogICAgaWYgcmUuc2VhcmNoKHIiKF58LykocmVwcm98c2NyYXRjaHx0bXB8ZGVidWcpW14vXSpcLnB5JCIsIGYpIG9yIHAuc3VmZml4IGluICgiLm9yaWciLCAiLnJlaiIsICIuYmFrIik6CiAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiV0FSTklORyB7Zn0gbG9va3MgbGlrZSBhIHNjcmF0Y2ggZmlsZSBpbnNpZGUgdGhlIHJlcG87IGRlbGV0ZSBpdCBvciBtb3ZlIGl0IHRvIC90bXAiKQpwcmludCgiY2hhbmdlZCBmaWxlczoiLCAiLCAiLmpvaW4oY2hhbmdlZCkgaWYgY2hhbmdlZCBlbHNlICIobm9uZSkiKQpmb3IgeCBpbiBwcm9ibGVtczoKICAgIHByaW50KHgpCnN0YXQgPSBnaXQoImRpZmYiLCAiLS1zdGF0IiwgIkhFQUQiKQpwcmludChzdGF0LnN0cmlwKCkuc3BsaXRsaW5lcygpWy0xXSBpZiBzdGF0LnN0cmlwKCkgZWxzZSAibm8gZGlmZiB2cyBIRUFEIikKZGlmZiA9IGdpdCgiZGlmZiIsICItVTIiLCAiSEVBRCIpCmxpbmVzID0gZGlmZi5zcGxpdGxpbmVzKCkKY2FwID0gNDAwIGlmIGZ1bGwgZWxzZSAxMjAKcHJpbnQoIlxuIi5qb2luKGxpbmVzWzpjYXBdKSkKaWYgbGVuKGxpbmVzKSA+IGNhcDoKICAgIHByaW50KGYiLi4uIHtsZW4obGluZXMpIC0gY2FwfSBtb3JlIGRpZmYgbGluZXMgKC0tZnVsbCB0byBzZWUgYWxsKSIpCmNsYWltX2Jhbm5lcigpCg==", "skills/toolkit/scripts/def.py": "IiIiU2hvdyB0aGUgc291cmNlIG9mIGRlZmluaXRpb25zIChmdW5jdGlvbnMsIGNsYXNzZXMsIG1ldGhvZHMsIG1vZHVsZSBjb25zdGFudHMpIHdpdGggbGluZSBudW1iZXJzLgoKcHl0aG9uMyAuZzRhL2RlZi5weSBOQU1FIFtOQU1FIC4uLl0gWy0tdGVzdHNdIFstLW1heC1saW5lcyBOXQpOQU1FIGZvcm1zOiBmdW5jLCBDbGFzcywgQ2xhc3MubWV0aG9kLCBwa2cubW9kdWxlLmZ1bmMsIHBrZy5tb2R1bGUuQ2xhc3MubWV0aG9kLCBDT05TVEFOVAoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhc3QKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IHJlCmltcG9ydCBzeXMKCnN5cy5wYXRoLmluc2VydCgwLCBzdHIocGF0aGxpYi5QYXRoKF9fZmlsZV9fKS5yZXNvbHZlKCkucGFyZW50KSkKZnJvbSBfY29tbW9uIGltcG9ydCBjbGFpbV9iYW5uZXIsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCmFwID0gYXJncGFyc2UuQXJndW1lbnRQYXJzZXIoKQphcC5hZGRfYXJndW1lbnQoIm5hbWVzIiwgbmFyZ3M9IisiKQphcC5hZGRfYXJndW1lbnQoIi0tdGVzdHMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi0tbWF4LWxpbmVzIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MTIwKQphID0gYXAucGFyc2VfYXJncygpCnJvb3QgPSByZXBvX3Jvb3QoKQoKCmRlZiBkZWZzX2luKHRyZWUpOgogICAgIiIiWWllbGQgKHF1YWxuYW1lLCBub2RlLCBraW5kKSBmb3IgZGVmczsgYXNzaWdubWVudHMgYXQgbW9kdWxlL2NsYXNzIGxldmVsIGFzIGNvbnN0YW50cy4iIiIKICAgIHN0YWNrID0gWyh0cmVlLCAiIildCiAgICB3aGlsZSBzdGFjazoKICAgICAgICBub2RlLCBwcmVmaXggPSBzdGFjay5wb3AoKQogICAgICAgIGZvciBjaCBpbiBhc3QuaXRlcl9jaGlsZF9ub2Rlcyhub2RlKToKICAgICAgICAgICAgaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgcSA9IGYie3ByZWZpeH17Y2gubmFtZX0iCiAgICAgICAgICAgICAgICB5aWVsZCBxLCBjaCwgImNsYXNzIiBpZiBpc2luc3RhbmNlKGNoLCBhc3QuQ2xhc3NEZWYpIGVsc2UgImRlZiIKICAgICAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZikgb3IgcHJlZml4ID09ICIiOgogICAgICAgICAgICAgICAgICAgIHN0YWNrLmFwcGVuZCgoY2gsIHEgKyAiLiIpKQogICAgICAgICAgICBlbGlmIGlzaW5zdGFuY2UoY2gsIChhc3QuQXNzaWduLCBhc3QuQW5uQXNzaWduKSkgYW5kIGlzaW5zdGFuY2Uobm9kZSwgKGFzdC5Nb2R1bGUsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgdGFyZ2V0cyA9IGNoLnRhcmdldHMgaWYgaXNpbnN0YW5jZShjaCwgYXN0LkFzc2lnbikgZWxzZSBbY2gudGFyZ2V0XQogICAgICAgICAgICAgICAgZm9yIHQgaW4gdGFyZ2V0czoKICAgICAgICAgICAgICAgICAgICBpZiBpc2luc3RhbmNlKHQsIGFzdC5OYW1lKToKICAgICAgICAgICAgICAgICAgICAgICAgeWllbGQgZiJ7cHJlZml4fXt0LmlkfSIsIGNoLCAiYXNzaWduIgoKCmRlZiBtb2R1bGVfb2YoZnA6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgciA9IHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKS53aXRoX3N1ZmZpeCgiIikKICAgIHBhcnRzID0gbGlzdChyLnBhcnRzKQogICAgaWYgcGFydHMgYW5kIHBhcnRzWzBdID09ICJzcmMiOgogICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICBpZiBwYXJ0cyBhbmQgcGFydHNbLTFdID09ICJfX2luaXRfXyI6CiAgICAgICAgcGFydHMgPSBwYXJ0c1s6LTFdCiAgICByZXR1cm4gIi4iLmpvaW4ocGFydHMpCgoKdG90YWxfcHJpbnRlZCA9IDAKZm9yIG5hbWUgaW4gYS5uYW1lczoKICAgIGxhc3QgPSBuYW1lLnNwbGl0KCIuIilbLTFdCiAgICByeCA9IHJlLmNvbXBpbGUocmYiKGRlZnxjbGFzcylccyt7cmUuZXNjYXBlKGxhc3QpfVxifF5ccyp7cmUuZXNjYXBlKGxhc3QpfVxzKls6PV0iLCByZS5NKQogICAgbWF0Y2hlcyA9IFtdCiAgICBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMpOgogICAgICAgIHNyYyA9IHJlYWQoZnApCiAgICAgICAgaWYgbm90IHJ4LnNlYXJjaChzcmMpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRyeToKICAgICAgICAgICAgdHJlZSA9IGFzdC5wYXJzZShzcmMpCiAgICAgICAgZXhjZXB0IFN5bnRheEVycm9yOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIG1vZCA9IG1vZHVsZV9vZihmcCkKICAgICAgICBmb3IgcSwgbm9kZSwga2luZCBpbiBkZWZzX2luKHRyZWUpOgogICAgICAgICAgICBmdWxsID0gZiJ7bW9kfS57cX0iIGlmIG1vZCBlbHNlIHEKICAgICAgICAgICAgaWYgcSA9PSBuYW1lIG9yIGZ1bGwgPT0gbmFtZSBvciBmdWxsLmVuZHN3aXRoKCIuIiArIG5hbWUpIG9yIChxLnNwbGl0KCIuIilbLTFdID09IG5hbWUpOgogICAgICAgICAgICAgICAgbWF0Y2hlcy5hcHBlbmQoKGZwLCBub2RlLCBraW5kLCBxLCBzcmMpKQogICAgaWYgbm90IG1hdGNoZXM6CiAgICAgICAgcHJpbnQoZiI9PSB7bmFtZX06IG5vIGRlZmluaXRpb24gZm91bmQiICsgKCIiIGlmIGEudGVzdHMgZWxzZSAiIG91dHNpZGUgdGVzdHMgKHRyeSAtLXRlc3RzKSIpKQogICAgICAgIGNvbnRpbnVlCiAgICBleGFjdCA9IFttIGZvciBtIGluIG1hdGNoZXMgaWYgbVszXSA9PSBuYW1lIG9yIG1bM10uZW5kc3dpdGgoIi4iICsgbmFtZSldCiAgICBtYXRjaGVzID0gZXhhY3Qgb3IgbWF0Y2hlcwogICAgaWYgbGVuKG1hdGNoZXMpID4gNjoKICAgICAgICBwcmludChmIj09IHtuYW1lfToge2xlbihtYXRjaGVzKX0gZGVmaW5pdGlvbnM7IGxvY2F0aW9uczoiKQogICAgICAgIGZvciBmcCwgbm9kZSwga2luZCwgcSwgXyBpbiBtYXRjaGVzWzozMF06CiAgICAgICAgICAgIHByaW50KGYiICB7cmVsKGZwLCByb290KX06e25vZGUubGluZW5vfSB7a2luZH0ge3F9IikKICAgICAgICBjb250aW51ZQogICAgZm9yIGZwLCBub2RlLCBraW5kLCBxLCBzcmMgaW4gbWF0Y2hlczoKICAgICAgICBsaW5lcyA9IHNyYy5zcGxpdGxpbmVzKCkKICAgICAgICBzdGFydCA9IG1pbihbbm9kZS5saW5lbm9dICsgW2QubGluZW5vIGZvciBkIGluIGdldGF0dHIobm9kZSwgImRlY29yYXRvcl9saXN0IiwgW10pXSkKICAgICAgICBlbmQgPSBnZXRhdHRyKG5vZGUsICJlbmRfbGluZW5vIiwgbm9kZS5saW5lbm8pIG9yIG5vZGUubGluZW5vCiAgICAgICAgbiA9IGVuZCAtIHN0YXJ0ICsgMQogICAgICAgIHByaW50KGYiPT0ge3JlbChmcCwgcm9vdCl9OntzdGFydH0te2VuZH0ge2tpbmR9IHtxfSAoe259IGxpbmVzKSIpCiAgICAgICAgYnVkZ2V0ID0gYS5tYXhfbGluZXMgaWYgbGVuKG1hdGNoZXMpID09IDEgZWxzZSBtYXgoNDAsIGEubWF4X2xpbmVzIC8vIGxlbihtYXRjaGVzKSkKICAgICAgICBmb3IgaSBpbiByYW5nZShzdGFydCAtIDEsIG1pbihlbmQsIHN0YXJ0IC0gMSArIGJ1ZGdldCkpOgogICAgICAgICAgICBwcmludChmIntpICsgMTo+NX0gIHtsaW5lc1tpXX0iKQogICAgICAgIGlmIG4gPiBidWRnZXQ6CiAgICAgICAgICAgIHByaW50KGYiICAuLi4ge24gLSBidWRnZXR9IG1vcmUgbGluZXMgKHJlYWRfZmlsZSB7cmVsKGZwLCByb290KX0ge3N0YXJ0ICsgYnVkZ2V0fSB7ZW5kfSkiKQogICAgICAgIHRvdGFsX3ByaW50ZWQgKz0gbWluKG4sIGJ1ZGdldCkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/install.py": "IiIiSW5zdGFsbCB0aGUgZzRhIGhlbHBlciBjb21tYW5kcyBpbnRvIDx3b3Jrc3BhY2U+Ly5nNGEgKGdpdC1leGNsdWRlZCkgYW5kIHByaW50IGEgc2hvcnQgb3JpZW50YXRpb24uCgpVc2FnZSAodmlhIHJ1bl9za2lsbF9zY3JpcHQpOiBhcmdzID0gb3B0aW9uYWwga2V5d29yZHMgdG8gc2VhcmNoIGZvciByaWdodCBhd2F5LCBlLmcuIFsicGFyc2Vfc2l6ZSIsICJLQiJdLgpXb3JrcyBpbiBib3RoIHRoZSBEb2NrZXIgc2FuZGJveCAoL3dvcmtzcGFjZSkgYW5kIHRoZSBzdWJwcm9jZXNzIHNhbmRib3ggKHJlYWwgcGF0aCBkaWZmZXJzKS4KIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgoKZGVmIGZpbmRfd29ya3NwYWNlKCkgLT4gcGF0aGxpYi5QYXRoOgogICAgZm9yIGEgaW4gZ2V0YXR0cihzeXMsICJvcmlnX2FyZ3YiLCBbXSlbMTpdOgogICAgICAgIGlmIGEuZW5kc3dpdGgoIi5weSIpIGFuZCAiLmFka19leGVjXyIgaW4gYToKICAgICAgICAgICAgcCA9IHBhdGhsaWIuUGF0aChhKS5yZXNvbHZlKCkucGFyZW50CiAgICAgICAgICAgIGlmIChwIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgICAgIHJldHVybiBwCiAgICBmb3IgY2FuZCBpbiAob3MuZW52aXJvbi5nZXQoIlBXRCIsICIiKSwgIi93b3Jrc3BhY2UiKToKICAgICAgICBpZiBjYW5kIGFuZCAocGF0aGxpYi5QYXRoKGNhbmQpIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgcmV0dXJuIHBhdGhsaWIuUGF0aChjYW5kKQogICAgcmFpc2UgU3lzdGVtRXhpdCgid29ya3NwYWNlIG5vdCBmb3VuZCIpCgoKV1MgPSBmaW5kX3dvcmtzcGFjZSgpCkhFUkUgPSBwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQKREVTVCA9IFdTIC8gIi5nNGEiCkRFU1QubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKZm9yIG5hbWUgaW4gKCJzLnB5IiwgImRlZi5weSIsICJvdXRsaW5lLnB5IiwgInQucHkiLCAicnQucHkiLCAiY2hrLnB5IiwgInBrLnB5IiwgIl9jb21tb24ucHkiKToKICAgIHNyYyA9IEhFUkUgLyBuYW1lCiAgICBpZiBzcmMuZXhpc3RzKCk6CiAgICAgICAgc2h1dGlsLmNvcHlmaWxlKHNyYywgREVTVCAvIG5hbWUpCmV4Y2wgPSBXUyAvICIuZ2l0IiAvICJpbmZvIiAvICJleGNsdWRlIgpleGNsLnBhcmVudC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCmN1ciA9IGV4Y2wucmVhZF90ZXh0KCkgaWYgZXhjbC5leGlzdHMoKSBlbHNlICIiCmlmICIuZzRhLyIgbm90IGluIGN1cjoKICAgIGV4Y2wud3JpdGVfdGV4dChjdXIgKyAoIiIgaWYgY3VyLmVuZHN3aXRoKCJcbiIpIG9yIG5vdCBjdXIgZWxzZSAiXG4iKSArICIuZzRhL1xuIikKCiMgLS0tLSBvcmllbnRhdGlvbjogcGFja2FnZXMsIHRlc3RzLCBsYXlvdXQKU0tJUCA9IHsiLmdpdCIsICIuZzRhIiwgIm5vZGVfbW9kdWxlcyIsICJfX3B5Y2FjaGVfXyIsICIudG94IiwgIi52ZW52IiwgInZlbnYiLCAiYnVpbGQiLCAiZGlzdCIsICJzaXRlIiwgIi5teXB5X2NhY2hlIn0KcGtncywgdGVzdHMsIG5fcHkgPSBbXSwgW10sIDAKZm9yIHJvb3QsIGRpcnMsIGZpbGVzIGluIG9zLndhbGsoV1MpOgogICAgZGlyc1s6XSA9IFtkIGZvciBkIGluIGRpcnMgaWYgZCBub3QgaW4gU0tJUCBhbmQgbm90IGQuc3RhcnRzd2l0aCgiLiIpXQogICAgcmVsID0gcGF0aGxpYi5QYXRoKHJvb3QpLnJlbGF0aXZlX3RvKFdTKQogICAgcHlmID0gW2YgZm9yIGYgaW4gZmlsZXMgaWYgZi5lbmRzd2l0aCgiLnB5IildCiAgICBuX3B5ICs9IGxlbihweWYpCiAgICBpZiAiX19pbml0X18ucHkiIGluIGZpbGVzIGFuZCBsZW4ocmVsLnBhcnRzKSA8PSAyIGFuZCBub3QgYW55KHAuc3RhcnRzd2l0aCgidGVzdCIpIGZvciBwIGluIHJlbC5wYXJ0cyk6CiAgICAgICAgaWYgcmVsLnBhcnRzIGFuZCAobGVuKHJlbC5wYXJ0cykgPT0gMSBvciByZWwucGFydHNbMF0gPT0gInNyYyIpOgogICAgICAgICAgICBwa2dzLmFwcGVuZChzdHIocmVsKSkKICAgIGlmIHJlbC5wYXJ0cyBhbmQgcmVsLnBhcnRzWy0xXSBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGFuZCBsZW4ocmVsLnBhcnRzKSA8PSAzOgogICAgICAgIHRlc3RzLmFwcGVuZChzdHIocmVsKSkKcHJpbnQoZiJ3b3Jrc3BhY2U6IHtXU30gfCBweXRob24gZmlsZXM6IHtuX3B5fSIpCnByaW50KCJwYWNrYWdlczoiLCAiLCAiLmpvaW4oc29ydGVkKHBrZ3MpWzoxMl0pIG9yICIoZmxhdCBsYXlvdXQpIikKcHJpbnQoInRlc3QgZGlyczoiLCAiLCAiLmpvaW4oc29ydGVkKHRlc3RzKVs6OF0pIG9yICIobm9uZSBmb3VuZCkiKQpwcmludCgiIiJoZWxwZXJzIChydW4gd2l0aCBydW5fY29tbWFuZCBmcm9tIC93b3Jrc3BhY2U7IGFsbCBvdXRwdXQgaXMgY29tcGFjdCk6CiAgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVggW1BBVEggLi4uXSBbLS10ZXN0c10gWy0tYWxsXSAgIHNlYXJjaCBjb2RlIChza2lwcyB0ZXN0cy9kb2NzIHVubGVzcyAtLXRlc3RzLy0tYWxsKQogIHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dICAgICAgICAgICAgICAgICAgICBzaG93IGRlZmluaXRpb24ocykgd2l0aCBsaW5lIG51bWJlcnMgKENsYXNzLCBmdW5jLCBDbGFzcy5tZXRob2QsIENPTlNUKQogIHB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEUgICAgICAgICAgICAgICAgICAgICAgICAgICBjbGFzc2VzL2Z1bmN0aW9ucyB3aXRoIGxpbmUgbnVtYmVycwogIHB5dGhvbjMgLmc0YS9ydC5weSBGSUxFX09SX01PRFVMRSAgICAgICAgICAgICAgICAgICAgICBsaWtlbHkgdGVzdCBmaWxlcyBmb3IgYSBzb3VyY2UgZmlsZQogIHB5dGhvbjMgLmc0YS90LnB5IFRFU1RfVEFSR0VUIFstayBFWFBSXSAgICAgICAgICAgICAgICBydW4gcHl0ZXN0IG9uIGEgdGFyZ2V0LCBzdW1tYXJpemVkIChuZXZlciBydW4gdGhlIHdob2xlIHN1aXRlKQogIHB5dGhvbjMgLmc0YS9jaGsucHkgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBjb21waWxlLWNoZWNrIGNoYW5nZWQgZmlsZXMgKyBzaG93IHlvdXIgZGlmZiIiIikKcGtfayA9IG5leHQoKGludChhLnNwbGl0KCI9IiwgMSlbMV0pIGZvciBhIGluIHN5cy5hcmd2WzE6XSBpZiBhLnN0YXJ0c3dpdGgoIi0tcGs9IikpLCAwKQppZiBwa19rOgogICAgciA9IHN1YnByb2Nlc3MucnVuKFtzeXMuZXhlY3V0YWJsZSwgc3RyKERFU1QgLyAicGsucHkiKSwgInNldHVwIiwgc3RyKHBrX2spXSwgY3dkPVdTLCBjYXB0dXJlX291dHB1dD1UcnVlLCB0ZXh0PVRydWUpCiAgICBwcmludCgoci5zdGRvdXQgKyByLnN0ZGVycikuc3RyaXAoKVstNTAwOl0pCmt3cyA9IFthIGZvciBhIGluIHN5cy5hcmd2WzE6XSBpZiBhLnN0cmlwKCkgYW5kIG5vdCBhLnN0YXJ0c3dpdGgoIi0tcGs9IildCmlmIGt3czoKICAgIHByaW50KCJcbnNlYXJjaDoiLCAiIHwgIi5qb2luKGt3cykpCiAgICBwYXR0ZXJuID0gInwiLmpvaW4ocmUuZXNjYXBlKGspIGZvciBrIGluIGt3cykKICAgIHN1YnByb2Nlc3MucnVuKFtzeXMuZXhlY3V0YWJsZSwgc3RyKERFU1QgLyAicy5weSIpLCBwYXR0ZXJuLCAiLW4iLCAiMjUiXSwgY3dkPVdTKQo=", "skills/toolkit/scripts/outline.py": "IiIiT3V0bGluZSBhIFB5dGhvbiBmaWxlOiBjbGFzc2VzLCBmdW5jdGlvbnMgYW5kIG1ldGhvZHMgd2l0aCBsaW5lIHJhbmdlcyBhbmQgc2lnbmF0dXJlcy4KCnB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEUgW0ZJTEUgLi4uXQoiIiIKaW1wb3J0IGFzdAppbXBvcnQgcGF0aGxpYgppbXBvcnQgc3lzCgpmb3IgYXJnIGluIHN5cy5hcmd2WzE6XSBvciBbIi4iXToKICAgIGZwID0gcGF0aGxpYi5QYXRoKGFyZykKICAgIGlmIG5vdCBmcC5pc19maWxlKCk6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogbm90IGEgZmlsZSIpCiAgICAgICAgY29udGludWUKICAgIHNyYyA9IGZwLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiLCBlcnJvcnM9InJlcGxhY2UiKQogICAgdHJ5OgogICAgICAgIHRyZWUgPSBhc3QucGFyc2Uoc3JjKQogICAgZXhjZXB0IFN5bnRheEVycm9yIGFzIGU6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogc3ludGF4IGVycm9yIGxpbmUge2UubGluZW5vfToge2UubXNnfSIpCiAgICAgICAgY29udGludWUKICAgIHByaW50KGYiPT0ge2FyZ30gKHtsZW4oc3JjLnNwbGl0bGluZXMoKSl9IGxpbmVzKSIpCiAgICBvdXQgPSBbXQoKICAgIGRlZiBzaWcoZm4pIC0+IHN0cjoKICAgICAgICB0cnk6CiAgICAgICAgICAgIHMgPSBhc3QudW5wYXJzZShmbi5hcmdzKQogICAgICAgIGV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgICAgICAgICBzID0gIi4uLiIKICAgICAgICBzID0gcyBpZiBsZW4ocykgPD0gOTAgZWxzZSBzWzo4N10gKyAiLi4uIgogICAgICAgIHJldHVybiBmIih7c30pIgoKICAgIGRlZiB3YWxrKG5vZGUsIGRlcHRoKToKICAgICAgICBmb3IgY2ggaW4gYXN0Lml0ZXJfY2hpbGRfbm9kZXMobm9kZSk6CiAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZik6CiAgICAgICAgICAgICAgICBiYXNlcyA9ICIsICIuam9pbihhc3QudW5wYXJzZShiKSBmb3IgYiBpbiBjaC5iYXNlcylbOjYwXQogICAgICAgICAgICAgICAgb3V0LmFwcGVuZChmInsnICAnICogZGVwdGh9e2NoLmxpbmVub30te2NoLmVuZF9saW5lbm99IGNsYXNzIHtjaC5uYW1lfSh7YmFzZXN9KSIpCiAgICAgICAgICAgICAgICB3YWxrKGNoLCBkZXB0aCArIDEpCiAgICAgICAgICAgIGVsaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYpKToKICAgICAgICAgICAgICAgIHByZSA9ICJhc3luYyBkZWYiIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5Bc3luY0Z1bmN0aW9uRGVmKSBlbHNlICJkZWYiCiAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYieycgICcgKiBkZXB0aH17Y2gubGluZW5vfS17Y2guZW5kX2xpbmVub30ge3ByZX0ge2NoLm5hbWV9e3NpZyhjaCl9IikKICAgIHdhbGsodHJlZSwgMCkKICAgIGlmIGxlbihvdXQpID4gMjIwOgogICAgICAgIHByaW50KCJcbiIuam9pbihvdXRbOjIyMF0pICsgZiJcbi4uLiB7bGVuKG91dCkgLSAyMjB9IG1vcmUiKQogICAgZWxzZToKICAgICAgICBwcmludCgiXG4iLmpvaW4ob3V0KSBvciAiKG5vIGNsYXNzZXMgb3IgZnVuY3Rpb25zKSIpCg==", "skills/toolkit/scripts/pk.py": "IiIiUGFyYWxsZWwtYXR0ZW1wdCAoUC1LKSBoZWxwZXJzLiBSdW4gZnJvbSAvd29ya3NwYWNlICh0aGUgbGVhZCkgb3IgZnJvbSBhIHNvbHZlciB3b3JrdHJlZSAvd29ya3NwYWNlLy53Ti4KCnB5dGhvbjMgLmc0YS9way5weSBzZXR1cCBLICAgICAgICAgIGNyZWF0ZSBLIGdpdCB3b3JrdHJlZXMgLncxLi53SyAoZ2l0LWV4Y2x1ZGVkKSB3aXRoIHRoZSB0b29sa2l0IGNvcGllZCBpbgpweXRob24zIC5nNGEvcGsucHkgY2xhaW0gTiAgICAgICAgICBzb2x2ZXIgTjogaWYgdGhlIG1haW4gdHJlZSBoYXMgbm8gZml4IHlldCwgYXBwbHkgd29ya3RyZWUgTidzIGRpZmYgdG8gaXQgKGF0b21pYykKcHl0aG9uMyAuZzRhL3BrLnB5IGV2YWwgICAgICAgICAgICAgbGVhZDogY3Jvc3MtZXZhbHVhdGUgYWxsIGNhbmRpZGF0ZXMgYW5kIHJlY29tbWVuZCBvbmUKcHl0aG9uMyAuZzRhL3BrLnB5IGFwcGx5IE58YXV0byAgICAgbGVhZDogbWFrZSB0aGUgbWFpbiB0cmVlIGNvbnRhaW4gZXhhY3RseSBjYW5kaWRhdGUgTidzIGNoYW5nZQpweXRob24zIC5nNGEvcGsucHkgc2hvdyBOICAgICAgICAgICBwcmludCBjYW5kaWRhdGUgTidzIGRpZmYKU29sdmVycyBzYXZlOiAvdG1wL3BrL3JlcHJvX04ucHkgKGV4aXQgMCA9IGV4cGVjdGVkIGJlaGF2aW9yKSwgL3RtcC9way90ZXN0c19OLnR4dCAocHl0ZXN0IHRhcmdldHMpLCAvdG1wL3BrL3N1bW1hcnlfTi50eHQKIiIiCmltcG9ydCBqc29uCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpQSyA9IHBhdGhsaWIuUGF0aChvcy5lbnZpcm9uLmdldCgiVE1QRElSIikgb3IgIi90bXAiKSAvICJwayIgICAjIHNhbWUgZGlyIHNoZWxsIGNvbW1hbmRzIHJlYWNoIGFzIC90bXAvcGsgKHNhbmRib3gtYXdhcmUpClRFU1RfUkVTVUxUUzogZGljdCA9IHt9CgoKZGVmIG1haW5fcm9vdCgpIC0+IHBhdGhsaWIuUGF0aDoKICAgIHAgPSBwYXRobGliLlBhdGguY3dkKCkucmVzb2x2ZSgpCiAgICBmb3IgcSBpbiAocCwgKnAucGFyZW50cyk6CiAgICAgICAgZyA9IHEgLyAiLmdpdCIKICAgICAgICBpZiBnLmlzX2RpcigpOgogICAgICAgICAgICByZXR1cm4gcQogICAgICAgIGlmIGcuaXNfZmlsZSgpOiAgICMgaW5zaWRlIGEgd29ya3RyZWU6IHRoZSBtYWluIHRyZWUgaXMgaXRzIHBhcmVudCBkaXJlY3RvcnkKICAgICAgICAgICAgcmV0dXJuIHEucGFyZW50CiAgICByZXR1cm4gcAoKClJPT1QgPSBtYWluX3Jvb3QoKQoKCmRlZiBzaChjbWQsIGN3ZD1Ob25lLCBlbnY9Tm9uZSwgdGltZW91dD0xMjApOgogICAgdHJ5OgogICAgICAgIHIgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGN3ZD1jd2QsIGVudj1lbnYsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD10aW1lb3V0LAogICAgICAgICAgICAgICAgICAgICAgICAgICBzaGVsbD1pc2luc3RhbmNlKGNtZCwgc3RyKSkKICAgICAgICByZXR1cm4gci5yZXR1cm5jb2RlLCByLnN0ZG91dCArIHIuc3RkZXJyCiAgICBleGNlcHQgc3VicHJvY2Vzcy5UaW1lb3V0RXhwaXJlZDoKICAgICAgICByZXR1cm4gMTI0LCAiVElNRU9VVCIKCgpkZWYgd3QobikgLT4gcGF0aGxpYi5QYXRoOgogICAgcmV0dXJuIFJPT1QgLyBmIi53e259IgoKCmRlZiB3b3JrdHJlZXMoKToKICAgIHJldHVybiBzb3J0ZWQoKGludChwLm5hbWVbMjpdKSwgcCkgZm9yIHAgaW4gUk9PVC5nbG9iKCIudyoiKSBpZiBwLm5hbWVbMjpdLmlzZGlnaXQoKSBhbmQgKHAgLyAiLmdpdCIpLmV4aXN0cygpKQoKCmRlZiBjYW5kX2RpZmYocGF0aDogcGF0aGxpYi5QYXRoKSAtPiBzdHI6CiAgICBzaChbImdpdCIsICJhZGQiLCAiLU4iLCAiLiJdLCBjd2Q9cGF0aCkKICAgIHJldHVybiBzaChbImdpdCIsICJkaWZmIiwgIkhFQUQiLCAiLS0iLCAiLiIsICI6KGV4Y2x1ZGUpLmc0YSJdLCBjd2Q9cGF0aClbMV0KCgpkZWYgaXNfdGVzdGlzaChmOiBzdHIpIC0+IGJvb2w6CiAgICBuID0gcGF0aGxpYi5QdXJlUG9zaXhQYXRoKGYpCiAgICByZXR1cm4gKG4ubmFtZS5zdGFydHN3aXRoKCJ0ZXN0XyIpIG9yIG4ubmFtZS5lbmRzd2l0aCgiX3Rlc3QucHkiKSBvciBuLm5hbWUgPT0gImNvbmZ0ZXN0LnB5IgogICAgICAgICAgICBvciBhbnkoeCBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGZvciB4IGluIG4ucGFydHNbOi0xXSkpCgoKZGVmIHNvdXJjZV9vbmx5KGRpZmY6IHN0cikgLT4gc3RyOgogICAgIiIiRHJvcCBmaWxlIHNlY3Rpb25zIHRvdWNoaW5nIHRlc3RzL2NvbmZpZyAodGhlIGdyYWRlciBkaXNjYXJkcyB0aGVtIGFueXdheSkuIiIiCiAgICBvdXQsIGtlZXAgPSBbXSwgVHJ1ZQogICAgZm9yIGxpbmUgaW4gZGlmZi5zcGxpdGxpbmVzKGtlZXBlbmRzPVRydWUpOgogICAgICAgIG0gPSByZS5tYXRjaChyIl5kaWZmIC0tZ2l0IGEvKFxTKykgYi8oXFMrKSIsIGxpbmUpCiAgICAgICAgaWYgbToKICAgICAgICAgICAgZiA9IG0uZ3JvdXAoMikKICAgICAgICAgICAga2VlcCA9IG5vdCAoaXNfdGVzdGlzaChmKSBvciBwYXRobGliLlB1cmVQb3NpeFBhdGgoZikubmFtZSBpbgogICAgICAgICAgICAgICAgICAgICAgICAoInB5dGVzdC5pbmkiLCAicHlwcm9qZWN0LnRvbWwiLCAic2V0dXAuY2ZnIiwgInRveC5pbmkiKSkKICAgICAgICBpZiBrZWVwOgogICAgICAgICAgICBvdXQuYXBwZW5kKGxpbmUpCiAgICByZXR1cm4gIiIuam9pbihvdXQpCgoKZGVmIGVudl9mb3IocGF0aDogcGF0aGxpYi5QYXRoKToKICAgIGVudiA9IGRpY3Qob3MuZW52aXJvbiwgUFlUSE9ORE9OVFdSSVRFQllURUNPREU9IjEiKQogICAgZXh0cmEgPSBbc3RyKHApIGZvciBwIGluIChwYXRoIC8gInNyYyIsIHBhdGgpIGlmIHAuaXNfZGlyKCldCiAgICBlbnZbIlBZVEhPTlBBVEgiXSA9IG9zLnBhdGhzZXAuam9pbihleHRyYSArIChbZW52WyJQWVRIT05QQVRIIl1dIGlmIGVudi5nZXQoIlBZVEhPTlBBVEgiKSBlbHNlIFtdKSkKICAgIHJldHVybiBlbnYKCgpkZWYgcm9vdF9kaXJ0eSgpIC0+IGJvb2w6CiAgICBkID0gc2goWyJnaXQiLCAiZGlmZiIsICJIRUFEIiwgIi0tc3RhdCJdLCBjd2Q9Uk9PVClbMV0uc3RyaXAoKQogICAgdSA9IFt4IGZvciB4IGluIHNoKFsiZ2l0IiwgInN0YXR1cyIsICItLXBvcmNlbGFpbiJdLCBjd2Q9Uk9PVClbMV0uc3BsaXRsaW5lcygpIGlmIHguc3RhcnRzd2l0aCgiPz8iKV0KICAgIHJldHVybiBib29sKGQgb3IgdSkKCgpkZWYgYXBwbHlfdG9fcm9vdChuOiBpbnQpIC0+IHN0cjoKICAgIGRpZmYgPSBzb3VyY2Vfb25seShjYW5kX2RpZmYod3QobikpKQogICAgaWYgbm90IGRpZmYuc3RyaXAoKToKICAgICAgICByZXR1cm4gZiJjYW5kaWRhdGUge259IGhhcyBubyBzb3VyY2UgY2hhbmdlcyIKICAgIHNoKFsiZ2l0IiwgImNoZWNrb3V0IiwgIi0tIiwgIi4iXSwgY3dkPVJPT1QpCiAgICBzaChbImdpdCIsICJjbGVhbiIsICItZmRxIl0sIGN3ZD1ST09UKSAgICMgZXhjbHVkZWQgZGlycyAoLndOLCAuZzRhKSBzdXJ2aXZlOiBubyAteAogICAgcCA9IFBLIC8gZiJjYW5kX3tufS5kaWZmIgogICAgUEsubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKICAgIHAud3JpdGVfdGV4dChkaWZmKQogICAgY29kZSwgb3V0ID0gc2goWyJnaXQiLCAiYXBwbHkiLCAiLS13aGl0ZXNwYWNlPW5vd2FybiIsIHN0cihwKV0sIGN3ZD1ST09UKQogICAgaWYgY29kZSAhPSAwOgogICAgICAgIGNvZGUsIG91dCA9IHNoKFsiZ2l0IiwgImFwcGx5IiwgIi0tM3dheSIsICItLXdoaXRlc3BhY2U9bm93YXJuIiwgc3RyKHApXSwgY3dkPVJPT1QpCiAgICBzdGF0ID0gc2goWyJnaXQiLCAiZGlmZiIsICJIRUFEIiwgIi0tc3RhdCJdLCBjd2Q9Uk9PVClbMV0uc3RyaXAoKS5zcGxpdGxpbmVzKCkKICAgIHJldHVybiAoZiJhcHBsaWVkIGNhbmRpZGF0ZSB7bn0gdG8gbWFpbiB0cmVlOiAiICsgKHN0YXRbLTFdIGlmIHN0YXQgZWxzZSAibm8gZGlmZiIpKSBpZiBjb2RlID09IDAgZWxzZSBcCiAgICAgICAgZiJGQUlMRUQgdG8gYXBwbHkgY2FuZGlkYXRlIHtufToge291dFstNDAwOl19IgoKCmRlZiBjbWRfc2V0dXAoazogaW50KSAtPiBOb25lOgogICAgUEsubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKICAgIGV4Y2wgPSBST09UIC8gIi5naXQiIC8gImluZm8iIC8gImV4Y2x1ZGUiCiAgICBjdXIgPSBleGNsLnJlYWRfdGV4dCgpIGlmIGV4Y2wuZXhpc3RzKCkgZWxzZSAiIgogICAgYWRkID0gW2YiLnd7aX0vIiBmb3IgaSBpbiByYW5nZSgxLCBrICsgMSkgaWYgZiIud3tpfS8iIG5vdCBpbiBjdXJdICsgKFsiLmc0YS8iXSBpZiAiLmc0YS8iIG5vdCBpbiBjdXIgZWxzZSBbXSkKICAgIGlmIGFkZDoKICAgICAgICBleGNsLndyaXRlX3RleHQoY3VyICsgKCIiIGlmIGN1ci5lbmRzd2l0aCgiXG4iKSBvciBub3QgY3VyIGVsc2UgIlxuIikgKyAiXG4iLmpvaW4oYWRkKSArICJcbiIpCiAgICBmb3IgaSBpbiByYW5nZSgxLCBrICsgMSk6CiAgICAgICAgaWYgbm90ICh3dChpKSAvICIuZ2l0IikuZXhpc3RzKCk6CiAgICAgICAgICAgIGNvZGUsIG91dCA9IHNoKFsiZ2l0IiwgIndvcmt0cmVlIiwgImFkZCIsICItLWRldGFjaCIsICItZiIsIHN0cih3dChpKSksICJIRUFEIl0sIGN3ZD1ST09ULCB0aW1lb3V0PTMwMCkKICAgICAgICAgICAgaWYgY29kZSAhPSAwOgogICAgICAgICAgICAgICAgcHJpbnQoZiJ3b3JrdHJlZSAud3tpfSBmYWlsZWQ6IHtvdXRbLTMwMDpdfSIpCiAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgIGlmIChST09UIC8gIi5nNGEiKS5pc19kaXIoKToKICAgICAgICAgICAgc2h1dGlsLmNvcHl0cmVlKFJPT1QgLyAiLmc0YSIsIHd0KGkpIC8gIi5nNGEiLCBkaXJzX2V4aXN0X29rPVRydWUpCiAgICBwcmludChmInJlYWR5OiB7JywgJy5qb2luKGYnLnd7aX0nIGZvciBpLCBfIGluIHdvcmt0cmVlcygpKX0gfCBzaGFyZWQgbm90ZXMgZGlyIC90bXAvcGsiKQoKCmRlZiBjbWRfY2xhaW0objogaW50KSAtPiBOb25lOgogICAgUEsubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKICAgIGlmIG5vdCBzb3VyY2Vfb25seShjYW5kX2RpZmYod3QobikpKS5zdHJpcCgpOgogICAgICAgIHByaW50KGYiY2FuZGlkYXRlIHtufTogbm8gc291cmNlIGNoYW5nZXMgdG8gY2xhaW0iKQogICAgICAgIHJldHVybgogICAgdHJ5OgogICAgICAgIG9zLm1rZGlyKFBLIC8gImNsYWltZWQiKQogICAgZXhjZXB0IEZpbGVFeGlzdHNFcnJvcjoKICAgICAgICB3aG8gPSAoUEsgLyAiY2xhaW1lZF9ieSIpLnJlYWRfdGV4dCgpLnN0cmlwKCkgaWYgKFBLIC8gImNsYWltZWRfYnkiKS5leGlzdHMoKSBlbHNlICI/IgogICAgICAgIHByaW50KGYibWFpbiB0cmVlIGFscmVhZHkgaG9sZHMgY2FuZGlkYXRlIHt3aG99OyB5b3VyIGNhbmRpZGF0ZSBzdGF5cyBpbiAud3tufSBmb3IgdGhlIGxlYWQgdG8gY29tcGFyZSIpCiAgICAgICAgcmV0dXJuCiAgICAoUEsgLyAiY2xhaW1lZF9ieSIpLndyaXRlX3RleHQoc3RyKG4pKQogICAgcHJpbnQoYXBwbHlfdG9fcm9vdChuKSkKCgpkZWYgcnVuX3JlcHJvKHNjcmlwdDogcGF0aGxpYi5QYXRoLCBwYXRoOiBwYXRobGliLlBhdGgpIC0+IGJvb2w6CiAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCBzdHIoc2NyaXB0KV0sIGN3ZD1wYXRoLCBlbnY9ZW52X2ZvcihwYXRoKSwgdGltZW91dD0zMCkKICAgIHJldHVybiBjb2RlID09IDAKCgpkZWYgY21kX2V2YWwoKSAtPiBOb25lOgogICAgY2FuZHMgPSB7fQogICAgZm9yIG4sIHAgaW4gd29ya3RyZWVzKCk6CiAgICAgICAgZCA9IHNvdXJjZV9vbmx5KGNhbmRfZGlmZihwKSkKICAgICAgICBpZiBkLnN0cmlwKCk6CiAgICAgICAgICAgIGNhbmRzW25dID0gZAogICAgaWYgbm90IGNhbmRzOgogICAgICAgIHByaW50KCJubyBjYW5kaWRhdGVzIHdpdGggc291cmNlIGNoYW5nZXM7IGZpeCB0aGUgaXNzdWUgeW91cnNlbGYgaW4gdGhlIG1haW4gdHJlZSIpCiAgICAgICAgcmV0dXJuCiAgICByZXByb3MgPSB7bjogUEsgLyBmInJlcHJvX3tufS5weSIgZm9yIG4gaW4gcmFuZ2UoMSwgMTApIGlmIChQSyAvIGYicmVwcm9fe259LnB5IikuZXhpc3RzKCl9CiAgICB0ZXN0cyA9IHt9CiAgICBmb3IgbiBpbiBjYW5kczoKICAgICAgICBmID0gUEsgLyBmInRlc3RzX3tufS50eHQiCiAgICAgICAgaWYgZi5leGlzdHMoKToKICAgICAgICAgICAgdGVzdHNbbl0gPSBbdCBmb3IgdCBpbiBmLnJlYWRfdGV4dCgpLnNwbGl0KCkgaWYgdC5zdHJpcCgpXVs6M10KICAgIG5vcm0gPSB7bjogcmUuc3ViKHIiXHMrIiwgIiIsICIiLmpvaW4obG4gZm9yIGxuIGluIGQuc3BsaXRsaW5lcygpIGlmIGxuWzoxXSBpbiAiKy0iIGFuZCBsbls6M10gbm90IGluICgiKysrIiwgIi0tLSIpKSkKICAgICAgICAgICAgZm9yIG4sIGQgaW4gY2FuZHMuaXRlbXMoKX0KICAgIHRlc3RfdGFyZ2V0cyA9IHNvcnRlZCh7dCBmb3IgdHMgaW4gdGVzdHMudmFsdWVzKCkgZm9yIHQgaW4gdHN9KQogICAgZ2xvYmFsIFRFU1RfUkVTVUxUUwogICAgVEVTVF9SRVNVTFRTID0ge30KICAgIGlmIHRlc3RfdGFyZ2V0czogICAjIHJ1biBldmVyeSBjYW5kaWRhdGUncyB3b3JrdHJlZSBhZ2FpbnN0IHRoZSB1bmlvbiBvZiBzb2x2ZXItY2hvc2VuIHRlc3RzLCBpbiBwYXJhbGxlbAogICAgICAgIGZyb20gY29uY3VycmVudC5mdXR1cmVzIGltcG9ydCBUaHJlYWRQb29sRXhlY3V0b3IKCiAgICAgICAgZGVmIF90KG4pOgogICAgICAgICAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicHl0ZXN0IiwgKnRlc3RfdGFyZ2V0cywgIi1xIiwgIi14IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiXSwKICAgICAgICAgICAgICAgICAgICAgICAgIGN3ZD13dChuKSwgZW52PWVudl9mb3Iod3QobikpLCB0aW1lb3V0PTkwKQogICAgICAgICAgICByZXR1cm4gbiwgKGNvZGUgPT0gMCBpZiBjb2RlICE9IDEyNCBlbHNlIE5vbmUpCiAgICAgICAgd2l0aCBUaHJlYWRQb29sRXhlY3V0b3IobWF4X3dvcmtlcnM9bGVuKGNhbmRzKSkgYXMgZXg6CiAgICAgICAgICAgIFRFU1RfUkVTVUxUUyA9IGRpY3QoZXgubWFwKF90LCBsaXN0KGNhbmRzKSkpCiAgICByb3dzID0gW10KICAgIGZvciBuLCBkIGluIGNhbmRzLml0ZW1zKCk6CiAgICAgICAgZmlsZXMgPSBzb3J0ZWQoc2V0KHJlLmZpbmRhbGwociJeXCtcK1wrIGIvKFxTKykiLCBkLCByZS5NKSkpCiAgICAgICAgYWRkZWQgPSBzdW0oMSBmb3IgbG4gaW4gZC5zcGxpdGxpbmVzKCkgaWYgbG4uc3RhcnRzd2l0aCgiKyIpIGFuZCBub3QgbG4uc3RhcnRzd2l0aCgiKysrIikpCiAgICAgICAgcmVtb3ZlZCA9IHN1bSgxIGZvciBsbiBpbiBkLnNwbGl0bGluZXMoKSBpZiBsbi5zdGFydHN3aXRoKCItIikgYW5kIG5vdCBsbi5zdGFydHN3aXRoKCItLS0iKSkKICAgICAgICBzeW50YXhfb2sgPSBhbGwoc2goW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicHlfY29tcGlsZSIsIHN0cih3dChuKSAvIGYpXSlbMF0gPT0gMCBmb3IgZiBpbiBmaWxlcyBpZiBmLmVuZHN3aXRoKCIucHkiKQogICAgICAgICAgICAgICAgICAgICAgICBhbmQgKHd0KG4pIC8gZikuZXhpc3RzKCkpCiAgICAgICAgcmVwcm9fcGFzcyA9IHttOiBydW5fcmVwcm8ocywgd3QobikpIGZvciBtLCBzIGluIHJlcHJvcy5pdGVtcygpfQogICAgICAgIHRwYXNzID0gVEVTVF9SRVNVTFRTLmdldChuKQogICAgICAgIGFncmVlID0gc3VtKDEgZm9yIG0gaW4gY2FuZHMgaWYgbSAhPSBuIGFuZCBub3JtW21dID09IG5vcm1bbl0pCiAgICAgICAgc3VtbSA9IChQSyAvIGYic3VtbWFyeV97bn0udHh0IikucmVhZF90ZXh0KCkuc3RyaXAoKVs6MjAwXSBpZiAoUEsgLyBmInN1bW1hcnlfe259LnR4dCIpLmV4aXN0cygpIGVsc2UgIiIKICAgICAgICBzY29yZSA9ICgzICogc3VtKHJlcHJvX3Bhc3MudmFsdWVzKCkpICsgKDQgaWYgdHBhc3MgZWxzZSAwKSArIDIgKiBhZ3JlZSArICgyIGlmIHN5bnRheF9vayBlbHNlIC0xMCkKICAgICAgICAgICAgICAgICAtIDAuMDEgKiAoYWRkZWQgKyByZW1vdmVkKSkKICAgICAgICByb3dzLmFwcGVuZChkaWN0KG49biwgZmlsZXM9ZmlsZXMsIHNpemU9ZiIre2FkZGVkfS8te3JlbW92ZWR9Iiwgc3ludGF4X29rPXN5bnRheF9vaywKICAgICAgICAgICAgICAgICAgICAgICAgIHJlcHJvPXtmInJ7bX0iOiBpbnQodikgZm9yIG0sIHYgaW4gcmVwcm9fcGFzcy5pdGVtcygpfSwgdGVzdHM9dHBhc3MsIGFncmVlPWFncmVlLAogICAgICAgICAgICAgICAgICAgICAgICAgc2NvcmU9cm91bmQoc2NvcmUsIDIpLCBzdW1tYXJ5PXN1bW0pKQogICAgcm93cy5zb3J0KGtleT1sYW1iZGEgcjogLXJbInNjb3JlIl0pCiAgICBjbGFpbWVkID0gKFBLIC8gImNsYWltZWRfYnkiKS5yZWFkX3RleHQoKS5zdHJpcCgpIGlmIChQSyAvICJjbGFpbWVkX2J5IikuZXhpc3RzKCkgZWxzZSAibm9uZSIKICAgIHByaW50KGYibWFpbiB0cmVlIGN1cnJlbnRseSBob2xkcyBjYW5kaWRhdGU6IHtjbGFpbWVkfSB8IHJlcHJvIHNjcmlwdHM6IHtzb3J0ZWQocmVwcm9zKX0gfCAiCiAgICAgICAgICBmInRlc3QgdGFyZ2V0czoge3NvcnRlZCh7dCBmb3IgdHMgaW4gdGVzdHMudmFsdWVzKCkgZm9yIHQgaW4gdHN9KSBvciAnbm9uZSd9IikKICAgIGZvciByIGluIHJvd3M6CiAgICAgICAgcHJpbnQoanNvbi5kdW1wcyhyKSkKICAgIHByaW50KGYiUkVDT01NRU5ERUQ6IGNhbmRpZGF0ZSB7cm93c1swXVsnbiddfSAocnVuOiBweXRob24zIC5nNGEvcGsucHkgYXBwbHkge3Jvd3NbMF1bJ24nXX0iCiAgICAgICAgICBmInsnJyBpZiBzdHIocm93c1swXVsnbiddKSAhPSBjbGFpbWVkIGVsc2UgJzsgYWxyZWFkeSBpbiBtYWluIHRyZWUnfSkiKQogICAgKFBLIC8gInJlY29tbWVuZGVkIikud3JpdGVfdGV4dChzdHIocm93c1swXVsibiJdKSkKCgpkZWYgbWFpbigpIC0+IE5vbmU6CiAgICBpZiBsZW4oc3lzLmFyZ3YpIDwgMjoKICAgICAgICBwcmludChfX2RvY19fKQogICAgICAgIHJldHVybgogICAgYyA9IHN5cy5hcmd2WzFdCiAgICBpZiBjID09ICJzZXR1cCI6CiAgICAgICAgY21kX3NldHVwKGludChzeXMuYXJndlsyXSkgaWYgbGVuKHN5cy5hcmd2KSA+IDIgZWxzZSAzKQogICAgZWxpZiBjID09ICJjbGFpbSI6CiAgICAgICAgY21kX2NsYWltKGludChzeXMuYXJndlsyXSkpCiAgICBlbGlmIGMgPT0gImV2YWwiOgogICAgICAgIGNtZF9ldmFsKCkKICAgIGVsaWYgYyA9PSAiYXBwbHkiOgogICAgICAgIG4gPSBzeXMuYXJndlsyXQogICAgICAgIGlmIG4gPT0gImF1dG8iOgogICAgICAgICAgICBuID0gKFBLIC8gInJlY29tbWVuZGVkIikucmVhZF90ZXh0KCkuc3RyaXAoKSBpZiAoUEsgLyAicmVjb21tZW5kZWQiKS5leGlzdHMoKSBlbHNlICIiCiAgICAgICAgICAgIGlmIG5vdCBuOgogICAgICAgICAgICAgICAgY21kX2V2YWwoKQogICAgICAgICAgICAgICAgbiA9IChQSyAvICJyZWNvbW1lbmRlZCIpLnJlYWRfdGV4dCgpLnN0cmlwKCkgaWYgKFBLIC8gInJlY29tbWVuZGVkIikuZXhpc3RzKCkgZWxzZSAiIgogICAgICAgIHByaW50KGFwcGx5X3RvX3Jvb3QoaW50KG4pKSBpZiBuIGVsc2UgIm5vdGhpbmcgdG8gYXBwbHkiKQogICAgZWxpZiBjID09ICJzaG93IjoKICAgICAgICBkID0gc291cmNlX29ubHkoY2FuZF9kaWZmKHd0KGludChzeXMuYXJndlsyXSkpKSkKICAgICAgICBsaW5lcyA9IGQuc3BsaXRsaW5lcygpCiAgICAgICAgcHJpbnQoIlxuIi5qb2luKGxpbmVzWzoxNTBdKSArIChmIlxuLi4uIHtsZW4obGluZXMpIC0gMTUwfSBtb3JlIGxpbmVzIiBpZiBsZW4obGluZXMpID4gMTUwIGVsc2UgIiIpKQogICAgZWxzZToKICAgICAgICBwcmludChfX2RvY19fKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBtYWluKCkK", "skills/toolkit/scripts/rt.py": "IiIiRmluZCB0ZXN0IGZpbGVzIG1vc3QgbGlrZWx5IHRvIGV4ZXJjaXNlIGEgc291cmNlIGZpbGUgb3IgbW9kdWxlLgoKcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFX09SX0RPVFRFRF9NT0RVTEUgWy4uLl0KIiIiCmltcG9ydCBwYXRobGliCmltcG9ydCByZQppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyLCBpc190ZXN0X3BhdGgsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCnJvb3QgPSByZXBvX3Jvb3QoKQp0ZXN0cyA9IFtmcCBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPVRydWUsIGluY2x1ZGVfZG9jcz1GYWxzZSkKICAgICAgICAgaWYgaXNfdGVzdF9wYXRoKHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKSkgYW5kIGZwLm5hbWUgIT0gImNvbmZ0ZXN0LnB5Il0KZm9yIHRhcmdldCBpbiBzeXMuYXJndlsxOl06CiAgICBwID0gcGF0aGxpYi5QYXRoKHRhcmdldCkKICAgIGlmIHAuc3VmZml4ID09ICIucHkiOgogICAgICAgIHBhcnRzID0gbGlzdChwLndpdGhfc3VmZml4KCIiKS5wYXJ0cykKICAgICAgICBpZiBwYXJ0cyBhbmQgcGFydHNbMF0gPT0gInNyYyI6CiAgICAgICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICAgICAgaWYgcGFydHMgYW5kIHBhcnRzWy0xXSA9PSAiX19pbml0X18iOgogICAgICAgICAgICBwYXJ0cyA9IHBhcnRzWzotMV0KICAgICAgICBtb2QgPSAiLiIuam9pbihwYXJ0cykKICAgIGVsc2U6CiAgICAgICAgbW9kID0gdGFyZ2V0CiAgICBzdGVtID0gbW9kLnNwbGl0KCIuIilbLTFdIGlmIG1vZCBlbHNlIHAuc3RlbQogICAgcGtnID0gbW9kLnJzcGxpdCgiLiIsIDEpWzBdIGlmICIuIiBpbiBtb2QgZWxzZSAiIgogICAgcGF0cyA9IFtyZS5jb21waWxlKHJmIl5ccyooZnJvbVxzK3tyZS5lc2NhcGUobW9kKX1ccytpbXBvcnR8aW1wb3J0XHMre3JlLmVzY2FwZShtb2QpfVxiKSIsIHJlLk0pXQogICAgaWYgcGtnOgogICAgICAgIHBhdHMuYXBwZW5kKHJlLmNvbXBpbGUocmYiXlxzKmZyb21ccyt7cmUuZXNjYXBlKHBrZyl9XHMraW1wb3J0XHMrW15cbl0qXGJ7cmUuZXNjYXBlKHN0ZW0pfVxiIiwgcmUuTSkpCiAgICBzY29yZWQgPSBbXQogICAgZm9yIGZwIGluIHRlc3RzOgogICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgcywgd2h5ID0gMCwgW10KICAgICAgICBuYW1lID0gZnAuc3RlbS5sb3dlcigpCiAgICAgICAgaWYgc3RlbSBhbmQgc3RlbS5sb3dlcigpIGluIG5hbWU6CiAgICAgICAgICAgIHMgKz0gMwogICAgICAgICAgICB3aHkuYXBwZW5kKCJuYW1lIikKICAgICAgICBzcmMgPSByZWFkKGZwKQogICAgICAgIGlmIGFueShweC5zZWFyY2goc3JjKSBmb3IgcHggaW4gcGF0cyk6CiAgICAgICAgICAgIHMgKz0gNAogICAgICAgICAgICB3aHkuYXBwZW5kKCJpbXBvcnRzIikKICAgICAgICBlbGlmIHN0ZW0gYW5kIGxlbihzdGVtKSA+IDMgYW5kIHJlLnNlYXJjaChyZiJcYntyZS5lc2NhcGUoc3RlbSl9XGIiLCBzcmMpOgogICAgICAgICAgICBzICs9IDEKICAgICAgICAgICAgd2h5LmFwcGVuZCgibWVudGlvbnMiKQogICAgICAgIGlmIHM6CiAgICAgICAgICAgIHNjb3JlZC5hcHBlbmQoKHMsIHIsICIsIi5qb2luKHdoeSkpKQogICAgc2NvcmVkLnNvcnQoa2V5PWxhbWJkYSB4OiAoLXhbMF0sIHhbMV0pKQogICAgcHJpbnQoZiI9PSB0ZXN0cyBmb3Ige3RhcmdldH0gKG1vZHVsZSB7bW9kIG9yICc/J30pOiIpCiAgICBmb3Igcywgciwgd2h5IGluIHNjb3JlZFs6OF06CiAgICAgICAgcHJpbnQoZiIgIHtyfSAgW3t3aHl9XSIpCiAgICBpZiBub3Qgc2NvcmVkOgogICAgICAgIHByaW50KCIgIG5vbmUgZm91bmQ7IHRyeTogcHl0aG9uMyAuZzRhL3MucHkgU1RFTSAtLXRlc3RzIikKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/s.py": "IiIiU2VhcmNoIGNvZGUgd2l0aCBhIFB5dGhvbiByZWdleC4gRGVmYXVsdDogc291cmNlIC5weSBmaWxlcywgc2tpcHBpbmcgdGVzdHMvZG9jcy4KCnB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF0gWy1pXSBbLW4gTUFYXSBbLUMgQ09OVEVYVF0KIiIiCmltcG9ydCBhcmdwYXJzZQppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciwgVEVYVF9FWFQsIENPREVfRVhULCBjbGlwLCBpdGVyX2ZpbGVzLCByZWFkLCByZWwsIHJlcG9fcm9vdCAgIyBub3FhOiBFNDAyCgphcCA9IGFyZ3BhcnNlLkFyZ3VtZW50UGFyc2VyKCkKYXAuYWRkX2FyZ3VtZW50KCJwYXR0ZXJuIikKYXAuYWRkX2FyZ3VtZW50KCJwYXRocyIsIG5hcmdzPSIqIikKYXAuYWRkX2FyZ3VtZW50KCItLXRlc3RzIiwgYWN0aW9uPSJzdG9yZV90cnVlIiwgaGVscD0iaW5jbHVkZSB0ZXN0IGZpbGVzIikKYXAuYWRkX2FyZ3VtZW50KCItLWFsbCIsIGFjdGlvbj0ic3RvcmVfdHJ1ZSIsIGhlbHA9ImluY2x1ZGUgdGVzdHMsIGRvY3MgYW5kIG5vbi1QeXRob24gdGV4dCBmaWxlcyIpCmFwLmFkZF9hcmd1bWVudCgiLWkiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi1uIiwgdHlwZT1pbnQsIGRlZmF1bHQ9NDApCmFwLmFkZF9hcmd1bWVudCgiLUMiLCB0eXBlPWludCwgZGVmYXVsdD0wKQphID0gYXAucGFyc2VfYXJncygpCnRyeToKICAgIHJ4ID0gcmUuY29tcGlsZShhLnBhdHRlcm4sIHJlLkkgaWYgYS5pIGVsc2UgMCkKZXhjZXB0IHJlLmVycm9yOgogICAgcnggPSByZS5jb21waWxlKHJlLmVzY2FwZShhLnBhdHRlcm4pLCByZS5JIGlmIGEuaSBlbHNlIDApCnJvb3QgPSByZXBvX3Jvb3QoKQpoaXRzLCBmaWxlc19oaXQsIHNob3duID0gMCwge30sIDAKb3V0ID0gW10KZm9yIGZwIGluIGl0ZXJfZmlsZXMocm9vdCwgYS5wYXRocyBvciBOb25lLCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMgb3IgYS5hbGwsIGluY2x1ZGVfZG9jcz1hLmFsbCwKICAgICAgICAgICAgICAgICAgICAgZXh0cz1URVhUX0VYVCBpZiBhLmFsbCBlbHNlIENPREVfRVhUKToKICAgIGxpbmVzID0gcmVhZChmcCkuc3BsaXRsaW5lcygpCiAgICBmb3IgaSwgbGluZSBpbiBlbnVtZXJhdGUobGluZXMpOgogICAgICAgIGlmIHJ4LnNlYXJjaChsaW5lKToKICAgICAgICAgICAgaGl0cyArPSAxCiAgICAgICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgICAgIGZpbGVzX2hpdFtyXSA9IGZpbGVzX2hpdC5nZXQociwgMCkgKyAxCiAgICAgICAgICAgIGlmIHNob3duIDwgYS5uOgogICAgICAgICAgICAgICAgc2hvd24gKz0gMQogICAgICAgICAgICAgICAgaWYgYS5DOgogICAgICAgICAgICAgICAgICAgIGxvLCBoaSA9IG1heCgwLCBpIC0gYS5DKSwgbWluKGxlbihsaW5lcyksIGkgKyBhLkMgKyAxKQogICAgICAgICAgICAgICAgICAgIG91dC5hcHBlbmQoZiJ7cn06e2kgKyAxfToiKQogICAgICAgICAgICAgICAgICAgIG91dCArPSBbZiIgIHtqICsgMTo+NX17Jz4nIGlmIGogPT0gaSBlbHNlICcgJ30ge2NsaXAobGluZXNbal0sIDE2MCl9IiBmb3IgaiBpbiByYW5nZShsbywgaGkpXQogICAgICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYie3J9OntpICsgMX06IHtjbGlwKGxpbmUuc3RyaXAoKSwgMTgwKX0iKQpwcmludCgiXG4iLmpvaW4ob3V0KSBpZiBvdXQgZWxzZSBmIm5vIG1hdGNoZXMgZm9yIHthLnBhdHRlcm4hcn0iICsgKCIiIGlmIChhLnRlc3RzIG9yIGEuYWxsKSBlbHNlICIgKHRlc3RzL2RvY3Mgc2tpcHBlZDsgdHJ5IC0tYWxsKSIpKQppZiBoaXRzID4gc2hvd246CiAgICB0b3AgPSBzb3J0ZWQoZmlsZXNfaGl0Lml0ZW1zKCksIGtleT1sYW1iZGEga3Y6IC1rdlsxXSlbOjEwXQogICAgcHJpbnQoZiIuLi4ge2hpdHMgLSBzaG93bn0gbW9yZSBoaXRzICh7aGl0c30gdG90YWwgaW4ge2xlbihmaWxlc19oaXQpfSBmaWxlcykuIFRvcCBmaWxlczogIiArCiAgICAgICAgICAiLCAiLmpvaW4oZiJ7Zn0oe2N9KSIgZm9yIGYsIGMgaW4gdG9wKSkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/t.py": "IiIiUnVuIHB5dGVzdCBvbiBhIHRhcmdldCBhbmQgcHJpbnQgYSBjb21wYWN0IHN1bW1hcnkgKGZhaWx1cmVzIHdpdGggc2hvcnQgdHJhY2ViYWNrcykuCgpweXRob24zIC5nNGEvdC5weSBUQVJHRVQgW1RBUkdFVCAuLi5dIFstayBFWFBSXSBbLS10aW1lb3V0IFNFQ10gWy0tYWxsLWZhaWx1cmVzXQpOZXZlciBydW4gdGhlIHdob2xlIHN1aXRlOiBhbHdheXMgcGFzcyBhIHRlc3QgZmlsZSwgZGlyZWN0b3J5LCBvciBub2RlIGlkLgoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhdGV4aXQKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IG9zCmltcG9ydCByZQppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyICAjIG5vcWE6IEU0MDIKYXRleGl0LnJlZ2lzdGVyKGNsYWltX2Jhbm5lcikKYXAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcigpCmFwLmFkZF9hcmd1bWVudCgidGFyZ2V0cyIsIG5hcmdzPSIrIikKYXAuYWRkX2FyZ3VtZW50KCItayIsIGRlZmF1bHQ9Tm9uZSkKYXAuYWRkX2FyZ3VtZW50KCItLXRpbWVvdXQiLCB0eXBlPWludCwgZGVmYXVsdD0xNTApCmFwLmFkZF9hcmd1bWVudCgiLS1hbGwtZmFpbHVyZXMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphID0gYXAucGFyc2VfYXJncygpCmNtZCA9IFtzeXMuZXhlY3V0YWJsZSwgIi1tIiwgInB5dGVzdCIsICphLnRhcmdldHMsICItcSIsICItLXRiPXNob3J0IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiLCAiLS1tYXhmYWlsPTEwIiwKICAgICAgICItcmZFIiwgIi0tY29sb3I9bm8iXQppZiBhLms6CiAgICBjbWQgKz0gWyItayIsIGEua10KZW52ID0gZGljdChvcy5lbnZpcm9uLCBQWVRIT05ET05UV1JJVEVCWVRFQ09ERT0iMSIpCiMgSW5zaWRlIGEgc29sdmVyIHdvcmt0cmVlICgvd29ya3NwYWNlLy53TikgbWFrZSB0aGF0IGNvcHkgb2YgdGhlIHBhY2thZ2Ugd2luIG92ZXIgdGhlIGVkaXRhYmxlIGluc3RhbGwgb2YgdGhlIHJvb3QuCmN3ZCA9IG9zLnBhdGgucmVhbHBhdGgob3MuZ2V0Y3dkKCkpCnJvb3QgPSBjd2QKd2hpbGUgcm9vdCAhPSAiLyIgYW5kIG5vdCBvcy5wYXRoLmV4aXN0cyhvcy5wYXRoLmpvaW4ocm9vdCwgIi5naXQiKSk6CiAgICByb290ID0gb3MucGF0aC5kaXJuYW1lKHJvb3QpCmlmIG9zLnBhdGguaXNmaWxlKG9zLnBhdGguam9pbihyb290LCAiLmdpdCIpKTogICAjIGEgZ2l0IHdvcmt0cmVlIGhhcyBhIC5naXQgKmZpbGUqCiAgICBleHRyYSA9IFtwIGZvciBwIGluIChvcy5wYXRoLmpvaW4ocm9vdCwgInNyYyIpLCByb290KSBpZiBvcy5wYXRoLmlzZGlyKHApXQogICAgZW52WyJQWVRIT05QQVRIIl0gPSBvcy5wYXRoc2VwLmpvaW4oZXh0cmEgKyAoW2VudlsiUFlUSE9OUEFUSCJdXSBpZiBlbnYuZ2V0KCJQWVRIT05QQVRIIikgZWxzZSBbXSkpCnRyeToKICAgIHAgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD1hLnRpbWVvdXQsIGVudj1lbnYpCiAgICBvdXQsIGNvZGUgPSBwLnN0ZG91dCArICgiXG4iICsgcC5zdGRlcnIgaWYgcC5zdGRlcnIuc3RyaXAoKSBlbHNlICIiKSwgcC5yZXR1cm5jb2RlCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkIGFzIGU6CiAgICBvdXQgPSAoZS5zdGRvdXQgb3IgYiIiKS5kZWNvZGUoZXJyb3JzPSJyZXBsYWNlIikgaWYgaXNpbnN0YW5jZShlLnN0ZG91dCwgYnl0ZXMpIGVsc2UgKGUuc3Rkb3V0IG9yICIiKQogICAgcHJpbnQoZiJUSU1FT1VUIGFmdGVyIHthLnRpbWVvdXR9cyAobmFycm93IHRoZSB0YXJnZXQgd2l0aCAtayBvciBhIG5vZGUgaWQpLiBQYXJ0aWFsIG91dHB1dCB0YWlsOiIpCiAgICBwcmludCgiXG4iLmpvaW4ob3V0LnNwbGl0bGluZXMoKVstMjU6XSkpCiAgICBzeXMuZXhpdCgxMjQpCmxpbmVzID0gb3V0LnNwbGl0bGluZXMoKQpzdW1tYXJ5ID0gW2xuIGZvciBsbiBpbiBsaW5lcyBpZiByZS5zZWFyY2gociJcYihwYXNzZWR8ZmFpbGVkfGVycm9yfGVycm9yc3xubyB0ZXN0cyByYW58c2tpcHBlZClcYiIsIGxuKQogICAgICAgICAgIGFuZCBsbi5zdHJpcCgpLnN0YXJ0c3dpdGgoKCI9IiwgIkZBSUxFRCIsICJFUlJPUiIpKSBpcyBGYWxzZV0KdGFpbCA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgcmUubWF0Y2gociJePSsgLioocGFzc2VkfGZhaWxlZHxlcnJvcnxubyB0ZXN0cyByYW4pLiogPSskIiwgbG4pXQpmYWlscyA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgbG4uc3RhcnRzd2l0aCgoIkZBSUxFRCAiLCAiRVJST1IgIikpXQpwcmludChmImV4aXQ9e2NvZGV9IHwgIiArICh0YWlsWy0xXS5zdHJpcCgiPSAiKSBpZiB0YWlsIGVsc2UgKHN1bW1hcnlbLTFdIGlmIHN1bW1hcnkgZWxzZSAibm8gc3VtbWFyeSBsaW5lIikpKQppZiBjb2RlIGluICgwLCA1KToKICAgIGlmIGNvZGUgPT0gNToKICAgICAgICBwcmludCgibm8gdGVzdHMgY29sbGVjdGVkOiBjaGVjayB0aGUgdGFyZ2V0IHBhdGggLyAtayBleHByZXNzaW9uIikKICAgIHN5cy5leGl0KGNvZGUpCmZvciBmIGluIGZhaWxzWzoxNV06CiAgICBwcmludChmWzoyMjBdKQojIHNob3J0IHRyYWNlYmFja3M6IHRoZSAnX19fIHRlc3RfbmFtZSBfX18nIHNlY3Rpb25zLCBjYXBwZWQKYmxvY2tzLCBjdXIgPSBbXSwgW10KZm9yIGxuIGluIGxpbmVzOgogICAgaWYgcmUubWF0Y2gociJeX3szLH0gLisgX3szLH0kIiwgbG4pOgogICAgICAgIGlmIGN1cjoKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgY3VyID0gW2xuXQogICAgZWxpZiBjdXI6CiAgICAgICAgaWYgcmUubWF0Y2gociJeKD0rIHNob3J0IHRlc3Qgc3VtbWFyeXw9KyB3YXJuaW5ncyBzdW1tYXJ5KSIsIGxuKToKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgICAgIGN1ciA9IFtdCiAgICAgICAgZWxzZToKICAgICAgICAgICAgY3VyLmFwcGVuZChsbikKaWYgY3VyOgogICAgYmxvY2tzLmFwcGVuZChjdXIpCmxpbWl0ID0gNiBpZiBhLmFsbF9mYWlsdXJlcyBlbHNlIDIKZm9yIGIgaW4gYmxvY2tzWzpsaW1pdF06CiAgICBib2R5ID0gW3ggZm9yIHggaW4gYiBpZiB4LnN0cmlwKCldCiAgICBpZiBsZW4oYm9keSkgPiAyODoKICAgICAgICBib2R5ID0gYm9keVs6Nl0gKyBbIiAgICAuLi4iXSArIGJvZHlbLTIxOl0KICAgIHByaW50KCJcbiIuam9pbih4WzoyMDBdIGZvciB4IGluIGJvZHkpKQppZiBsZW4oYmxvY2tzKSA+IGxpbWl0OgogICAgcHJpbnQoZiIuLi4ge2xlbihibG9ja3MpIC0gbGltaXR9IG1vcmUgZmFpbHVyZSBibG9ja3MgKHVzZSAtLWFsbC1mYWlsdXJlcyBvciAtaykiKQppZiBub3QgYmxvY2tzIGFuZCBjb2RlIG5vdCBpbiAoMCwgNSk6CiAgICBwcmludCgiXG4iLmpvaW4obGluZXNbLTMwOl0pKQpzeXMuZXhpdChjb2RlKQo="}}')

if __name__ == '__main__':
    main(RUN_CONFIG, BUNDLES)
