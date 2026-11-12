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
    (OUT / "vllm_logs").mkdir(exist_ok=True)
    server.log_path = str(OUT / "vllm_logs" / "vllm_0.log")   # keep the server log (stop() unlinks log_path)
    t = time.time()
    server.start()
    log(f"vLLM up in {time.time() - t:.0f}s")
    log_kv_capacity(server.log_path)
    registry = server.create_model_registry(aliases=[model_name], model_prefix="openai/", api_key="EMPTY")
    return server, registry, manifest


# ------------------------------------------------------------------ vLLM freeze watchdog
# vLLM 0.19.1 + Gemma 4 31B can wedge (scheduler stops admitting requests; vllm#39914, fixed upstream by #40946 in
# 0.22.x): every request then hangs until the agent's session timeout. The watchdog probes the server, records the
# freeze window, restarts the server, and the runner re-runs the tasks that overlapped a freeze.
HANGS: list = []          # [{"start": s, "detected": s, "restarted": s}] seconds since T0
_STATS_RE = re.compile(r"Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")


def log_kv_capacity(path: str) -> None:
    try:
        txt = pathlib.Path(path).read_text(errors="replace")
        for pat in (r"GPU KV cache size: [\d,]+ tokens", r"Maximum concurrency for [\d,]+ tokens per request: [\d.]+x",
                    r"Available KV cache memory: [\d.]+ GiB"):
            for m in re.findall(pat, txt)[:2]:
                log("KV:", m)
    except Exception as e:  # noqa: BLE001
        log("kv capacity unreadable:", e)


def _last_stats(path: str) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 200_000))
            tail = f.read().decode(errors="replace")
        m = _STATS_RE.findall(tail)
        return "running=%s waiting=%s kv=%s%%" % m[-1] if m else "no-stats"
    except Exception:  # noqa: BLE001
        return "no-log"


def _sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"({e})"


class Watchdog(threading.Thread):
    def __init__(self, server, interval: float = 30.0, timeout: float = 150.0, fails: int = 2):
        super().__init__(daemon=True)
        self.server, self.interval, self.timeout, self.fails = server, interval, timeout, fails
        self.stop_evt = threading.Event()
        self.restarts = 0
        self.model_id = None

    def probe(self) -> bool:
        import requests
        base = f"http://{self.server.config.host}:{self.server.config.port}"
        try:
            if self.model_id is None:
                self.model_id = requests.get(base + "/v1/models", timeout=20).json()["data"][0]["id"]
            r = requests.post(base + "/v1/chat/completions", timeout=self.timeout, json={
                "model": self.model_id, "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 1,
                "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}})
            return r.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def restart(self) -> None:
        log("WATCHDOG: restarting vLLM;", _last_stats(self.server.log_path))
        log("WATCHDOG gpu:", _sh("nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader")
            .replace("\n", " | "))
        log("WATCHDOG mem:", _sh("free -m | sed -n 2p"))
        self.server.log_path = ""   # keep the wedged server's log file
        try:
            self.server.stop(timeout=20)
        except Exception as e:  # noqa: BLE001
            log("WATCHDOG stop error", e)
        me = os.getpid()
        for pid in _sh("nvidia-smi --query-compute-apps=pid --format=csv,noheader").split():
            if pid.isdigit() and int(pid) != me:
                _sh(f"kill -9 {pid}")
        time.sleep(15)
        self.restarts += 1
        self.server.log_path = str(OUT / "vllm_logs" / f"vllm_{self.restarts}.log")
        self.model_id = None
        for attempt in range(3):
            try:
                t = time.time()
                self.server.start()
                log(f"WATCHDOG: vLLM back up in {time.time() - t:.0f}s (restart {self.restarts})")
                return
            except Exception as e:  # noqa: BLE001
                log(f"WATCHDOG: restart attempt {attempt} failed: {str(e)[:300]}")
                time.sleep(30)

    def run(self) -> None:
        bad, last_ok, last_report = 0, time.time() - T0, 0.0
        while not self.stop_evt.wait(self.interval):
            now = time.time() - T0
            if now - last_report >= 300:
                last_report = now
                log("MON", _last_stats(self.server.log_path), "| mem", _sh("free -m | sed -n 2p"),
                    "| gpu", _sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").replace("\n", ","))
            if self.probe():
                bad, last_ok = 0, time.time() - T0
                continue
            bad += 1
            log(f"WATCHDOG: probe failed ({bad}/{self.fails});", _last_stats(self.server.log_path))
            if bad >= self.fails and not self.stop_evt.is_set():
                h = {"start": round(last_ok, 1), "detected": round(time.time() - T0, 1)}
                self.restart()
                h["restarted"] = round(time.time() - T0, 1)
                HANGS.append(h)
                (OUT / "hangs.json").write_text(json.dumps(HANGS, indent=1))
                bad, last_ok = 0, time.time() - T0


def hang_overlap(start_s: float, end_s: float) -> bool:
    return any(start_s < h["restarted"] and end_s > h["start"] for h in HANGS)


def load_task_set(spec: dict) -> list:
    from swegemma.models import load_tasks
    tasks = {t.instance_id: t for t in load_tasks(COMP / "tasks.jsonl")}
    if spec.get("ids"):
        return [tasks[i] for i in spec["ids"] if i in tasks]
    import csv
    gold = list(csv.DictReader(open(EXTRA / "gold_patch_check.csv")))
    gradable = sorted(r["instance_id"] for r in gold if r.get("gold_passes_scorer_like", "").lower() == "true")
    rng = random.Random(spec.get("seed", 0))
    ids = gradable[:]
    rng.shuffle(ids)
    n = spec.get("n", len(ids))
    return [tasks[i] for i in ids[:n] if i in tasks]


def make_evaluator(name: str, folder: pathlib.Path, registry, manifest, cfg: dict):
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
    config = EvalConfig(
        tasks_path=COMP / "tasks.jsonl", snapshots_dir=COMP / "snapshots", results_dir=OUT / "eval" / name,
        submission_dir=folder, models=registry, sandbox="subprocess",
        timeout_seconds=int(ev.get("timeout_seconds", 300)), verification_timeout_seconds=300,
        max_time_minutes=minutes * scale, max_tool_calls=int(ev.get("max_tool_calls", 100)),
        max_turns=int(turns) if turns is not None else None, limits=limits, generation_constraints=gen,
        adapter_manifest=manifest,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336,
                                                        event_retention_size=5),
        graph_dir=str(COMP / "graphs"), embeddings_dir=str(COMP / "embeddings"), wheels_dir=COMP / "wheels",
        display_mode="quiet")
    evaluator = Evaluator(config)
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
    server, registry, manifest = start_server(cfg["model"], list(bundles.values()))
    tasks = load_task_set(cfg.get("tasks", {}))
    log(f"{len(tasks)} tasks:", [t.instance_id for t in tasks])
    evaluators = {}
    minutes_map = {}
    for name, folder in bundles.items():
        evaluators[name], true_min = make_evaluator(name, folder, registry, manifest, cfg)
        minutes_map[evaluators[name].config.budget.time_minutes] = true_min
    patch_prompt_minutes(minutes_map)
    sem = asyncio.Semaphore(int(cfg.get("concurrency", 1)))
    res_path = OUT / "results.jsonl"
    order = [(b, t) for t in tasks for b in bundles] if cfg.get("interleave", True) else \
        [(b, t) for b in bundles for t in tasks]
    deadline = T0 + float(cfg.get("max_hours", 11.0)) * 3600

    async def one(bname: str, task) -> None:
        async with sem:
            if time.time() > deadline:
                return
            CURRENT_TASK.set(task.instance_id)
            t = time.time()
            try:
                r = await evaluators[bname].evaluate_task(task=task)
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
            row.update(bundle=bname, wall_s=round(time.time() - t, 1), finished_at_s=round(time.time() - T0, 1))
            with _LOCK:
                with open(res_path, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
            log(f"{bname:22s} {task.instance_id:18s} resolved={row.get('resolved')} wall={row['wall_s']}s "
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
        log("done")
