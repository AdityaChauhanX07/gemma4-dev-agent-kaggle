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
    gpu_only = re.compile(r"^(torch|torchvision|torchaudio|vllm|nvidia|triton|xformers|flashinfer|cupy|cuda|bitsandbytes|"
                          r"xgrammar|llguidance|compressed_tensors|outlines|lm_format_enforcer|mistral_common|ray|"
                          r"opencv|cutlass|deep_gemm|flash_attn)", re.I)
    harness_only = os.environ.get("G4A_HARNESS_ONLY") == "1"
    for w in wheelhouse.glob("*.whl"):
        if "cutlass" in w.name.lower():
            continue
        if harness_only and gpu_only.match(w.name):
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
    COMP = pathlib.Path(glob.glob("/kaggle/input/**/HARNESS_README.md", recursive=True)[0]).parent   # competition data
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
    if CURRENT_SOURCE.get() == "fresh":
        return setup_fresh(docker, sandbox_id, repo)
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
def materialize_bundles(bundles: dict, adapter_inputs: list | None = None) -> dict:
    out = {}
    for name, files in bundles.items():
        folder = OUT / "bundles" / name
        shutil.rmtree(folder, ignore_errors=True)
        for rel, b64 in files.items():
            p = folder / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(base64.b64decode(b64))
        out[name] = folder
    for ai in adapter_inputs or []:   # adapters produced by a training kernel attached as kernel_sources
        hits = [pathlib.Path(h).parent for h in glob.glob(f"/kaggle/input/**/adapters/{ai['src']}/adapter_model.safetensors",
                                                         recursive=True)]
        assert hits, f"adapter {ai['src']} not found in attached inputs"
        dst = out[ai["bundle"]] / "adapters" / ai["name"]
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(hits[0] / f, dst / f)
        log(f"adapter {ai['src']} -> {ai['bundle']}/adapters/{ai['name']}")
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


MOCK_SOURCE = ""   # filled by the kernel generator in mock mode (tools/mock_llm.py)


def start_mock(model_name: str, policy: str, script=None):
    """CPU-only validation: an embedded scripted OpenAI-compatible model instead of vLLM (e.g. policy 'gold').
    Restored from the g4a-goldcheck-fresh kernel (it had been dropped from the runner while run_all still calls it)."""
    from adk_submission import ModelRegistry
    from google.adk.models.lite_llm import LiteLlm
    mod_path = OUT / "mock_llm.py"
    mod_path.write_text(MOCK_SOURCE)
    sys.path.insert(0, str(OUT))
    import mock_llm
    tasks_files = [str(COMP / "tasks.jsonl")] + ([str(OOD["run"].ood_dir / "tasks.jsonl")] if "run" in OOD else []) + \
        ([str(FRESH["tasks"])] if FRESH else [])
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
    script_path = None
    if script is not None:   # role scripts (policy 'roles') for multi-agent bundles, e.g. P-K lead/solvers
        script_path = OUT / "mock_script.json"
        script_path.write_text(json.dumps(script))
    mock_llm.serve(8011, policy=policy, tasks=str(merged), script=str(script_path) if script_path else None)
    reg = ModelRegistry()
    reg.register(model_name, LiteLlm(model="openai/mock", api_base="http://127.0.0.1:8011/v1", api_key="EMPTY"))

    class _Stub:
        def stop(self):
            pass
    log(f"mock model ({policy}) serving")
    return _Stub(), reg, None


def start_external(model_name: str, url: str, served: str):
    """Use an already running OpenAI-compatible server (e.g. vLLM on TPU): registry only, no watchdog."""
    from adk_submission import ModelRegistry
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch
    from google.adk.models.lite_llm import LiteLlm
    install_litellm_reasoning_patch()
    reg = ModelRegistry()
    reg.register(model_name, LiteLlm(model=f"openai/{served}", api_base=url, api_key="EMPTY"))
    log(f"external server {url} serving {served} as {model_name}")

    class _External:
        def stop(self) -> None:
            pass
    return _External(), reg, None


# ------------------------------------------------------------------ vLLM freeze watchdog
# vLLM 0.19.1 + Gemma 4 31B can wedge (scheduler stops admitting requests; vllm#39914, fixed upstream by #40946 in
# 0.22.x): every request then hangs until the agent's session timeout. The watchdog probes the server, records the
# freeze window, restarts the server, and the runner re-runs the tasks that overlapped a freeze.
HANGS: list = []          # [{"start": s, "detected": s, "restarted": s}] seconds since T0
SERVER_READY = threading.Event()
SERVER_READY.set()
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
                SERVER_READY.clear()
                self.restart()
                SERVER_READY.set()
                h["restarted"] = round(time.time() - T0, 1)
                HANGS.append(h)
                (OUT / "hangs.json").write_text(json.dumps(HANGS, indent=1))
                bad, last_ok = 0, time.time() - T0


def hang_overlap(start_s: float, end_s: float) -> bool:
    return any(start_s < h["restarted"] and end_s > h["start"] for h in HANGS)


FRESH: dict = {}


def init_fresh() -> None:
    hits = glob.glob("/kaggle/input/**/locks", recursive=True)
    root = next((pathlib.Path(h).parent for h in hits if (pathlib.Path(h).parent / "splits.json").exists()), None)
    assert root is not None, "FreshSWE dataset not attached"
    FRESH.update(root=root, wheelhouse=root / "wheelhouse", locks=root / "locks", snapshots=root / "snapshots",
                 tasks=root / "tasks.jsonl", splits=json.loads((root / "splits.json").read_text()))
    log(f"FreshSWE ready at {root}")


def setup_fresh(docker, sandbox_id, repo="") -> None:
    """FreshSWE environment in the subprocess sandbox: clean CPython 3.13 venv (with pip), the task's pinned lock
    installed offline from the FreshSWE wheelhouse, editable install, competition shims. Mirrors FreshSWE setup.py."""
    site = pathlib.Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
    venv = site.parents[2]
    marker = venv / ".g4a_fresh_ready"
    if marker.exists():
        return
    py = python_exe("cp313")
    subprocess.run([str(py), "-m", "venv", "--clear", str(venv)], check=True)
    vpy = venv / "bin" / "python3"
    site = next(venv.glob("lib/python3*/site-packages"))
    workspace = docker.exec(sandbox_id, "pwd").stdout.strip()
    sha = None
    out = subprocess.run(["git", "-C", workspace, "log", "--format=%s"], capture_output=True, text=True).stdout
    for line in out.splitlines()[::-1]:
        if line.startswith("base ") and len(line.split()[1]) == 40:
            sha = line.split()[1]
    pipx = [str(vpy), "-m", "pip", "install", "-q", "--no-index", f"--find-links={FRESH['wheelhouse']}"]
    env = dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION="99.0.0", PIP_NO_INDEX="1",
               PIP_FIND_LINKS=str(FRESH["wheelhouse"]))
    lock = FRESH["locks"] / f"{sha}.txt" if sha else None
    if lock and lock.exists():
        r = subprocess.run(pipx + ["--no-build-isolation", "-r", str(lock)], capture_output=True, text=True, env=env)
        if r.returncode != 0:
            for req in lock.read_text().splitlines():
                if req.strip():
                    subprocess.run(pipx + ["--no-deps", req], capture_output=True, env=env)
    base_tools = ["pytest", "pytest-timeout==2.1.0", "setuptools", "wheel", "hatchling", "flit-core", "poetry-core",
                  "pdm-backend", "editables", "hatch-vcs", "setuptools-scm"]
    subprocess.run(pipx + base_tools, capture_output=True, env=env)
    ok = False
    for extra in ([], ["--no-build-isolation"]):
        r = subprocess.run(pipx + ["--no-deps"] + extra + ["-e", workspace], capture_output=True, text=True, env=env)
        if r.returncode == 0:
            ok = True
            break
    for shim in ("imp.py", "telnetlib.py"):
        if (COMP / "docker" / shim).exists():
            shutil.copy(COMP / "docker" / shim, site / shim)
    (site / "zz_workspace_paths.pth").write_text("\n".join([workspace] + [str(p) for p in sorted(pathlib.Path(workspace).iterdir())
                                                                        if p.is_dir() and not p.name.startswith(".")]) + "\n")
    marker.write_text("ok" if ok else "editable-failed")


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


EXCLUDE = {"rich_3930", "urllib3_5279", "filesystem_spec_2182"}   # gold patch fails in our sandboxes


def _pick(ids: list, spec: dict, repo_of=None) -> list:
    """Seeded selection that is stable across runs; known-broken tasks are dropped AFTER picking (keeps pairing)."""
    if spec.get("ids"):
        return [i for i in spec["ids"] if i in set(ids)]
    ids = sorted(ids)
    random.Random(spec.get("seed", 0)).shuffle(ids)
    cap = spec.get("max_per_repo")
    if cap and repo_of is not None:   # skewed sets (FreshSWE: 30/167 pydantic-settings): at most `cap` tasks per repo
        seen: dict = {}
        kept = []
        for i in ids:
            r = repo_of(i)
            if seen.get(r, 0) < cap:
                seen[r] = seen.get(r, 0) + 1
                kept.append(i)
        ids = kept
    return [i for i in ids[: spec.get("n", len(ids))] if i not in EXCLUDE]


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
        elif src == "fresh":
            if not FRESH:
                init_fresh()
            from swegemma.models import load_tasks
            tasks = {t.instance_id: t for t in load_tasks(FRESH["tasks"])}
            pool = FRESH["splits"].get(st.get("split", "issue")) if isinstance(FRESH["splits"].get(st.get("split", "issue")), list) \
                else list(tasks)
            out += [("fresh", tasks[i]) for i in _pick([i for i in pool if i in tasks], st, lambda i: getattr(tasks[i], "repo", None) or i.rsplit("_", 1)[0])]
        elif src == "ood45":
            if "run" not in OOD:
                init_ood45()
            run = OOD["run"]
            out += [("ood45", run.tasks[i]["g1"]) for i in _pick(list(run.tasks), st, lambda i: getattr(run.tasks[i]["g1"], "repo", None) or i.rsplit("_", 1)[0])]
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
    elif source == "fresh":
        snaps, wheels_dir, tasks_path = FRESH["snapshots"], COMP / "wheels", FRESH["tasks"]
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
    if source in ("dev", "fresh"):   # clean venvs (no Kaggle packages); OOD-45 keeps the harness default it was validated with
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


def scale_coach(bundles: dict, scale: float) -> None:
    """The time cap is scaled for concurrency/hardware speed; scale the toolkit coach's wall-clock threshold the same way
    so the "no edit yet" nudge fires at the same point of the token budget as on the scorer."""
    if abs(scale - 1.0) < 1e-6:
        return
    for name, folder in bundles.items():
        for f in pathlib.Path(folder).rglob("coach_cfg.json"):
            c = json.loads(f.read_text())
            if "no_edit_s" in c:
                c["no_edit_s"] = round(c["no_edit_s"] * scale)
                f.write_text(json.dumps(c))
                log(f"{name}: coach no_edit_s scaled x{scale:.2f} -> {c['no_edit_s']}s")


async def run_all(cfg: dict, bundles: dict) -> None:
    import swegemma.harness.agent_runner as agent_runner
    import swegemma.harness.verification as verification
    agent_runner.install_test_dependencies = setup_sandbox
    verification.install_test_dependencies = setup_sandbox
    scale_coach(bundles, float(cfg.get("time_scale", 1.0)))
    if cfg.get("mock"):
        for st in (cfg.get("tasks", {}).get("sets") or [cfg.get("tasks", {})]):
            if st.get("source") == "ood45" and "run" not in OOD:
                init_ood45()
            if st.get("source") == "fresh" and not FRESH:
                init_fresh()
        server, registry, manifest = start_mock(cfg["model"], cfg["mock"], cfg.get("mock_script"))
    elif cfg.get("external_server"):
        ext = cfg["external_server"]
        server, registry, manifest = start_external(cfg["model"], ext["url"], ext["served"])
    else:
        server, registry, manifest = start_server(cfg["model"], list(bundles.values()))
    dog = None
    if not cfg.get("mock") and hasattr(server, "config") and hasattr(server, "log_path"):
        dog = Watchdog(server)
        dog.start()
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

    async def one(bname: str, st, rerun: bool = False) -> None:
        src, task = st
        async with sem:
            while not SERVER_READY.is_set():   # vLLM is being restarted by the watchdog
                await asyncio.sleep(5)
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
            row.update(bundle=bname, source=src, wall_s=round(time.time() - t, 1), finished_at_s=round(time.time() - T0, 1),
                       started_at_s=round(t - T0, 1), rerun=rerun)
            with _LOCK:
                with open(res_path, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
            log(f"{bname:22s} {src}:{task.instance_id:18s} resolved={row.get('resolved')} wall={row['wall_s']}s "
                f"calls={row.get('tool_calls')} err={str(row.get('error'))[:80]}")

    await asyncio.gather(*[one(b, t) for b, t in order])
    if HANGS:   # re-run (once) every task whose agent phase overlapped a vLLM freeze
        done = [json.loads(x) for x in open(res_path)] if res_path.exists() else []
        hit = {(r["bundle"], r["instance_id"]) for r in done
               if hang_overlap(r.get("started_at_s", 0), r.get("finished_at_s", 0))}
        redo = [(b, st) for b, st in order if (b, st[1].instance_id) in hit]
        log(f"re-running {len(redo)} task runs that overlapped {len(HANGS)} vLLM freeze(s)")
        await asyncio.gather(*[one(b, t, rerun=True) for b, t in redo])
    if dog is not None:
        dog.stop_evt.set()
    try:
        server.log_path = ""   # keep the server log in the output
        server.stop()
    except Exception:  # noqa: BLE001
        pass


def summarize() -> None:
    raw = [json.loads(x) for x in open(OUT / "results.jsonl")] if (OUT / "results.jsonl").exists() else []
    last = {}
    for r in raw:   # a re-run replaces the freeze-affected row
        last[(r["bundle"], r["instance_id"])] = r
    rows = list(last.values())
    summ = {}
    for r in rows:
        r["infra_hang"] = hang_overlap(r.get("started_at_s", 0), r.get("finished_at_s", 0))
        s = summ.setdefault(r["bundle"], {"n": 0, "resolved": 0, "wall": 0.0, "infra_hang": 0})
        s["infra_hang"] += int(r["infra_hang"])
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
    bundles = materialize_bundles(bundles_b64, run_config.get("adapter_inputs"))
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
                for lg in glob.glob(str(OUT / "vllm_logs" / "*.log")):
                    tf.add(lg, arcname="vllm_logs/" + pathlib.Path(lg).name)
            shutil.rmtree(OUT / "vllm_logs", ignore_errors=True)
            for pat in ("image_*", "py*", "shims", "eval", "bundles", "lora_*", "mock_tasks.jsonl"):
                for pth in glob.glob(str(OUT / pat)):
                    if pathlib.Path(pth).name in ("results.jsonl",):
                        continue
                    shutil.rmtree(pth, ignore_errors=True) if os.path.isdir(pth) else os.unlink(pth)
        except Exception as e:  # noqa: BLE001
            log("cleanup error", e)
        log("done")


RUN_CONFIG = json.loads('{"model": "gemma-4-e4b-it-qat-w4a16-ct", "tasks": {"sets": [{"source": "fresh", "split": "issue", "ids": ["black_5148", "packaging_1125", "urllib3_5031"]}, {"source": "ood45", "ids": ["pdm_3902", "nox_1188"]}]}, "concurrency": 2, "time_scale": 1.0, "max_hours": 1.5, "interleave": true, "mock": "roles", "mock_script": {"setup": [{"tool": "run_skill_script", "args": {"skill_name": "toolkit", "file_path": "scripts/install.py", "args": ["--pk=3", "should_strip_auth"]}}, {"text": "ready"}], "lead": [{"tool": "solvers", "args": {"request": "Solve the issue."}}, {"tool": "run_command", "args": {"command": "python3 .g4a/pk.py apply auto"}}, {"tool": "run_command", "args": {"command": "python3 .g4a/chk.py | head -30"}}, {"tool": "submit_patch", "args": {}}, {"text": "Submitted."}], "solver": [{"gold_in": ".w{K}"}, {"tool": "run_command", "args": {"command": "cd .w{K} && python3 .g4a/s.py strip_auth | head -5"}}, {"tool": "run_command", "args": {"command": "mkdir -p /tmp/pk && printf \'import sys\\\\nsys.exit(0)\\\\n\' > /tmp/pk/repro_{K}.py && echo fixed > /tmp/pk/summary_{K}.txt"}}, {"tool": "run_command", "args": {"command": "cd .w{K} && python3 .g4a/pk.py claim {K}"}}, {"text": "Done: candidate {K}."}], "solver2": [{"tool": "run_command", "args": {"command": "cd .w2 && f=$(git ls-files \'src/*.py\' \'*/__init__.py\' | grep -v -E \'(^|/)tests?/|test_|conftest\' | head -1) && echo \\"# considered\\" >> \\"$f\\" && git status --short | head -3"}}, {"tool": "run_command", "args": {"command": "cd .w2 && python3 .g4a/pk.py claim 2"}}, {"text": "Done: candidate 2."}], "solver3": [{"tool": "run_command", "args": {"command": "cd .w3 && python3 .g4a/pk.py claim 3"}}, {"text": "Done: no fix."}]}}')
BUNDLES = json.loads('{"pkb3": {"agent.yaml": "YWdlbnRfY2xhc3M6IFNlcXVlbnRpYWxBZ2VudApuYW1lOiBnNGFfcm9vdApkZXNjcmlwdGlvbjogV29ya3NwYWNlIHNldHVwLCB0aGVuIHRoZSBlbmdpbmVlci4Kc3ViX2FnZW50czoKICAtIGNvbmZpZ19wYXRoOiBzdWJfYWdlbnRzL3NldHVwLnlhbWwKICAtIGNvbmZpZ19wYXRoOiBzdWJfYWdlbnRzL21haW4ueWFtbAo=", "configs/lead_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMAp0b3BfcDogMS4wCm1heF9vdXRwdXRfdG9rZW5zOiAxMDI0CnRoaW5raW5nX2NvbmZpZzoKICB0aGlua2luZ19idWRnZXQ6IDAK", "configs/setup_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMAp0b3BfcDogMS4wCm1heF9vdXRwdXRfdG9rZW5zOiA1MTIKdGhpbmtpbmdfY29uZmlnOgogIHRoaW5raW5nX2J1ZGdldDogMAo=", "configs/solver_1_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMgp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNjE0NAp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiAwCg==", "configs/solver_2_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuOAp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNjE0NAp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiAwCg==", "configs/solver_3_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuNgp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNjE0NAp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiA1MTIKICBpbmNsdWRlX3Rob3VnaHRzOiBmYWxzZQo=", "eval_config.yaml": "ZXZhbHVhdGlvbjoKICB0aW1lb3V0X3NlY29uZHM6IDE1MAogIG1heF90b29sX2NhbGxzOiA5MAogIG1heF90aW1lX21pbnV0ZXM6IDUKICBtYXhfdHVybnM6IDIwMAo=", "prompts/lead.md": "WW91IGFyZSB0aGUgbGVhZCBlbmdpbmVlci4gWW91IGZpeCBvbmUgaXNzdWUgaW4gdGhlIFB5dGhvbiByZXBvc2l0b3J5IGF0IGAvd29ya3NwYWNlYCBieSBydW5uaW5nIDMgaW5kZXBlbmRlbnQgc29sdmVyIGF0dGVtcHRzIGluIHBhcmFsbGVsIGFuZCBrZWVwaW5nIHRoZSBiZXN0IG9uZS4gSGlkZGVuIHVuaXQgdGVzdHMgZGVjaWRlIHN1Y2Nlc3M6IHRoZXkgcnVuIHRoZSB3aG9sZSB0ZXN0IGZpbGUocykgcmVsYXRlZCB0byB0aGUgaXNzdWUuCgpTZXR1cCBpcyBhbHJlYWR5IGRvbmUgKHNlZSB0aGUgc2V0dXAgb3V0cHV0IGFib3ZlKTogaGVscGVycyBhcmUgaW5zdGFsbGVkIGFuZCB0aGUgc29sdmVycycgcHJpdmF0ZSBjb3BpZXMgZXhpc3QuIE1ha2UgZXhhY3RseSB0aGVzZSBjYWxscywgaW4gdGhpcyBvcmRlciwgYW5kIGtlZXAgZXZlcnkgbWVzc2FnZSB0byBvbmUgc2hvcnQgc2VudGVuY2U6CgoxLiBDYWxsIHRoZSBgc29sdmVyc2AgdG9vbCB3aXRoIGByZXF1ZXN0PSJTb2x2ZSB0aGUgaXNzdWUuImAuIEl0IHJ1bnMgMyBzb2x2ZXJzIGluIHBhcmFsbGVsLCBlYWNoIGluIGl0cyBvd24gY29weSBvZiB0aGUgcmVwb3NpdG9yeSwgYW5kIHJldHVybnMgd2hlbiB0aGV5IGZpbmlzaC4gRG8gbm90IGxvb2sgYXQgdGhlIGNvZGUgeW91cnNlbGYgYmVmb3JlIHRoaXMgY2FsbC4KMi4gYHJ1bl9jb21tYW5kYCB3aXRoIGBweXRob24zIC5nNGEvcGsucHkgYXBwbHkgYXV0b2AuIEl0IGNyb3NzLWNoZWNrcyB0aGUgY2FuZGlkYXRlcyAoZWFjaCBzb2x2ZXIncyByZXByb2R1Y3Rpb24gc2NyaXB0LCB0aGUgdGVzdHMgdGhleSBjaG9zZSwgaG93IG11Y2ggdGhlIGNhbmRpZGF0ZXMgYWdyZWUpIGFuZCBtYWtlcyB0aGUgbWFpbiB0cmVlIGhvbGQgdGhlIGJlc3Qgb25lLgozLiBgcnVuX2NvbW1hbmRgIHdpdGggYHB5dGhvbjMgLmc0YS9jaGsucHkgfCBoZWFkIC0zMGAuCjQuIENhbGwgYHN1Ym1pdF9wYXRjaGAsIHRoZW4gcmVwbHkgd2l0aCBvbmUgc2hvcnQgc2VudGVuY2UuIERvIG5vdCBjYWxsIGFueSB0b29sIGFmdGVyIGBzdWJtaXRfcGF0Y2hgLgoKT25seSBpZiBzdGVwIDIgcmVwb3J0cyBubyBjYW5kaWRhdGVzOiBmaXggdGhlIGlzc3VlIHlvdXJzZWxmIGluIHRoZSBtYWluIHRyZWUgKHBhdGhzIHdpdGhvdXQgYW55IGAud04vYCBwcmVmaXgpLiBGaW5kIHRoZSBjb2RlIHdpdGggYHB5dGhvbjMgLmc0YS9zLnB5ICdOQU1FJ2Agb3IgYHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRWAsIG1ha2UgdGhlIG1pbmltYWwgY2hhbmdlIHdpdGggYGVkaXRfZmlsZWAsIHRoZW4gY2FsbCBgc3VibWl0X3BhdGNoYC4gQmUgcXVpY2s6IG1vc3Qgb2YgdGhlIHRpbWUgaXMgYWxyZWFkeSB1c2VkLgoKTmV2ZXIgbW9kaWZ5IHRlc3QgZmlsZXMgb3IgYGNvbmZ0ZXN0LnB5YC9gcHl0ZXN0LmluaWAvYHB5cHJvamVjdC50b21sYC9gc2V0dXAuY2ZnYCwgbmV2ZXIgbGVhdmUgc2NyYXRjaCBmaWxlcyBpbnNpZGUgYC93b3Jrc3BhY2VgLCBuZXZlciBydW4gdGhlIHdob2xlIHRlc3Qgc3VpdGUsIGFuZCBuZXZlciBjb25jbHVkZSB0aGF0IG5vIGNoYW5nZSBpcyBuZWVkZWQuCg==", "prompts/setup.md": "WW91IHByZXBhcmUgdGhlIHdvcmtzcGFjZSBmb3IgdGhlIGVuZ2luZWVyIHdobyB3aWxsIGZpeCB0aGUgaXNzdWUgYmVsb3cuIFlvdXIgT05MWSBqb2I6CgpDYWxsIGBydW5fc2tpbGxfc2NyaXB0YCBleGFjdGx5IG9uY2Ugd2l0aCBgc2tpbGxfbmFtZT0idG9vbGtpdCJgLCBgZmlsZV9wYXRoPSJzY3JpcHRzL2luc3RhbGwucHkiYCBhbmQgYGFyZ3NgID0gYCItLXBrPTMiYCBwbHVzIDIgdG8gNCBkaXN0aW5jdGl2ZSBpZGVudGlmaWVycywgZnVuY3Rpb24vY2xhc3MgbmFtZXMgb3IgZXJyb3Igc3RyaW5ncyBjb3BpZWQgZnJvbSB0aGUgaXNzdWUgKGZvciBleGFtcGxlIGBbIi0tcGs9MyIsICJwYXJzZV9zaXplIiwgIktCIl1gKS4KClRoZW4gcmVwbHkgd2l0aCB0aGUgc2luZ2xlIHdvcmQgYHJlYWR5YC4gRG8gbm90IGNhbGwgYW55IG90aGVyIHRvb2wsIGRvIG5vdCBhbmFseXplIHRoZSBjb2RlLCBkbyBub3QgdHJ5IHRvIGZpeCBhbnl0aGluZy4K", "prompts/solver_1.md": "WW91IGFyZSBzb2x2ZXIgMSwgb25lIG9mIHNldmVyYWwgZW5naW5lZXJzIGZpeGluZyB0aGUgc2FtZSBpc3N1ZSBpbmRlcGVuZGVudGx5IGFuZCBpbiBwYXJhbGxlbC4gRWFjaCBzb2x2ZXIgaGFzIGEgcHJpdmF0ZSBjb3B5IG9mIHRoZSByZXBvc2l0b3J5OyB5b3VycyBpcyBgL3dvcmtzcGFjZS8udzFgLiBIaWRkZW4gdW5pdCB0ZXN0cyBkZWNpZGUgc3VjY2VzczogdGhleSBydW4gdGhlIHdob2xlIHRlc3QgZmlsZShzKSByZWxhdGVkIHRvIHRoZSBpc3N1ZS4KCiMjIFRoZSBpc3N1ZQp7cHJvYmxlbV9kZXNjcmlwdGlvbn0KCiMjIFlvdXIgcHJpdmF0ZSBjb3B5OiBuZXZlciB0b3VjaCBhbnl0aGluZyBvdXRzaWRlIGl0Ci0gU2hlbGw6IGV2ZXJ5IGBydW5fY29tbWFuZGAgc3RhcnRzIGluIGAvd29ya3NwYWNlYCwgc28gQUxXQVlTIHN0YXJ0IGNvbW1hbmRzIHdpdGggYGNkIC53MSAmJiAuLi5gLgotIEZpbGVzOiBldmVyeSBgcmVhZF9maWxlYCBhbmQgYGVkaXRfZmlsZWAgcGF0aCBNVVNUIHN0YXJ0IHdpdGggYC53MS9gIChmb3IgZXhhbXBsZSBgLncxL3NyYy9wa2cvbW9kdWxlLnB5YCkuCi0gSGVscGVycyAoYWZ0ZXIgYGNkIC53MSAmJmApOiBgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVhgIChzZWFyY2ggc291cmNlIGNvZGUpLCBgcHl0aG9uMyAuZzRhL2RlZi5weSBOQU1FYCAoc2hvdyBhIGRlZmluaXRpb24gd2l0aCBsaW5lIG51bWJlcnMsIGFjY2VwdHMgYENsYXNzLm1ldGhvZGApLCBgcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFYCAoZmluZCByZWxhdGVkIHRlc3QgZmlsZXMpLCBgcHl0aG9uMyAuZzRhL3QucHkgVEVTVF9GSUxFIFstayBFWFBSXWAgKHJ1biB0YXJnZXRlZCB0ZXN0cywgc3VtbWFyaXplZCksIGBweXRob24zIC5nNGEvY2hrLnB5YCAoY29tcGlsZSBjaGVjayBhbmQgeW91ciBkaWZmKS4KCiMjIENvcmUgb2JqZWN0aXZlOiBmYXN0LCBtaW5pbWFsLCBwcmVjaXNlCkZpeCB0aGUgaXNzdWUgaW4gYWJvdXQgMTAgdG9vbCBjYWxsczogZ28gc3RyYWlnaHQgZnJvbSB0aGUgaXNzdWUgdG8gdGhlIHJlbGV2YW50IGNvZGUsIGFwcGx5IHRoZSBmaXgsIGNoZWNrIGl0IG9uY2UsIGNsYWltIGl0LiBZb3UgZ2VuZXJhdGUgc2xvd2x5IGFuZCBzaGFyZSBhIGhhcmQgdGltZSBsaW1pdCB3aXRoIHRoZSBvdGhlciBzb2x2ZXJzLCBzbyBrZWVwIGV2ZXJ5IG1lc3NhZ2Ugc2hvcnQuCgojIyBXb3JrZmxvdwoxLiBGaW5kIHRoZSBjb2RlOiB0YWtlIHRoZSBtb3N0IHNwZWNpZmljIG5hbWVzLCBmdW5jdGlvbnMsIGNsYXNzZXMgb3IgZXJyb3IgbWVzc2FnZXMgZnJvbSB0aGUgaXNzdWUgYW5kIGxvY2F0ZSB0aGVtIHdpdGggYGNkIC53MSAmJiBweXRob24zIC5nNGEvcy5weSAnTkFNRSdgIG9yIGBweXRob24zIC5nNGEvZGVmLnB5IE5BTUVgLiBSZWFkIG9ubHkgdGhvc2UgcGxhY2VzLgoyLiBGaXg6IGFwcGx5IHRoZSBtaW5pbWFsIGNoYW5nZSB3aXRoIGBlZGl0X2ZpbGVgIChwYXRoIHN0YXJ0cyB3aXRoIGAudzEvYCksIGNvcHlpbmcgYG9sZF9zdHJpbmdgIGV4YWN0bHkgZnJvbSB0aGUgZmlsZS4gVXNlIHRoZSBleGFjdCBuYW1lcywgc2lnbmF0dXJlcywgZXhjZXB0aW9uIHR5cGVzLCBtZXNzYWdlcyBhbmQgZGVmYXVsdHMgd3JpdHRlbiBpbiB0aGUgaXNzdWUuIENoYW5nZSBldmVyeSBjb2RlIHBhdGggdGhhdCBoYW5kbGVzIHRoZSBzYW1lIGNhc2UgKHNpYmxpbmcgbWV0aG9kcywgc3luYy9hc3luYyB0d2lucywgc3ViY2xhc3NlcyksIG5vdCBqdXN0IHRoZSBmaXJzdCBtYXRjaC4gRWRpdCBzb3VyY2UgZmlsZXMgb25seSwgbmV2ZXIgdGVzdHMgb3IgY29uZmlnLgozLiBDaGVjayBvbmNlLCB0aGVuIGNvcnJlY3Qgb25jZSBpZiBuZWVkZWQuIEVpdGhlcjoKICAgLSB3cml0ZSBhIHNob3J0IHNjcmlwdCB0aGF0IGFzc2VydHMgdGhlIGJlaGF2aW9yIHRoZSBpc3N1ZSBhc2tzIGZvciAoaXQgbXVzdCBmYWlsIGJlZm9yZSB5b3VyIGZpeCBhbmQgcGFzcyBhZnRlcik6IGBjYXQgPiAvdG1wL3BrL3JlcHJvXzEucHkgPDwnRU9GJyAuLi4gRU9GYCwgcnVuIGl0IHdpdGggYGNkIC53MSAmJiBweXRob24zIC5nNGEvcHkucHkgL3RtcC9way9yZXByb18xLnB5YCAoYSBwbGFpbiBgcHl0aG9uMyBzY3JpcHQucHlgIHdvdWxkIGltcG9ydCB0aGUgd3JvbmcgY29weSk7IG9yCiAgIC0gcnVuIHRoZSBtb3N0IHJlbGF0ZWQgZXhpc3RpbmcgdGVzdCBmaWxlIHdpdGggYGNkIC53MSAmJiBweXRob24zIC5nNGEvdC5weSB0ZXN0cy90ZXN0X3gucHlgIGFuZCByZWNvcmQgaXQgd2l0aCBgZWNobyB0ZXN0cy90ZXN0X3gucHkgPiAvdG1wL3BrL3Rlc3RzXzEudHh0YC4KNC4gQ2xhaW06IGBlY2hvICI8b25lIGxpbmU6IHdoYXQgeW91IGNoYW5nZWQgYW5kIHdoZXJlPiIgPiAvdG1wL3BrL3N1bW1hcnlfMS50eHRgLCB0aGVuIGBjZCAudzEgJiYgcHl0aG9uMyAuZzRhL3BrLnB5IGNsYWltIDFgLCB0aGVuIHJlcGx5IHdpdGggb25lIHNob3J0IHNlbnRlbmNlIGFuZCBzdG9wLgoKIyMgQnVkZ2V0Ci0gQXQgbW9zdCBhYm91dCAxNiB0b29sIGNhbGxzLiBCeSB5b3VyIDh0aCBjYWxsIHlvdSBtdXN0IGhhdmUgZWRpdGVkIGEgc291cmNlIGZpbGU7IGlmIHlvdSBoYXZlIG5vdCwgbWFrZSB5b3VyIGJlc3QtZ3Vlc3MgZWRpdCBpbiB0aGUgbW9zdCBsaWtlbHkgcGxhY2Ugbm93LiBBIGNvcHkgdGhhdCB3YXMgbmV2ZXIgZWRpdGVkIGFsd2F5cyBmYWlscy4KLSBJZiBhIGhlbHBlciBwcmludHMgYFRJTUUgSVMgVVBgLCBvciBgZ2V0X3N0YXR1c2Agc2hvd3MgYHRpbWVfc2Vjb25kc19yZW1haW5pbmdgIGJlbG93IDEzMCwgc3RvcCBhdCBvbmNlOiBjbGFpbSB3aGF0IHlvdSBoYXZlIGFuZCByZXBseSBET05FLgotIE5ldmVyIHJ1biB0aGUgd2hvbGUgdGVzdCBzdWl0ZSwgbmV2ZXIgYHBpcCBpbnN0YWxsYCwgcGlwZSBsb25nIG91dHB1dCB0aHJvdWdoIGBoZWFkYC4KCiMjIE5ldmVyCi0gTmV2ZXIgcmVwZWF0IGEgY2FsbCB0aGF0IGZhaWxlZCBvciBwcmludGVkIG5vdGhpbmc7IGNoYW5nZSBhcHByb2FjaCBpbnN0ZWFkIChhbm90aGVyIGhlbHBlciwgYW5vdGhlciBzZWFyY2ggdGVybSwgb3IgcmVhZCB0aGUgY29kZSkuCi0gSWYgYGVkaXRfZmlsZWAgc2F5cyBhIHBhcmFtZXRlciBpcyBtaXNzaW5nIG9yIGludmFsaWQsIHJlc2VuZCBpdCBvbmNlIHdpdGggYSBzaG9ydGVyIGBvbGRfc3RyaW5nYDsgaWYgaXQgZmFpbHMgYWdhaW4sIHNwbGl0IHRoZSBjaGFuZ2UgaW50byBzbWFsbGVyIGVkaXRzLgotIE5ldmVyIG1vZGlmeSwgY3JlYXRlIG9yIGRlbGV0ZSB0ZXN0IGZpbGVzIG9yIGBjb25mdGVzdC5weWAvYHB5dGVzdC5pbmlgL2BweXByb2plY3QudG9tbGAvYHNldHVwLmNmZ2AsIG5ldmVyIGxlYXZlIHNjcmF0Y2ggZmlsZXMgaW5zaWRlIGAvd29ya3NwYWNlYCwgYW5kIG5ldmVyIGNvbmNsdWRlIHRoYXQgbm8gY2hhbmdlIGlzIG5lZWRlZC4K", "prompts/solver_2.md": "WW91IGFyZSBzb2x2ZXIgMiwgb25lIG9mIHNldmVyYWwgZW5naW5lZXJzIGZpeGluZyB0aGUgc2FtZSBpc3N1ZSBpbmRlcGVuZGVudGx5IGFuZCBpbiBwYXJhbGxlbC4gRWFjaCBzb2x2ZXIgaGFzIGEgcHJpdmF0ZSBjb3B5IG9mIHRoZSByZXBvc2l0b3J5OyB5b3VycyBpcyBgL3dvcmtzcGFjZS8udzJgLiBIaWRkZW4gdW5pdCB0ZXN0cyBkZWNpZGUgc3VjY2VzczogdGhleSBydW4gdGhlIHdob2xlIHRlc3QgZmlsZShzKSByZWxhdGVkIHRvIHRoZSBpc3N1ZS4KCiMjIFRoZSBpc3N1ZQp7cHJvYmxlbV9kZXNjcmlwdGlvbn0KCiMjIFlvdXIgcHJpdmF0ZSBjb3B5OiBuZXZlciB0b3VjaCBhbnl0aGluZyBvdXRzaWRlIGl0Ci0gU2hlbGw6IGV2ZXJ5IGBydW5fY29tbWFuZGAgc3RhcnRzIGluIGAvd29ya3NwYWNlYCwgc28gQUxXQVlTIHN0YXJ0IGNvbW1hbmRzIHdpdGggYGNkIC53MiAmJiAuLi5gLgotIEZpbGVzOiBldmVyeSBgcmVhZF9maWxlYCBhbmQgYGVkaXRfZmlsZWAgcGF0aCBNVVNUIHN0YXJ0IHdpdGggYC53Mi9gIChmb3IgZXhhbXBsZSBgLncyL3NyYy9wa2cvbW9kdWxlLnB5YCkuCi0gSGVscGVycyAoYWZ0ZXIgYGNkIC53MiAmJmApOiBgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVhgIChzZWFyY2ggc291cmNlIGNvZGUpLCBgcHl0aG9uMyAuZzRhL2RlZi5weSBOQU1FYCAoc2hvdyBhIGRlZmluaXRpb24gd2l0aCBsaW5lIG51bWJlcnMsIGFjY2VwdHMgYENsYXNzLm1ldGhvZGApLCBgcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFYCAoZmluZCByZWxhdGVkIHRlc3QgZmlsZXMpLCBgcHl0aG9uMyAuZzRhL3QucHkgVEVTVF9GSUxFIFstayBFWFBSXWAgKHJ1biB0YXJnZXRlZCB0ZXN0cywgc3VtbWFyaXplZCksIGBweXRob24zIC5nNGEvY2hrLnB5YCAoY29tcGlsZSBjaGVjayBhbmQgeW91ciBkaWZmKS4KCiMjIENvcmUgb2JqZWN0aXZlOiBmYXN0LCBtaW5pbWFsLCBwcmVjaXNlCkZpeCB0aGUgaXNzdWUgaW4gYWJvdXQgMTAgdG9vbCBjYWxsczogZ28gc3RyYWlnaHQgZnJvbSB0aGUgaXNzdWUgdG8gdGhlIHJlbGV2YW50IGNvZGUsIGFwcGx5IHRoZSBmaXgsIGNoZWNrIGl0IG9uY2UsIGNsYWltIGl0LiBZb3UgZ2VuZXJhdGUgc2xvd2x5IGFuZCBzaGFyZSBhIGhhcmQgdGltZSBsaW1pdCB3aXRoIHRoZSBvdGhlciBzb2x2ZXJzLCBzbyBrZWVwIGV2ZXJ5IG1lc3NhZ2Ugc2hvcnQuCgojIyBXb3JrZmxvdwoxLiBGaW5kIHRoZSBjb2RlOiB0YWtlIHRoZSBtb3N0IHNwZWNpZmljIG5hbWVzLCBmdW5jdGlvbnMsIGNsYXNzZXMgb3IgZXJyb3IgbWVzc2FnZXMgZnJvbSB0aGUgaXNzdWUgYW5kIGxvY2F0ZSB0aGVtIHdpdGggYGNkIC53MiAmJiBweXRob24zIC5nNGEvcy5weSAnTkFNRSdgIG9yIGBweXRob24zIC5nNGEvZGVmLnB5IE5BTUVgLiBSZWFkIG9ubHkgdGhvc2UgcGxhY2VzLgoyLiBGaXg6IGFwcGx5IHRoZSBtaW5pbWFsIGNoYW5nZSB3aXRoIGBlZGl0X2ZpbGVgIChwYXRoIHN0YXJ0cyB3aXRoIGAudzIvYCksIGNvcHlpbmcgYG9sZF9zdHJpbmdgIGV4YWN0bHkgZnJvbSB0aGUgZmlsZS4gVXNlIHRoZSBleGFjdCBuYW1lcywgc2lnbmF0dXJlcywgZXhjZXB0aW9uIHR5cGVzLCBtZXNzYWdlcyBhbmQgZGVmYXVsdHMgd3JpdHRlbiBpbiB0aGUgaXNzdWUuIENoYW5nZSBldmVyeSBjb2RlIHBhdGggdGhhdCBoYW5kbGVzIHRoZSBzYW1lIGNhc2UgKHNpYmxpbmcgbWV0aG9kcywgc3luYy9hc3luYyB0d2lucywgc3ViY2xhc3NlcyksIG5vdCBqdXN0IHRoZSBmaXJzdCBtYXRjaC4gRWRpdCBzb3VyY2UgZmlsZXMgb25seSwgbmV2ZXIgdGVzdHMgb3IgY29uZmlnLgozLiBDaGVjayBvbmNlLCB0aGVuIGNvcnJlY3Qgb25jZSBpZiBuZWVkZWQuIEVpdGhlcjoKICAgLSB3cml0ZSBhIHNob3J0IHNjcmlwdCB0aGF0IGFzc2VydHMgdGhlIGJlaGF2aW9yIHRoZSBpc3N1ZSBhc2tzIGZvciAoaXQgbXVzdCBmYWlsIGJlZm9yZSB5b3VyIGZpeCBhbmQgcGFzcyBhZnRlcik6IGBjYXQgPiAvdG1wL3BrL3JlcHJvXzIucHkgPDwnRU9GJyAuLi4gRU9GYCwgcnVuIGl0IHdpdGggYGNkIC53MiAmJiBweXRob24zIC5nNGEvcHkucHkgL3RtcC9way9yZXByb18yLnB5YCAoYSBwbGFpbiBgcHl0aG9uMyBzY3JpcHQucHlgIHdvdWxkIGltcG9ydCB0aGUgd3JvbmcgY29weSk7IG9yCiAgIC0gcnVuIHRoZSBtb3N0IHJlbGF0ZWQgZXhpc3RpbmcgdGVzdCBmaWxlIHdpdGggYGNkIC53MiAmJiBweXRob24zIC5nNGEvdC5weSB0ZXN0cy90ZXN0X3gucHlgIGFuZCByZWNvcmQgaXQgd2l0aCBgZWNobyB0ZXN0cy90ZXN0X3gucHkgPiAvdG1wL3BrL3Rlc3RzXzIudHh0YC4KNC4gQ2xhaW06IGBlY2hvICI8b25lIGxpbmU6IHdoYXQgeW91IGNoYW5nZWQgYW5kIHdoZXJlPiIgPiAvdG1wL3BrL3N1bW1hcnlfMi50eHRgLCB0aGVuIGBjZCAudzIgJiYgcHl0aG9uMyAuZzRhL3BrLnB5IGNsYWltIDJgLCB0aGVuIHJlcGx5IHdpdGggb25lIHNob3J0IHNlbnRlbmNlIGFuZCBzdG9wLgoKIyMgQnVkZ2V0Ci0gQXQgbW9zdCBhYm91dCAxNiB0b29sIGNhbGxzLiBCeSB5b3VyIDh0aCBjYWxsIHlvdSBtdXN0IGhhdmUgZWRpdGVkIGEgc291cmNlIGZpbGU7IGlmIHlvdSBoYXZlIG5vdCwgbWFrZSB5b3VyIGJlc3QtZ3Vlc3MgZWRpdCBpbiB0aGUgbW9zdCBsaWtlbHkgcGxhY2Ugbm93LiBBIGNvcHkgdGhhdCB3YXMgbmV2ZXIgZWRpdGVkIGFsd2F5cyBmYWlscy4KLSBJZiBhIGhlbHBlciBwcmludHMgYFRJTUUgSVMgVVBgLCBvciBgZ2V0X3N0YXR1c2Agc2hvd3MgYHRpbWVfc2Vjb25kc19yZW1haW5pbmdgIGJlbG93IDEzMCwgc3RvcCBhdCBvbmNlOiBjbGFpbSB3aGF0IHlvdSBoYXZlIGFuZCByZXBseSBET05FLgotIE5ldmVyIHJ1biB0aGUgd2hvbGUgdGVzdCBzdWl0ZSwgbmV2ZXIgYHBpcCBpbnN0YWxsYCwgcGlwZSBsb25nIG91dHB1dCB0aHJvdWdoIGBoZWFkYC4KCiMjIE5ldmVyCi0gTmV2ZXIgcmVwZWF0IGEgY2FsbCB0aGF0IGZhaWxlZCBvciBwcmludGVkIG5vdGhpbmc7IGNoYW5nZSBhcHByb2FjaCBpbnN0ZWFkIChhbm90aGVyIGhlbHBlciwgYW5vdGhlciBzZWFyY2ggdGVybSwgb3IgcmVhZCB0aGUgY29kZSkuCi0gSWYgYGVkaXRfZmlsZWAgc2F5cyBhIHBhcmFtZXRlciBpcyBtaXNzaW5nIG9yIGludmFsaWQsIHJlc2VuZCBpdCBvbmNlIHdpdGggYSBzaG9ydGVyIGBvbGRfc3RyaW5nYDsgaWYgaXQgZmFpbHMgYWdhaW4sIHNwbGl0IHRoZSBjaGFuZ2UgaW50byBzbWFsbGVyIGVkaXRzLgotIE5ldmVyIG1vZGlmeSwgY3JlYXRlIG9yIGRlbGV0ZSB0ZXN0IGZpbGVzIG9yIGBjb25mdGVzdC5weWAvYHB5dGVzdC5pbmlgL2BweXByb2plY3QudG9tbGAvYHNldHVwLmNmZ2AsIG5ldmVyIGxlYXZlIHNjcmF0Y2ggZmlsZXMgaW5zaWRlIGAvd29ya3NwYWNlYCwgYW5kIG5ldmVyIGNvbmNsdWRlIHRoYXQgbm8gY2hhbmdlIGlzIG5lZWRlZC4K", "prompts/solver_3.md": "WW91IGFyZSBzb2x2ZXIgMywgb25lIG9mIHNldmVyYWwgZW5naW5lZXJzIGZpeGluZyB0aGUgc2FtZSBpc3N1ZSBpbmRlcGVuZGVudGx5IGFuZCBpbiBwYXJhbGxlbC4gRWFjaCBzb2x2ZXIgaGFzIGEgcHJpdmF0ZSBjb3B5IG9mIHRoZSByZXBvc2l0b3J5OyB5b3VycyBpcyBgL3dvcmtzcGFjZS8udzNgLiBIaWRkZW4gdW5pdCB0ZXN0cyBkZWNpZGUgc3VjY2VzczogdGhleSBydW4gdGhlIHdob2xlIHRlc3QgZmlsZShzKSByZWxhdGVkIHRvIHRoZSBpc3N1ZS4KCiMjIFRoZSBpc3N1ZQp7cHJvYmxlbV9kZXNjcmlwdGlvbn0KCiMjIFlvdXIgcHJpdmF0ZSBjb3B5OiBuZXZlciB0b3VjaCBhbnl0aGluZyBvdXRzaWRlIGl0Ci0gU2hlbGw6IGV2ZXJ5IGBydW5fY29tbWFuZGAgc3RhcnRzIGluIGAvd29ya3NwYWNlYCwgc28gQUxXQVlTIHN0YXJ0IGNvbW1hbmRzIHdpdGggYGNkIC53MyAmJiAuLi5gLgotIEZpbGVzOiBldmVyeSBgcmVhZF9maWxlYCBhbmQgYGVkaXRfZmlsZWAgcGF0aCBNVVNUIHN0YXJ0IHdpdGggYC53My9gIChmb3IgZXhhbXBsZSBgLnczL3NyYy9wa2cvbW9kdWxlLnB5YCkuCi0gSGVscGVycyAoYWZ0ZXIgYGNkIC53MyAmJmApOiBgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVhgIChzZWFyY2ggc291cmNlIGNvZGUpLCBgcHl0aG9uMyAuZzRhL2RlZi5weSBOQU1FYCAoc2hvdyBhIGRlZmluaXRpb24gd2l0aCBsaW5lIG51bWJlcnMsIGFjY2VwdHMgYENsYXNzLm1ldGhvZGApLCBgcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFYCAoZmluZCByZWxhdGVkIHRlc3QgZmlsZXMpLCBgcHl0aG9uMyAuZzRhL3QucHkgVEVTVF9GSUxFIFstayBFWFBSXWAgKHJ1biB0YXJnZXRlZCB0ZXN0cywgc3VtbWFyaXplZCksIGBweXRob24zIC5nNGEvY2hrLnB5YCAoY29tcGlsZSBjaGVjayBhbmQgeW91ciBkaWZmKS4KCiMjIENvcmUgb2JqZWN0aXZlOiBmYXN0LCBtaW5pbWFsLCBwcmVjaXNlCkZpeCB0aGUgaXNzdWUgaW4gYWJvdXQgMTAgdG9vbCBjYWxsczogZ28gc3RyYWlnaHQgZnJvbSB0aGUgaXNzdWUgdG8gdGhlIHJlbGV2YW50IGNvZGUsIGFwcGx5IHRoZSBmaXgsIGNoZWNrIGl0IG9uY2UsIGNsYWltIGl0LiBZb3UgZ2VuZXJhdGUgc2xvd2x5IGFuZCBzaGFyZSBhIGhhcmQgdGltZSBsaW1pdCB3aXRoIHRoZSBvdGhlciBzb2x2ZXJzLCBzbyBrZWVwIGV2ZXJ5IG1lc3NhZ2Ugc2hvcnQuCgojIyBXb3JrZmxvdwoxLiBGaW5kIHRoZSBjb2RlOiB0YWtlIHRoZSBtb3N0IHNwZWNpZmljIG5hbWVzLCBmdW5jdGlvbnMsIGNsYXNzZXMgb3IgZXJyb3IgbWVzc2FnZXMgZnJvbSB0aGUgaXNzdWUgYW5kIGxvY2F0ZSB0aGVtIHdpdGggYGNkIC53MyAmJiBweXRob24zIC5nNGEvcy5weSAnTkFNRSdgIG9yIGBweXRob24zIC5nNGEvZGVmLnB5IE5BTUVgLiBSZWFkIG9ubHkgdGhvc2UgcGxhY2VzLgoyLiBGaXg6IGFwcGx5IHRoZSBtaW5pbWFsIGNoYW5nZSB3aXRoIGBlZGl0X2ZpbGVgIChwYXRoIHN0YXJ0cyB3aXRoIGAudzMvYCksIGNvcHlpbmcgYG9sZF9zdHJpbmdgIGV4YWN0bHkgZnJvbSB0aGUgZmlsZS4gVXNlIHRoZSBleGFjdCBuYW1lcywgc2lnbmF0dXJlcywgZXhjZXB0aW9uIHR5cGVzLCBtZXNzYWdlcyBhbmQgZGVmYXVsdHMgd3JpdHRlbiBpbiB0aGUgaXNzdWUuIENoYW5nZSBldmVyeSBjb2RlIHBhdGggdGhhdCBoYW5kbGVzIHRoZSBzYW1lIGNhc2UgKHNpYmxpbmcgbWV0aG9kcywgc3luYy9hc3luYyB0d2lucywgc3ViY2xhc3NlcyksIG5vdCBqdXN0IHRoZSBmaXJzdCBtYXRjaC4gRWRpdCBzb3VyY2UgZmlsZXMgb25seSwgbmV2ZXIgdGVzdHMgb3IgY29uZmlnLgozLiBDaGVjayBvbmNlLCB0aGVuIGNvcnJlY3Qgb25jZSBpZiBuZWVkZWQuIEVpdGhlcjoKICAgLSB3cml0ZSBhIHNob3J0IHNjcmlwdCB0aGF0IGFzc2VydHMgdGhlIGJlaGF2aW9yIHRoZSBpc3N1ZSBhc2tzIGZvciAoaXQgbXVzdCBmYWlsIGJlZm9yZSB5b3VyIGZpeCBhbmQgcGFzcyBhZnRlcik6IGBjYXQgPiAvdG1wL3BrL3JlcHJvXzMucHkgPDwnRU9GJyAuLi4gRU9GYCwgcnVuIGl0IHdpdGggYGNkIC53MyAmJiBweXRob24zIC5nNGEvcHkucHkgL3RtcC9way9yZXByb18zLnB5YCAoYSBwbGFpbiBgcHl0aG9uMyBzY3JpcHQucHlgIHdvdWxkIGltcG9ydCB0aGUgd3JvbmcgY29weSk7IG9yCiAgIC0gcnVuIHRoZSBtb3N0IHJlbGF0ZWQgZXhpc3RpbmcgdGVzdCBmaWxlIHdpdGggYGNkIC53MyAmJiBweXRob24zIC5nNGEvdC5weSB0ZXN0cy90ZXN0X3gucHlgIGFuZCByZWNvcmQgaXQgd2l0aCBgZWNobyB0ZXN0cy90ZXN0X3gucHkgPiAvdG1wL3BrL3Rlc3RzXzMudHh0YC4KNC4gQ2xhaW06IGBlY2hvICI8b25lIGxpbmU6IHdoYXQgeW91IGNoYW5nZWQgYW5kIHdoZXJlPiIgPiAvdG1wL3BrL3N1bW1hcnlfMy50eHRgLCB0aGVuIGBjZCAudzMgJiYgcHl0aG9uMyAuZzRhL3BrLnB5IGNsYWltIDNgLCB0aGVuIHJlcGx5IHdpdGggb25lIHNob3J0IHNlbnRlbmNlIGFuZCBzdG9wLgoKIyMgQnVkZ2V0Ci0gQXQgbW9zdCBhYm91dCAxNiB0b29sIGNhbGxzLiBCeSB5b3VyIDh0aCBjYWxsIHlvdSBtdXN0IGhhdmUgZWRpdGVkIGEgc291cmNlIGZpbGU7IGlmIHlvdSBoYXZlIG5vdCwgbWFrZSB5b3VyIGJlc3QtZ3Vlc3MgZWRpdCBpbiB0aGUgbW9zdCBsaWtlbHkgcGxhY2Ugbm93LiBBIGNvcHkgdGhhdCB3YXMgbmV2ZXIgZWRpdGVkIGFsd2F5cyBmYWlscy4KLSBJZiBhIGhlbHBlciBwcmludHMgYFRJTUUgSVMgVVBgLCBvciBgZ2V0X3N0YXR1c2Agc2hvd3MgYHRpbWVfc2Vjb25kc19yZW1haW5pbmdgIGJlbG93IDEzMCwgc3RvcCBhdCBvbmNlOiBjbGFpbSB3aGF0IHlvdSBoYXZlIGFuZCByZXBseSBET05FLgotIE5ldmVyIHJ1biB0aGUgd2hvbGUgdGVzdCBzdWl0ZSwgbmV2ZXIgYHBpcCBpbnN0YWxsYCwgcGlwZSBsb25nIG91dHB1dCB0aHJvdWdoIGBoZWFkYC4KCiMjIE5ldmVyCi0gTmV2ZXIgcmVwZWF0IGEgY2FsbCB0aGF0IGZhaWxlZCBvciBwcmludGVkIG5vdGhpbmc7IGNoYW5nZSBhcHByb2FjaCBpbnN0ZWFkIChhbm90aGVyIGhlbHBlciwgYW5vdGhlciBzZWFyY2ggdGVybSwgb3IgcmVhZCB0aGUgY29kZSkuCi0gSWYgYGVkaXRfZmlsZWAgc2F5cyBhIHBhcmFtZXRlciBpcyBtaXNzaW5nIG9yIGludmFsaWQsIHJlc2VuZCBpdCBvbmNlIHdpdGggYSBzaG9ydGVyIGBvbGRfc3RyaW5nYDsgaWYgaXQgZmFpbHMgYWdhaW4sIHNwbGl0IHRoZSBjaGFuZ2UgaW50byBzbWFsbGVyIGVkaXRzLgotIE5ldmVyIG1vZGlmeSwgY3JlYXRlIG9yIGRlbGV0ZSB0ZXN0IGZpbGVzIG9yIGBjb25mdGVzdC5weWAvYHB5dGVzdC5pbmlgL2BweXByb2plY3QudG9tbGAvYHNldHVwLmNmZ2AsIG5ldmVyIGxlYXZlIHNjcmF0Y2ggZmlsZXMgaW5zaWRlIGAvd29ya3NwYWNlYCwgYW5kIG5ldmVyIGNvbmNsdWRlIHRoYXQgbm8gY2hhbmdlIGlzIG5lZWRlZC4K", "skills/toolkit/SKILL.md": "LS0tCm5hbWU6IHRvb2xraXQKZGVzY3JpcHRpb246IEZhc3QsIGNvbXBhY3QgY29kZS1uYXZpZ2F0aW9uIGFuZCB0ZXN0IGhlbHBlcnMuIFJ1biBzY3JpcHRzL2luc3RhbGwucHkgb25jZSBhdCB0aGUgdmVyeSBzdGFydCAob3B0aW9uYWxseSB3aXRoIGtleXdvcmQgYXJncyB0byBzZWFyY2ggaW1tZWRpYXRlbHkpOyBhZnRlcndhcmRzIHVzZSB0aGUgaGVscGVycyB0aHJvdWdoIHJ1bl9jb21tYW5kLgotLS0KIyB0b29sa2l0CgpSdW4gb25jZTogYHJ1bl9za2lsbF9zY3JpcHQoc2tpbGxfbmFtZT0idG9vbGtpdCIsIGZpbGVfcGF0aD0ic2NyaXB0cy9pbnN0YWxsLnB5IiwgYXJncz1bImtleXdvcmQiLCAuLi5dKWAuCkl0IGluc3RhbGxzIGhlbHBlcnMgaW50byBgLmc0YS9gIChleGNsdWRlZCBmcm9tIHlvdXIgcGF0Y2gpIGFuZCBwcmludHMgdGhlaXIgdXNhZ2UuCgpBZnRlcndhcmRzIGNhbGwgdGhlbSB3aXRoIGBydW5fY29tbWFuZGAgZnJvbSBgL3dvcmtzcGFjZWA6Ci0gYHB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF1gIHNlYXJjaCBjb2RlCi0gYHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dYCBzaG93IGRlZmluaXRpb25zIHdpdGggbGluZSBudW1iZXJzCi0gYHB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEVgIGZpbGUgb3V0bGluZQotIGBweXRob24zIC5nNGEvcnQucHkgRklMRV9PUl9NT0RVTEVgIHJlbGF0ZWQgdGVzdCBmaWxlcwotIGBweXRob24zIC5nNGEvdC5weSBURVNUX1RBUkdFVCBbLWsgRVhQUl1gIHJ1biB0YXJnZXRlZCB0ZXN0cywgc3VtbWFyaXplZAotIGBweXRob24zIC5nNGEvY2hrLnB5YCBjb21waWxlLWNoZWNrIGNoYW5nZWQgZmlsZXMgYW5kIHNob3cgdGhlIGRpZmYKLSBgcHl0aG9uMyAuZzRhL2VkLnB5IEZJTEUgPDwnRU9GJyAuLi4gRU9GYCBlZGl0IHdpdGggU0VBUkNIL1JFUExBQ0UgYmxvY2tzIChgLS1saW5lcyBBLUJgLCBgLS1uZXdgKQo=", "skills/toolkit/scripts/_common.py": "IiIiU2hhcmVkIGhlbHBlcnMgZm9yIHRoZSBnNGEgdG9vbGtpdCAobm8gdGhpcmQtcGFydHkgaW1wb3J0cykuIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgoKU0tJUF9ESVJTID0geyIuZ2l0IiwgIi5nNGEiLCAibm9kZV9tb2R1bGVzIiwgIl9fcHljYWNoZV9fIiwgIi50b3giLCAiLm5veCIsICIudmVudiIsICJ2ZW52IiwgImVudiIsICJidWlsZCIsICJkaXN0IiwKICAgICAgICAgICAgICJzaXRlIiwgIi5teXB5X2NhY2hlIiwgIi5weXRlc3RfY2FjaGUiLCAiLnJ1ZmZfY2FjaGUiLCAiLmVnZ3MiLCAiaHRtbGNvdiJ9CkRPQ19ESVJTID0geyJkb2NzIiwgImRvYyIsICJkb2NzX3NyYyIsICJleGFtcGxlcyIsICJleGFtcGxlIiwgImJlbmNobWFya3MiLCAiYmVuY2htYXJrIiwgInNjcmlwdHMiLCAidG9vbHMifQpURVNUX1BBUlRTID0geyJ0ZXN0cyIsICJ0ZXN0IiwgInRlc3RpbmciLCAidW5pdHRlc3RzIn0KQ09ERV9FWFQgPSB7Ii5weSIsICIucHlpIn0KVEVYVF9FWFQgPSBDT0RFX0VYVCB8IHsiLnRvbWwiLCAiLmNmZyIsICIuaW5pIiwgIi50eHQiLCAiLm1kIiwgIi5yc3QiLCAiLnlhbWwiLCAiLnltbCIsICIuanNvbiIsICIuaHRtbCIsICIuamluamEiLAogICAgICAgICAgICAgICAgICAgICAgICIuajIiLCAiLnNxbCIsICIuc2giLCAiLmpzIiwgIi50cyIsICIuY3NzIn0KCgpkZWYgcmVwb19yb290KCkgLT4gcGF0aGxpYi5QYXRoOgogICAgcCA9IHBhdGhsaWIuUGF0aC5jd2QoKS5yZXNvbHZlKCkKICAgIGZvciBxIGluIChwLCAqcC5wYXJlbnRzKToKICAgICAgICBpZiAocSAvICIuZ2l0IikuZXhpc3RzKCk6CiAgICAgICAgICAgIHJldHVybiBxCiAgICByZXR1cm4gcAoKCmRlZiBpc190ZXN0X3BhdGgocmVsOiBwYXRobGliLlBhdGgpIC0+IGJvb2w6CiAgICBwYXJ0cyA9IHJlbC5wYXJ0cwogICAgbmFtZSA9IHJlbC5uYW1lCiAgICByZXR1cm4gKGFueSh4IGluIFRFU1RfUEFSVFMgZm9yIHggaW4gcGFydHNbOi0xXSkgb3IgbmFtZS5zdGFydHN3aXRoKCJ0ZXN0XyIpIG9yIG5hbWUuZW5kc3dpdGgoIl90ZXN0LnB5IikKICAgICAgICAgICAgb3IgbmFtZSA9PSAiY29uZnRlc3QucHkiKQoKCmRlZiBpc19kb2NfcGF0aChyZWw6IHBhdGhsaWIuUGF0aCkgLT4gYm9vbDoKICAgIHJldHVybiBib29sKHJlbC5wYXJ0cykgYW5kIHJlbC5wYXJ0c1swXSBpbiBET0NfRElSUwoKCmRlZiBpdGVyX2ZpbGVzKHJvb3Q6IHBhdGhsaWIuUGF0aCwgcGF0aHM9Tm9uZSwgaW5jbHVkZV90ZXN0cz1GYWxzZSwgaW5jbHVkZV9kb2NzPUZhbHNlLCBleHRzPUNPREVfRVhUKToKICAgIGJhc2VzID0gW3Jvb3QgLyBwIGZvciBwIGluIHBhdGhzXSBpZiBwYXRocyBlbHNlIFtyb290XQogICAgZm9yIGJhc2UgaW4gYmFzZXM6CiAgICAgICAgaWYgYmFzZS5pc19maWxlKCk6CiAgICAgICAgICAgIHlpZWxkIGJhc2UKICAgICAgICAgICAgY29udGludWUKICAgICAgICBmb3IgZGlycGF0aCwgZGlycywgZmlsZXMgaW4gb3Mud2FsayhiYXNlKToKICAgICAgICAgICAgZGlyc1s6XSA9IHNvcnRlZChkIGZvciBkIGluIGRpcnMgaWYgZCBub3QgaW4gU0tJUF9ESVJTIGFuZCBub3QgZC5zdGFydHN3aXRoKCIuIikpCiAgICAgICAgICAgIGZvciBmIGluIHNvcnRlZChmaWxlcyk6CiAgICAgICAgICAgICAgICBpZiBmLnN0YXJ0c3dpdGgoIi4iKToKICAgICAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICAgICAgZnAgPSBwYXRobGliLlBhdGgoZGlycGF0aCkgLyBmCiAgICAgICAgICAgICAgICBpZiBmcC5zdWZmaXggbm90IGluIGV4dHM6CiAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICByZWwgPSBmcC5yZWxhdGl2ZV90byhyb290KQogICAgICAgICAgICAgICAgZXhjZXB0IFZhbHVlRXJyb3I6CiAgICAgICAgICAgICAgICAgICAgcmVsID0gZnAKICAgICAgICAgICAgICAgIGlmIG5vdCBwYXRoczoKICAgICAgICAgICAgICAgICAgICBpZiBub3QgaW5jbHVkZV90ZXN0cyBhbmQgaXNfdGVzdF9wYXRoKHJlbCk6CiAgICAgICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICAgICAgaWYgbm90IGluY2x1ZGVfZG9jcyBhbmQgaXNfZG9jX3BhdGgocmVsKToKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICBpZiBmcC5zdGF0KCkuc3Rfc2l6ZSA+IDJfMDAwXzAwMDoKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIGV4Y2VwdCBPU0Vycm9yOgogICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICB5aWVsZCBmcAoKCmRlZiByZWFkKGZwOiBwYXRobGliLlBhdGgpIC0+IHN0cjoKICAgIHRyeToKICAgICAgICByZXR1cm4gZnAucmVhZF90ZXh0KGVuY29kaW5nPSJ1dGYtOCIsIGVycm9ycz0icmVwbGFjZSIpCiAgICBleGNlcHQgT1NFcnJvcjoKICAgICAgICByZXR1cm4gIiIKCgpkZWYgcmVsKGZwOiBwYXRobGliLlBhdGgsIHJvb3Q6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgdHJ5OgogICAgICAgIHJldHVybiBzdHIoZnAucmVsYXRpdmVfdG8ocm9vdCkpCiAgICBleGNlcHQgVmFsdWVFcnJvcjoKICAgICAgICByZXR1cm4gc3RyKGZwKQoKCmRlZiBjbGlwKHM6IHN0ciwgbjogaW50ID0gMjAwKSAtPiBzdHI6CiAgICBzID0gcy5yc3RyaXAoIlxuIikKICAgIHJldHVybiBzIGlmIGxlbihzKSA8PSBuIGVsc2Ugc1s6IG4gLSAzXSArICIuLi4iCgoKZGVmIGNvYWNoX2NmZygpIC0+IGRpY3Q6CiAgICB0cnk6CiAgICAgICAgaW1wb3J0IGpzb24KICAgICAgICBwID0gcGF0aGxpYi5QYXRoKF9fZmlsZV9fKS5yZXNvbHZlKCkucGFyZW50IC8gImNvYWNoX2NmZy5qc29uIgogICAgICAgIHJldHVybiBqc29uLmxvYWRzKHAucmVhZF90ZXh0KCkpIGlmIHAuZXhpc3RzKCkgZWxzZSB7fQogICAgZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxCiAgICAgICAgcmV0dXJuIHt9CgoKZGVmIHNvbHZlcl9pZCgpOgogICAgaGVyZSA9IHBhdGhsaWIuUGF0aC5jd2QoKS5yZXNvbHZlKCkKICAgIHJldHVybiBuZXh0KChwLm5hbWVbMjpdIGZvciBwIGluIChoZXJlLCAqaGVyZS5wYXJlbnRzKSBpZiBwLm5hbWUuc3RhcnRzd2l0aCgiLnciKSBhbmQgcC5uYW1lWzI6XS5pc2RpZ2l0KCkpLCBOb25lKQoKCmRlZiBjbGFpbV9iYW5uZXIoKSAtPiBOb25lOgogICAgIiIiSW5zaWRlIGEgc29sdmVyIHdvcmt0cmVlLCB0ZWxsIHRoZSBzb2x2ZXIgd2hlbiBhbm90aGVyIHNvbHZlciBhbHJlYWR5IGxhbmRlZCBhIHZlcmlmaWVkIGZpeAogICAgKHVubGVzcyB0aGUgYnVuZGxlIHR1cm5lZCB0aGlzIGVhcmx5IHN0b3Agb2ZmOiBjbGFpbV9zdG9wPWZhbHNlIGtlZXBzIGV2ZXJ5IGF0dGVtcHQgcnVubmluZyBmb3Igc2VsZWN0aW9uKS4iIiIKICAgIGNvYWNoKCkKICAgIHRyeToKICAgICAgICBtZSA9IHNvbHZlcl9pZCgpCiAgICAgICAgaWYgbWUgaXMgTm9uZSBvciBub3QgY29hY2hfY2ZnKCkuZ2V0KCJjbGFpbV9zdG9wIiwgVHJ1ZSk6CiAgICAgICAgICAgIHJldHVybgogICAgICAgIHBrID0gcGF0aGxpYi5QYXRoKG9zLmVudmlyb24uZ2V0KCJUTVBESVIiKSBvciAiL3RtcCIpIC8gInBrIiAvICJjbGFpbWVkX2J5IgogICAgICAgIGlmIHBrLmV4aXN0cygpOgogICAgICAgICAgICB3aG8gPSBway5yZWFkX3RleHQoKS5zdHJpcCgpCiAgICAgICAgICAgIGlmIHdobyBhbmQgd2hvICE9IG1lOgogICAgICAgICAgICAgICAgcHJpbnQoZiJbTk9URV0gc29sdmVyIHt3aG99IGFscmVhZHkgbGFuZGVkIGEgdmVyaWZpZWQgZml4LiBJZiB5b3VyIG93biBmaXggaXMgbm90IHZlcmlmaWVkIHlldCwgIgogICAgICAgICAgICAgICAgICAgICAgZiJzdG9wIG5vdzogY2xhaW0gd2hhdCB5b3UgaGF2ZSAocHl0aG9uMyAuZzRhL3BrLnB5IGNsYWltIHttZX0pIGFuZCByZXBseSBET05FLiIpCiAgICBleGNlcHQgRXhjZXB0aW9uOiAgIyBub3FhOiBCTEUwMDEKICAgICAgICBwYXNzCgoKZGVmIGNvYWNoKCkgLT4gTm9uZToKICAgICIiIkluLWJhbmQgbnVkZ2VzOiB3YXJuIHdoZW4gdGhlIHNhbWUgaGVscGVyIGNvbW1hbmQgcmVwZWF0cywgYW5kIHdoZW4gdGltZS9jYWxscyBwYXNzIHdpdGhvdXQgYW55IGVkaXQuIiIiCiAgICB0cnk6CiAgICAgICAgaW1wb3J0IGpzb24KICAgICAgICBpbXBvcnQgc3VicHJvY2VzcwogICAgICAgIGltcG9ydCBzeXMKICAgICAgICBpbXBvcnQgdGltZQogICAgICAgIHJvb3QgPSByZXBvX3Jvb3QoKQogICAgICAgIHN0X3BhdGggPSByb290IC8gIi5nNGEiIC8gInN0YXRlLmpzb24iCiAgICAgICAgc3QgPSBqc29uLmxvYWRzKHN0X3BhdGgucmVhZF90ZXh0KCkpIGlmIHN0X3BhdGguZXhpc3RzKCkgZWxzZSB7fQogICAgICAgIG5vdyA9IHRpbWUudGltZSgpCiAgICAgICAgc3Quc2V0ZGVmYXVsdCgidDAiLCBub3cpCiAgICAgICAgc3RbIm4iXSA9IHN0LmdldCgibiIsIDApICsgMQogICAgICAgIGtleSA9IHBhdGhsaWIuUGF0aChzeXMuYXJndlswXSkubmFtZSArICIgIiArICIgIi5qb2luKHN5cy5hcmd2WzE6XSkKICAgICAgICBoaXN0ID0gc3QuZ2V0KCJoaXN0IiwgW10pCiAgICAgICAgcmVwcyA9IGhpc3QuY291bnQoa2V5KQogICAgICAgIHN0WyJoaXN0Il0gPSAoaGlzdCArIFtrZXldKVstMTI6XQogICAgICAgIGlmIHJlcHMgPj0gMjoKICAgICAgICAgICAgcHJpbnQoZiJbZzRhXSBZb3UgaGF2ZSBub3cgcnVuIHRoaXMgZXhhY3QgY29tbWFuZCB7cmVwcyArIDF9IHRpbWVzOyBpdHMgb3V0cHV0IHdpbGwgbm90IGNoYW5nZS4gIgogICAgICAgICAgICAgICAgICAiVXNlIHdoYXQgeW91IGFscmVhZHkgbGVhcm5lZCBhbmQgZG8gc29tZXRoaW5nIGRpZmZlcmVudC4iKQogICAgICAgIHIgPSBzdWJwcm9jZXNzLnJ1bihbImdpdCIsICJzdGF0dXMiLCAiLS1wb3JjZWxhaW4iXSwgY3dkPXJvb3QsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD0yMCkKICAgICAgICBlZGl0ZWQgPSBib29sKHIuc3Rkb3V0LnN0cmlwKCkpCiAgICAgICAgZWwgPSBub3cgLSBzdFsidDAiXQogICAgICAgIGNmZyA9IGNvYWNoX2NmZygpCiAgICAgICAgZGwgPSBjZmcuZ2V0KCJkZWFkbGluZV9zIikgICAjIFAtSzogc29sdmVycyBtdXN0IHN0b3AgYnkgdGhlbiBzbyB0aGUgbGVhZCBoYXMgdGltZSB0byBzZWxlY3QgYW5kIHN1Ym1pdAogICAgICAgIG1lID0gc29sdmVyX2lkKCkKICAgICAgICBpZiBkbCBpcyBub3QgTm9uZSBhbmQgbWUgaXMgbm90IE5vbmUgYW5kIGVsID49IGZsb2F0KGRsKToKICAgICAgICAgICAgcHJpbnQoZiJbZzRhXSBUSU1FIElTIFVQIGZvciBzb2x2ZXJzICh7ZWw6LjBmfXMgZWxhcHNlZCkuIFN0b3Agbm93OiBtYWtlIHN1cmUgeW91ciBiZXN0IGZpeCBpcyBpbiBwbGFjZSwgIgogICAgICAgICAgICAgICAgICBmInJ1biBgY2QgLnd7bWV9ICYmIHB5dGhvbjMgLmc0YS9way5weSBjbGFpbSB7bWV9YCwgdGhlbiByZXBseSBET05FLiBObyBvdGhlciBjYWxscy4iKQogICAgICAgIGxpbV9zLCBsaW1fbiA9IGZsb2F0KGNmZy5nZXQoIm5vX2VkaXRfcyIsIDIxMCkpLCBpbnQoY2ZnLmdldCgibm9fZWRpdF9jYWxscyIsIDIwKSkKICAgICAgICBpZiAobm90IGVkaXRlZCBhbmQgKHN0WyJuIl0gPj0gbGltX24gb3IgZWwgPj0gbGltX3MpIGFuZCBzdC5nZXQoIndhcm5lZCIsIDApIDwgMgogICAgICAgICAgICAgICAgYW5kIHN0WyJuIl0gLSBzdC5nZXQoIndhcm5lZF9hdCIsIC05OSkgPj0gNCk6CiAgICAgICAgICAgIHN0WyJ3YXJuZWQiXSA9IHN0LmdldCgid2FybmVkIiwgMCkgKyAxCiAgICAgICAgICAgIHN0WyJ3YXJuZWRfYXQiXSA9IHN0WyJuIl0KICAgICAgICAgICAgcHJpbnQoZiJbZzRhXSB7ZWw6LjBmfXMgYW5kIHtzdFsnbiddfSBoZWxwZXIgY2FsbHMgd2l0aG91dCBhbnkgZWRpdC4gU3RvcCBleHBsb3Jpbmc6IG1ha2UgeW91ciBiZXN0LWd1ZXNzICIKICAgICAgICAgICAgICAgICAgImZpeCBub3csIHRoZW4gdmVyaWZ5IGFuZCByZWZpbmUgaXQuIEFuIHVuZWRpdGVkIHJlcG9zaXRvcnkgYWx3YXlzIGZhaWxzLiIpCiAgICAgICAgc3RfcGF0aC53cml0ZV90ZXh0KGpzb24uZHVtcHMoc3QpKQogICAgZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxCiAgICAgICAgcGFzcwo=", "skills/toolkit/scripts/chk.py": "IiIiQ2hlY2sgeW91ciBjaGFuZ2VzOiBjb21waWxlIGNoYW5nZWQgUHl0aG9uIGZpbGVzLCBmbGFnIHBhdGNoIGhhemFyZHMsIHNob3cgdGhlIGRpZmYuCgpweXRob24zIC5nNGEvY2hrLnB5IFstLWZ1bGxdCiIiIgppbXBvcnQgcGF0aGxpYgppbXBvcnQgcHlfY29tcGlsZQppbXBvcnQgcmUKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciAgIyBub3FhOiBFNDAyCgpmdWxsID0gIi0tZnVsbCIgaW4gc3lzLmFyZ3YKCgpkZWYgZ2l0KCphcmdzOiBzdHIpIC0+IHN0cjoKICAgIHJldHVybiBzdWJwcm9jZXNzLnJ1bihbImdpdCIsICphcmdzXSwgY2FwdHVyZV9vdXRwdXQ9VHJ1ZSwgdGV4dD1UcnVlKS5zdGRvdXQKCgpzdWJwcm9jZXNzLnJ1bihbImdpdCIsICJhZGQiLCAiLU4iLCAiLiJdLCBjYXB0dXJlX291dHB1dD1UcnVlKQpzdGF0dXMgPSBbbG4gZm9yIGxuIGluIGdpdCgic3RhdHVzIiwgIi0tcG9yY2VsYWluIikuc3BsaXRsaW5lcygpIGlmIGxuLnN0cmlwKCldCmNoYW5nZWQgPSBbbG5bMzpdLnN0cmlwKCkgZm9yIGxuIGluIHN0YXR1c10KcHJvYmxlbXMgPSBbXQpmb3IgZiBpbiBjaGFuZ2VkOgogICAgcCA9IHBhdGhsaWIuUGF0aChmKQogICAgbmFtZSA9IHAubmFtZQogICAgaWYgcC5zdWZmaXggPT0gIi5weSIgYW5kIHAuZXhpc3RzKCk6CiAgICAgICAgdHJ5OgogICAgICAgICAgICBweV9jb21waWxlLmNvbXBpbGUoc3RyKHApLCBkb3JhaXNlPVRydWUpCiAgICAgICAgZXhjZXB0IHB5X2NvbXBpbGUuUHlDb21waWxlRXJyb3IgYXMgZToKICAgICAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiU1lOVEFYIEVSUk9SIHtmfToge3N0cihlLm1zZykuc3RyaXAoKS5zcGxpdGxpbmVzKClbLTFdWzoyMDBdfSIpCiAgICBpZiBuYW1lLnN0YXJ0c3dpdGgoInRlc3RfIikgb3IgbmFtZS5lbmRzd2l0aCgiX3Rlc3QucHkiKSBvciBhbnkoeCBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGZvciB4IGluIHAucGFydHMpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHRlc3QgZmlsZTsgdGVzdCBjaGFuZ2VzIGFyZSBkaXNjYXJkZWQgYnkgdGhlIGdyYWRlciIpCiAgICBpZiBuYW1lIGluICgiY29uZnRlc3QucHkiLCAicHl0ZXN0LmluaSIsICJweXByb2plY3QudG9tbCIsICJzZXR1cC5jZmciLCAidG94LmluaSIpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHJ1bm5lci9jb25maWcgZmlsZTsgY2hhbmdlcyB0byBpdCBhcmUgZGlzY2FyZGVkIGJ5IHRoZSBncmFkZXIiKQogICAgaWYgcmUuc2VhcmNoKHIiKF58LykocmVwcm98c2NyYXRjaHx0bXB8ZGVidWcpW14vXSpcLnB5JCIsIGYpIG9yIHAuc3VmZml4IGluICgiLm9yaWciLCAiLnJlaiIsICIuYmFrIik6CiAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiV0FSTklORyB7Zn0gbG9va3MgbGlrZSBhIHNjcmF0Y2ggZmlsZSBpbnNpZGUgdGhlIHJlcG87IGRlbGV0ZSBpdCBvciBtb3ZlIGl0IHRvIC90bXAiKQpwcmludCgiY2hhbmdlZCBmaWxlczoiLCAiLCAiLmpvaW4oY2hhbmdlZCkgaWYgY2hhbmdlZCBlbHNlICIobm9uZSkiKQpmb3IgeCBpbiBwcm9ibGVtczoKICAgIHByaW50KHgpCnN0YXQgPSBnaXQoImRpZmYiLCAiLS1zdGF0IiwgIkhFQUQiKQpwcmludChzdGF0LnN0cmlwKCkuc3BsaXRsaW5lcygpWy0xXSBpZiBzdGF0LnN0cmlwKCkgZWxzZSAibm8gZGlmZiB2cyBIRUFEIikKZGlmZiA9IGdpdCgiZGlmZiIsICItVTIiLCAiSEVBRCIpCmxpbmVzID0gZGlmZi5zcGxpdGxpbmVzKCkKY2FwID0gNDAwIGlmIGZ1bGwgZWxzZSAxMjAKcHJpbnQoIlxuIi5qb2luKGxpbmVzWzpjYXBdKSkKaWYgbGVuKGxpbmVzKSA+IGNhcDoKICAgIHByaW50KGYiLi4uIHtsZW4obGluZXMpIC0gY2FwfSBtb3JlIGRpZmYgbGluZXMgKC0tZnVsbCB0byBzZWUgYWxsKSIpCmNsYWltX2Jhbm5lcigpCg==", "skills/toolkit/scripts/coach_cfg.json": "eyJub19lZGl0X3MiOiA5MCwgIm5vX2VkaXRfY2FsbHMiOiA4LCAiY2xhaW1fc3RvcCI6IGZhbHNlLCAiZGVhZGxpbmVfcyI6IDE2MH0K", "skills/toolkit/scripts/def.py": "IiIiU2hvdyB0aGUgc291cmNlIG9mIGRlZmluaXRpb25zIChmdW5jdGlvbnMsIGNsYXNzZXMsIG1ldGhvZHMsIG1vZHVsZSBjb25zdGFudHMpIHdpdGggbGluZSBudW1iZXJzLgoKcHl0aG9uMyAuZzRhL2RlZi5weSBOQU1FIFtOQU1FIC4uLl0gWy0tdGVzdHNdIFstLW1heC1saW5lcyBOXQpOQU1FIGZvcm1zOiBmdW5jLCBDbGFzcywgQ2xhc3MubWV0aG9kLCBwa2cubW9kdWxlLmZ1bmMsIHBrZy5tb2R1bGUuQ2xhc3MubWV0aG9kLCBDT05TVEFOVAoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhc3QKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IHJlCmltcG9ydCBzeXMKCnN5cy5wYXRoLmluc2VydCgwLCBzdHIocGF0aGxpYi5QYXRoKF9fZmlsZV9fKS5yZXNvbHZlKCkucGFyZW50KSkKZnJvbSBfY29tbW9uIGltcG9ydCBjbGFpbV9iYW5uZXIsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCmFwID0gYXJncGFyc2UuQXJndW1lbnRQYXJzZXIoKQphcC5hZGRfYXJndW1lbnQoIm5hbWVzIiwgbmFyZ3M9IisiKQphcC5hZGRfYXJndW1lbnQoIi0tdGVzdHMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi0tbWF4LWxpbmVzIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MTIwKQphID0gYXAucGFyc2VfYXJncygpCnJvb3QgPSByZXBvX3Jvb3QoKQoKCmRlZiBkZWZzX2luKHRyZWUpOgogICAgIiIiWWllbGQgKHF1YWxuYW1lLCBub2RlLCBraW5kKSBmb3IgZGVmczsgYXNzaWdubWVudHMgYXQgbW9kdWxlL2NsYXNzIGxldmVsIGFzIGNvbnN0YW50cy4iIiIKICAgIHN0YWNrID0gWyh0cmVlLCAiIildCiAgICB3aGlsZSBzdGFjazoKICAgICAgICBub2RlLCBwcmVmaXggPSBzdGFjay5wb3AoKQogICAgICAgIGZvciBjaCBpbiBhc3QuaXRlcl9jaGlsZF9ub2Rlcyhub2RlKToKICAgICAgICAgICAgaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgcSA9IGYie3ByZWZpeH17Y2gubmFtZX0iCiAgICAgICAgICAgICAgICB5aWVsZCBxLCBjaCwgImNsYXNzIiBpZiBpc2luc3RhbmNlKGNoLCBhc3QuQ2xhc3NEZWYpIGVsc2UgImRlZiIKICAgICAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZikgb3IgcHJlZml4ID09ICIiOgogICAgICAgICAgICAgICAgICAgIHN0YWNrLmFwcGVuZCgoY2gsIHEgKyAiLiIpKQogICAgICAgICAgICBlbGlmIGlzaW5zdGFuY2UoY2gsIChhc3QuQXNzaWduLCBhc3QuQW5uQXNzaWduKSkgYW5kIGlzaW5zdGFuY2Uobm9kZSwgKGFzdC5Nb2R1bGUsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgdGFyZ2V0cyA9IGNoLnRhcmdldHMgaWYgaXNpbnN0YW5jZShjaCwgYXN0LkFzc2lnbikgZWxzZSBbY2gudGFyZ2V0XQogICAgICAgICAgICAgICAgZm9yIHQgaW4gdGFyZ2V0czoKICAgICAgICAgICAgICAgICAgICBpZiBpc2luc3RhbmNlKHQsIGFzdC5OYW1lKToKICAgICAgICAgICAgICAgICAgICAgICAgeWllbGQgZiJ7cHJlZml4fXt0LmlkfSIsIGNoLCAiYXNzaWduIgoKCmRlZiBtb2R1bGVfb2YoZnA6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgciA9IHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKS53aXRoX3N1ZmZpeCgiIikKICAgIHBhcnRzID0gbGlzdChyLnBhcnRzKQogICAgaWYgcGFydHMgYW5kIHBhcnRzWzBdID09ICJzcmMiOgogICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICBpZiBwYXJ0cyBhbmQgcGFydHNbLTFdID09ICJfX2luaXRfXyI6CiAgICAgICAgcGFydHMgPSBwYXJ0c1s6LTFdCiAgICByZXR1cm4gIi4iLmpvaW4ocGFydHMpCgoKdG90YWxfcHJpbnRlZCA9IDAKZm9yIG5hbWUgaW4gYS5uYW1lczoKICAgIGxhc3QgPSBuYW1lLnNwbGl0KCIuIilbLTFdCiAgICByeCA9IHJlLmNvbXBpbGUocmYiKGRlZnxjbGFzcylccyt7cmUuZXNjYXBlKGxhc3QpfVxifF5ccyp7cmUuZXNjYXBlKGxhc3QpfVxzKls6PV0iLCByZS5NKQogICAgbWF0Y2hlcyA9IFtdCiAgICBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMpOgogICAgICAgIHNyYyA9IHJlYWQoZnApCiAgICAgICAgaWYgbm90IHJ4LnNlYXJjaChzcmMpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRyeToKICAgICAgICAgICAgdHJlZSA9IGFzdC5wYXJzZShzcmMpCiAgICAgICAgZXhjZXB0IFN5bnRheEVycm9yOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIG1vZCA9IG1vZHVsZV9vZihmcCkKICAgICAgICBmb3IgcSwgbm9kZSwga2luZCBpbiBkZWZzX2luKHRyZWUpOgogICAgICAgICAgICBmdWxsID0gZiJ7bW9kfS57cX0iIGlmIG1vZCBlbHNlIHEKICAgICAgICAgICAgaWYgcSA9PSBuYW1lIG9yIGZ1bGwgPT0gbmFtZSBvciBmdWxsLmVuZHN3aXRoKCIuIiArIG5hbWUpIG9yIChxLnNwbGl0KCIuIilbLTFdID09IG5hbWUpOgogICAgICAgICAgICAgICAgbWF0Y2hlcy5hcHBlbmQoKGZwLCBub2RlLCBraW5kLCBxLCBzcmMpKQogICAgaWYgbm90IG1hdGNoZXM6CiAgICAgICAgcHJpbnQoZiI9PSB7bmFtZX06IG5vIGRlZmluaXRpb24gZm91bmQiICsgKCIiIGlmIGEudGVzdHMgZWxzZSAiIG91dHNpZGUgdGVzdHMgKHRyeSAtLXRlc3RzKSIpKQogICAgICAgIGNvbnRpbnVlCiAgICBleGFjdCA9IFttIGZvciBtIGluIG1hdGNoZXMgaWYgbVszXSA9PSBuYW1lIG9yIG1bM10uZW5kc3dpdGgoIi4iICsgbmFtZSldCiAgICBtYXRjaGVzID0gZXhhY3Qgb3IgbWF0Y2hlcwogICAgaWYgbGVuKG1hdGNoZXMpID4gNjoKICAgICAgICBwcmludChmIj09IHtuYW1lfToge2xlbihtYXRjaGVzKX0gZGVmaW5pdGlvbnM7IGxvY2F0aW9uczoiKQogICAgICAgIGZvciBmcCwgbm9kZSwga2luZCwgcSwgXyBpbiBtYXRjaGVzWzozMF06CiAgICAgICAgICAgIHByaW50KGYiICB7cmVsKGZwLCByb290KX06e25vZGUubGluZW5vfSB7a2luZH0ge3F9IikKICAgICAgICBjb250aW51ZQogICAgZm9yIGZwLCBub2RlLCBraW5kLCBxLCBzcmMgaW4gbWF0Y2hlczoKICAgICAgICBsaW5lcyA9IHNyYy5zcGxpdGxpbmVzKCkKICAgICAgICBzdGFydCA9IG1pbihbbm9kZS5saW5lbm9dICsgW2QubGluZW5vIGZvciBkIGluIGdldGF0dHIobm9kZSwgImRlY29yYXRvcl9saXN0IiwgW10pXSkKICAgICAgICBlbmQgPSBnZXRhdHRyKG5vZGUsICJlbmRfbGluZW5vIiwgbm9kZS5saW5lbm8pIG9yIG5vZGUubGluZW5vCiAgICAgICAgbiA9IGVuZCAtIHN0YXJ0ICsgMQogICAgICAgIHByaW50KGYiPT0ge3JlbChmcCwgcm9vdCl9OntzdGFydH0te2VuZH0ge2tpbmR9IHtxfSAoe259IGxpbmVzKSIpCiAgICAgICAgYnVkZ2V0ID0gYS5tYXhfbGluZXMgaWYgbGVuKG1hdGNoZXMpID09IDEgZWxzZSBtYXgoNDAsIGEubWF4X2xpbmVzIC8vIGxlbihtYXRjaGVzKSkKICAgICAgICBmb3IgaSBpbiByYW5nZShzdGFydCAtIDEsIG1pbihlbmQsIHN0YXJ0IC0gMSArIGJ1ZGdldCkpOgogICAgICAgICAgICBwcmludChmIntpICsgMTo+NX0gIHtsaW5lc1tpXX0iKQogICAgICAgIGlmIG4gPiBidWRnZXQ6CiAgICAgICAgICAgIHByaW50KGYiICAuLi4ge24gLSBidWRnZXR9IG1vcmUgbGluZXMgKHJlYWRfZmlsZSB7cmVsKGZwLCByb290KX0ge3N0YXJ0ICsgYnVkZ2V0fSB7ZW5kfSkiKQogICAgICAgIHRvdGFsX3ByaW50ZWQgKz0gbWluKG4sIGJ1ZGdldCkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/ed.py": "IiIiRWRpdCBhIGZpbGUgd2l0aCBTRUFSQ0gvUkVQTEFDRSBibG9ja3MgcmVhZCBmcm9tIHN0ZGluICh1c2UgYSBxdW90ZWQgaGVyZWRvYyksIG9yIHJlcGxhY2UgYSBsaW5lIHJhbmdlLgoKICBweXRob24zIC5nNGEvZWQucHkgRklMRSA8PCdFT0YnCiAgPDw8PDw8PCBTRUFSQ0gKICBleGFjdCBvbGQgbGluZXMgKGNvcHkgdGhlbSBmcm9tIGRlZi5weSAvIHJlYWQgb3V0cHV0LCB3aXRob3V0IGxpbmUtbnVtYmVyIHByZWZpeGVzKQogID09PT09PT0KICBuZXcgbGluZXMKICA+Pj4+Pj4+IFJFUExBQ0UKICBFT0YKCiAgcHl0aG9uMyAuZzRhL2VkLnB5IEZJTEUgLS1saW5lcyAxMjAtMTM1IDw8J0VPRicgICAgICByZXBsYWNlIGxpbmVzIDEyMC4uMTM1IChpbmNsdXNpdmUpIHdpdGggc3RkaW4KICBweXRob24zIC5nNGEvZWQucHkgRklMRSAtLW5ldyA8PCdFT0YnICAgICAgICAgICAgICAgIGNyZWF0ZSBhIE5FVyBmaWxlIHdpdGggc3RkaW4gYXMgY29udGVudAoKU2V2ZXJhbCBibG9ja3MgbWF5IGZvbGxvdyBlYWNoIG90aGVyLiBTRUFSQ0ggbXVzdCBtYXRjaCBleGFjdGx5IG9uZSBwbGFjZTsgaXQgaXMgbWF0Y2hlZCBleGFjdGx5LCB0aGVuIGlnbm9yaW5nCnRyYWlsaW5nIHdoaXRlc3BhY2UsIHRoZW4gaWdub3JpbmcgYSB1bmlmb3JtIGluZGVudGF0aW9uIHNoaWZ0ICh0aGUgcmVwbGFjZW1lbnQgaXMgcmUtaW5kZW50ZWQgdGhlIHNhbWUgd2F5KS4KVGhlIGZpbGUgaXMgd3JpdHRlbiBvbmx5IGlmIGV2ZXJ5IGJsb2NrIGFwcGxpZXMgYW5kIChmb3IgLnB5IGZpbGVzKSB0aGUgcmVzdWx0IHN0aWxsIGNvbXBpbGVzLgoiIiIKaW1wb3J0IGRpZmZsaWIKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IHJlCmltcG9ydCBzeXMKClBSRUZJWCA9IHJlLmNvbXBpbGUociJeXHMqXGQrKD86ICB8XHwgP3xcdCkiKQpCTE9DSyA9IHJlLmNvbXBpbGUociJePHs1LDl9IFNFQVJDSFteXG5dKlxuKC4qPylePXs1LDl9WyBcdF0qXG4oLio/KV4+ezUsOX0gUkVQTEFDRVteXG5dKiQiLCByZS5TIHwgcmUuTSkKCgpkZWYgZGllKG1zZzogc3RyKSAtPiBOb25lOgogICAgcHJpbnQobXNnKQogICAgc3lzLmV4aXQoMSkKCgpkZWYgaW5kZW50X29mKGxpbmU6IHN0cikgLT4gc3RyOgogICAgcmV0dXJuIGxpbmVbOiBsZW4obGluZSkgLSBsZW4obGluZS5sc3RyaXAoKSldCgoKZGVmIGZpbmQobGluZXM6IGxpc3Rbc3RyXSwgc2VhcmNoOiBsaXN0W3N0cl0pIC0+IHR1cGxlW2xpc3RbaW50XSwgc3RyLCBzdHJdOgogICAgIiIiUmV0dXJuIChzdGFydCBpbmRpY2VzLCBtb2RlLCBpbmRlbnQgZGVsdGEpLiBNb2RlczogZXhhY3QsIHJzdHJpcCwgaW5kZW50LiIiIgogICAgbiA9IGxlbihzZWFyY2gpCiAgICBpZiBuID09IDA6CiAgICAgICAgcmV0dXJuIFtdLCAiZW1wdHkiLCAiIgogICAgaGl0cyA9IFtpIGZvciBpIGluIHJhbmdlKGxlbihsaW5lcykgLSBuICsgMSkgaWYgbGluZXNbaTppICsgbl0gPT0gc2VhcmNoXQogICAgaWYgaGl0czoKICAgICAgICByZXR1cm4gaGl0cywgImV4YWN0IiwgIiIKICAgIHJzID0gW3MucnN0cmlwKCkgZm9yIHMgaW4gc2VhcmNoXQogICAgbHIgPSBbcy5yc3RyaXAoKSBmb3IgcyBpbiBsaW5lc10KICAgIGhpdHMgPSBbaSBmb3IgaSBpbiByYW5nZShsZW4obGluZXMpIC0gbiArIDEpIGlmIGxyW2k6aSArIG5dID09IHJzXQogICAgaWYgaGl0czoKICAgICAgICByZXR1cm4gaGl0cywgInJzdHJpcCIsICIiCiAgICBmaXJzdCA9IG5leHQoKHMgZm9yIHMgaW4gc2VhcmNoIGlmIHMuc3RyaXAoKSksIE5vbmUpCiAgICBpZiBmaXJzdCBpcyBOb25lOgogICAgICAgIHJldHVybiBbXSwgIm5vbmUiLCAiIgogICAgaGl0cywgZGVsdGEgPSBbXSwgTm9uZQogICAgZm9yIGkgaW4gcmFuZ2UobGVuKGxpbmVzKSAtIG4gKyAxKToKICAgICAgICBjYW5kID0gbHJbaTppICsgbl0KICAgICAgICBhbmNob3IgPSBuZXh0KChjIGZvciBjLCBzIGluIHppcChjYW5kLCBycykgaWYgcy5zdHJpcCgpKSwgTm9uZSkKICAgICAgICBpZiBhbmNob3IgaXMgTm9uZSBvciBhbmNob3Iuc3RyaXAoKSAhPSBmaXJzdC5zdHJpcCgpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGRfaGF2ZSwgZF93YW50ID0gaW5kZW50X29mKGFuY2hvciksIGluZGVudF9vZihmaXJzdCkKICAgICAgICBvayA9IFRydWUKICAgICAgICBmb3IgYywgcyBpbiB6aXAoY2FuZCwgcnMpOgogICAgICAgICAgICBpZiBub3Qgcy5zdHJpcCgpOgogICAgICAgICAgICAgICAgaWYgYy5zdHJpcCgpOgogICAgICAgICAgICAgICAgICAgIG9rID0gRmFsc2UKICAgICAgICAgICAgICAgICAgICBicmVhawogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgaWYgZF9oYXZlLnN0YXJ0c3dpdGgoZF93YW50KToKICAgICAgICAgICAgICAgIHdhbnQgPSBkX2hhdmVbbGVuKGRfd2FudCk6XSArIHMKICAgICAgICAgICAgZWxpZiBkX3dhbnQuc3RhcnRzd2l0aChkX2hhdmUpOgogICAgICAgICAgICAgICAgd2FudCA9IHNbbGVuKGRfd2FudCkgLSBsZW4oZF9oYXZlKTpdIGlmIHMuc3RhcnRzd2l0aChkX3dhbnRbOiBsZW4oZF93YW50KSAtIGxlbihkX2hhdmUpXSkgZWxzZSBOb25lCiAgICAgICAgICAgIGVsc2U6CiAgICAgICAgICAgICAgICB3YW50ID0gTm9uZQogICAgICAgICAgICBpZiB3YW50IGlzIE5vbmUgb3IgYyAhPSB3YW50OgogICAgICAgICAgICAgICAgb2sgPSBGYWxzZQogICAgICAgICAgICAgICAgYnJlYWsKICAgICAgICBpZiBvazoKICAgICAgICAgICAgaGl0cy5hcHBlbmQoaSkKICAgICAgICAgICAgZGVsdGEgPSAoZF93YW50LCBkX2hhdmUpCiAgICBpZiBoaXRzOgogICAgICAgIHJldHVybiBoaXRzLCAiaW5kZW50IiwgcmVwcihkZWx0YSkKICAgIHJldHVybiBbXSwgIm5vbmUiLCAiIgoKCmRlZiByZWluZGVudChyZXBsOiBsaXN0W3N0cl0sIGRlbHRhOiBzdHIpIC0+IGxpc3Rbc3RyXToKICAgIGRfd2FudCwgZF9oYXZlID0gZXZhbChkZWx0YSkgICMgbm9xYTogUzMwNyAob3VyIG93biByZXByIG9mIHR3byBzdHJpbmdzKQogICAgb3V0ID0gW10KICAgIGZvciBzIGluIHJlcGw6CiAgICAgICAgaWYgbm90IHMuc3RyaXAoKToKICAgICAgICAgICAgb3V0LmFwcGVuZChzKQogICAgICAgIGVsaWYgcy5zdGFydHN3aXRoKGRfd2FudCk6CiAgICAgICAgICAgIG91dC5hcHBlbmQoZF9oYXZlICsgc1tsZW4oZF93YW50KTpdKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIG91dC5hcHBlbmQoZF9oYXZlICsgcy5sc3RyaXAoKSBpZiBub3QgZF93YW50IGVsc2UgcykKICAgIHJldHVybiBvdXQKCgpkZWYgbmVhcihsaW5lczogbGlzdFtzdHJdLCBzZWFyY2g6IGxpc3Rbc3RyXSkgLT4gc3RyOgogICAgbiA9IG1heCgxLCBsZW4oc2VhcmNoKSkKICAgIGtleSA9ICJcbiIuam9pbihzLnN0cmlwKCkgZm9yIHMgaW4gc2VhcmNoKQogICAgc2NvcmVkID0gW10KICAgIGZvciBpIGluIHJhbmdlKDAsIG1heCgxLCBsZW4obGluZXMpIC0gbiArIDEpKToKICAgICAgICB3aW4gPSAiXG4iLmpvaW4ocy5zdHJpcCgpIGZvciBzIGluIGxpbmVzW2k6aSArIG5dKQogICAgICAgIHNjb3JlZC5hcHBlbmQoKGRpZmZsaWIuU2VxdWVuY2VNYXRjaGVyKE5vbmUsIGtleSwgd2luKS5xdWlja19yYXRpbygpLCBpKSkKICAgIHNjb3JlZC5zb3J0KHJldmVyc2U9VHJ1ZSkKICAgIGJlc3QgPSBbXQogICAgZm9yIF8sIGkgaW4gc2NvcmVkWzo0MF06CiAgICAgICAgd2luID0gIlxuIi5qb2luKHMuc3RyaXAoKSBmb3IgcyBpbiBsaW5lc1tpOmkgKyBuXSkKICAgICAgICBiZXN0LmFwcGVuZCgoZGlmZmxpYi5TZXF1ZW5jZU1hdGNoZXIoTm9uZSwga2V5LCB3aW4pLnJhdGlvKCksIGkpKQogICAgYmVzdC5zb3J0KHJldmVyc2U9VHJ1ZSkKICAgIG91dCwgdXNlZCA9IFtdLCBbXQogICAgZm9yIHIsIGkgaW4gYmVzdDoKICAgICAgICBpZiBhbnkoYWJzKGkgLSB1KSA8IG4gZm9yIHUgaW4gdXNlZCk6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgdXNlZC5hcHBlbmQoaSkKICAgICAgICBvdXQuYXBwZW5kKGYiLS0tIGNsb3Nlc3QgbWF0Y2ggKHtyOi4wJX0pIGF0IGxpbmVzIHtpICsgMX0te2kgKyBufToiKQogICAgICAgIG91dCArPSBbZiJ7ayArIDE6NWR9fCB7bGluZXNba119IiBmb3IgayBpbiByYW5nZShpLCBtaW4obGVuKGxpbmVzKSwgaSArIG4pKV0KICAgICAgICBpZiBsZW4odXNlZCkgPT0gMjoKICAgICAgICAgICAgYnJlYWsKICAgIHJldHVybiAiXG4iLmpvaW4ob3V0KQoKCmRlZiBjaGVja19weShwYXRoOiBwYXRobGliLlBhdGgsIHRleHQ6IHN0cikgLT4gc3RyOgogICAgaWYgcGF0aC5zdWZmaXggIT0gIi5weSI6CiAgICAgICAgcmV0dXJuICIiCiAgICB0cnk6CiAgICAgICAgY29tcGlsZSh0ZXh0LCBzdHIocGF0aCksICJleGVjIikKICAgIGV4Y2VwdCBTeW50YXhFcnJvciBhcyBlOgogICAgICAgIGxzID0gdGV4dC5zcGxpdGxpbmVzKCkKICAgICAgICBsbiA9IGUubGluZW5vIG9yIDEKICAgICAgICBjdHggPSAiXG4iLmpvaW4oZiJ7azo1ZH18IHtsc1trIC0gMV19IiBmb3IgayBpbiByYW5nZShtYXgoMSwgbG4gLSAzKSwgbWluKGxlbihscyksIGxuICsgMikgKyAxKSkKICAgICAgICByZXR1cm4gZiJTeW50YXhFcnJvcjoge2UubXNnfSAobGluZSB7bG59KTsgZmlsZSBOT1QgY2hhbmdlZC4gQ29udGV4dCBhZnRlciB5b3VyIGVkaXQ6XG57Y3R4fSIKICAgIHJldHVybiAiIgoKCmRlZiBtYWluKCkgLT4gTm9uZToKICAgIGFyZ3MgPSBzeXMuYXJndlsxOl0KICAgIGlmIG5vdCBhcmdzIG9yIGFyZ3NbMF0gaW4gKCItaCIsICItLWhlbHAiKToKICAgICAgICBkaWUoX19kb2NfXykKICAgIHBhdGggPSBwYXRobGliLlBhdGgoYXJnc1swXSkKICAgIGRhdGEgPSBzeXMuc3RkaW4ucmVhZCgpCiAgICBpZiAiLS1uZXciIGluIGFyZ3M6CiAgICAgICAgaWYgcGF0aC5leGlzdHMoKToKICAgICAgICAgICAgZGllKGYie3BhdGh9IGFscmVhZHkgZXhpc3RzOyB1c2UgU0VBUkNIL1JFUExBQ0UgYmxvY2tzIG9yIC0tbGluZXMgdG8gY2hhbmdlIGl0IikKICAgICAgICBlcnIgPSBjaGVja19weShwYXRoLCBkYXRhKQogICAgICAgIGlmIGVycjoKICAgICAgICAgICAgZGllKGVycikKICAgICAgICBwYXRoLnBhcmVudC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCiAgICAgICAgcGF0aC53cml0ZV90ZXh0KGRhdGEgaWYgZGF0YS5lbmRzd2l0aCgiXG4iKSBlbHNlIGRhdGEgKyAiXG4iKQogICAgICAgIHByaW50KGYiT0s6IGNyZWF0ZWQge3BhdGh9ICh7bGVuKGRhdGEuc3BsaXRsaW5lcygpKX0gbGluZXMpIikKICAgICAgICByZXR1cm4KICAgIGlmIG5vdCBwYXRoLmlzX2ZpbGUoKToKICAgICAgICBkaWUoZiJubyBzdWNoIGZpbGU6IHtwYXRofSIpCiAgICBvbGRfdGV4dCA9IHBhdGgucmVhZF90ZXh0KCkKICAgIHRyYWlsaW5nX25sID0gb2xkX3RleHQuZW5kc3dpdGgoIlxuIikKICAgIGxpbmVzID0gb2xkX3RleHQuc3BsaXRsaW5lcygpCiAgICBpZiAiLS1saW5lcyIgaW4gYXJnczoKICAgICAgICBzcGVjID0gYXJnc1thcmdzLmluZGV4KCItLWxpbmVzIikgKyAxXSBpZiBhcmdzLmluZGV4KCItLWxpbmVzIikgKyAxIDwgbGVuKGFyZ3MpIGVsc2UgIiIKICAgICAgICBtID0gcmUuZnVsbG1hdGNoKHIiKFxkKykoPzotKFxkKykpPyIsIHNwZWMpCiAgICAgICAgaWYgbm90IG06CiAgICAgICAgICAgIGRpZSgiLS1saW5lcyBuZWVkcyBBLUIsIGUuZy4gLS1saW5lcyAxMjAtMTM1IikKICAgICAgICBhLCBiID0gaW50KG0uZ3JvdXAoMSkpLCBpbnQobS5ncm91cCgyKSBvciBtLmdyb3VwKDEpKQogICAgICAgIGlmIG5vdCAoMSA8PSBhIDw9IGIgPD0gbGVuKGxpbmVzKSk6CiAgICAgICAgICAgIGRpZShmImxpbmUgcmFuZ2Uge2F9LXtifSBvdXRzaWRlIDEte2xlbihsaW5lcyl9IikKICAgICAgICBuZXdfbGluZXMgPSBsaW5lc1s6IGEgLSAxXSArIGRhdGEucnN0cmlwKCJcbiIpLnNwbGl0KCJcbiIpICsgbGluZXNbYjpdCiAgICAgICAgYXBwbGllZCA9IFtmImxpbmVzIHthfS17Yn0iXQogICAgZWxzZToKICAgICAgICBibG9ja3MgPSBCTE9DSy5maW5kYWxsKGRhdGEpCiAgICAgICAgaWYgbm90IGJsb2NrczoKICAgICAgICAgICAgZGllKCJubyBTRUFSQ0gvUkVQTEFDRSBibG9jayBmb3VuZC4gRm9ybWF0OlxuPDw8PDw8PCBTRUFSQ0hcbm9sZCBsaW5lc1xuPT09PT09PVxubmV3IGxpbmVzXG4+Pj4+Pj4+IFJFUExBQ0UiKQogICAgICAgIG5ld19saW5lcywgYXBwbGllZCA9IGxpbmVzLCBbXQogICAgICAgIGZvciBrLCAocywgcikgaW4gZW51bWVyYXRlKGJsb2NrcywgMSk6CiAgICAgICAgICAgIHNlYXJjaCA9IHMucnN0cmlwKCJcbiIpLnNwbGl0KCJcbiIpIGlmIHMuc3RyaXAoIlxuIikgZWxzZSBbXQogICAgICAgICAgICByZXBsID0gci5yc3RyaXAoIlxuIikuc3BsaXQoIlxuIikgaWYgci5zdHJpcCgiXG4iKSBlbHNlIFtdCiAgICAgICAgICAgIGhpdHMsIG1vZGUsIGRlbHRhID0gZmluZChuZXdfbGluZXMsIHNlYXJjaCkKICAgICAgICAgICAgaWYgbm90IGhpdHMgYW5kIHNlYXJjaCBhbmQgYWxsKFBSRUZJWC5tYXRjaCh4KSBmb3IgeCBpbiBzZWFyY2ggaWYgeC5zdHJpcCgpKToKICAgICAgICAgICAgICAgIHNlYXJjaCA9IFtQUkVGSVguc3ViKCIiLCB4LCBjb3VudD0xKSBmb3IgeCBpbiBzZWFyY2hdICAgIyBwYXN0ZWQgbGluZS1udW1iZXIgcHJlZml4ZXMKICAgICAgICAgICAgICAgIGlmIHJlcGwgYW5kIGFsbChQUkVGSVgubWF0Y2goeCkgZm9yIHggaW4gcmVwbCBpZiB4LnN0cmlwKCkpOgogICAgICAgICAgICAgICAgICAgIHJlcGwgPSBbUFJFRklYLnN1YigiIiwgeCwgY291bnQ9MSkgZm9yIHggaW4gcmVwbF0KICAgICAgICAgICAgICAgIGhpdHMsIG1vZGUsIGRlbHRhID0gZmluZChuZXdfbGluZXMsIHNlYXJjaCkKICAgICAgICAgICAgICAgIG1vZGUgPSBtb2RlIGlmIG5vdCBoaXRzIGVsc2UgbW9kZSArICIsIGxpbmUtbnVtYmVyIHByZWZpeGVzIHJlbW92ZWQiCiAgICAgICAgICAgIGlmIG1vZGUgPT0gImVtcHR5IjoKICAgICAgICAgICAgICAgIGRpZShmImJsb2NrIHtrfTogU0VBUkNIIGlzIGVtcHR5IikKICAgICAgICAgICAgaWYgbm90IGhpdHM6CiAgICAgICAgICAgICAgICBkaWUoZiJibG9jayB7a306IFNFQVJDSCB0ZXh0IG5vdCBmb3VuZCBpbiB7cGF0aH07IGZpbGUgTk9UIGNoYW5nZWQuXG4iICsgbmVhcihuZXdfbGluZXMsIHNlYXJjaCkpCiAgICAgICAgICAgIGlmIGxlbihoaXRzKSA+IDE6CiAgICAgICAgICAgICAgICBkaWUoZiJibG9jayB7a306IFNFQVJDSCBtYXRjaGVzIHtsZW4oaGl0cyl9IHBsYWNlcyAobGluZXMgeycsICcuam9pbihzdHIoaCArIDEpIGZvciBoIGluIGhpdHNbOjhdKX0pOyAiCiAgICAgICAgICAgICAgICAgICAgImFkZCBzdXJyb3VuZGluZyBsaW5lcyB0byBtYWtlIGl0IHVuaXF1ZS4gRmlsZSBOT1QgY2hhbmdlZC4iKQogICAgICAgICAgICBpID0gaGl0c1swXQogICAgICAgICAgICBpZiBtb2RlLnN0YXJ0c3dpdGgoImluZGVudCIpOgogICAgICAgICAgICAgICAgcmVwbCA9IHJlaW5kZW50KHJlcGwsIGRlbHRhKQogICAgICAgICAgICBuZXdfbGluZXMgPSBuZXdfbGluZXNbOmldICsgcmVwbCArIG5ld19saW5lc1tpICsgbGVuKHNlYXJjaCk6XQogICAgICAgICAgICBhcHBsaWVkLmFwcGVuZChmImJsb2NrIHtrfSBhdCBsaW5lIHtpICsgMX0iICsgKCIiIGlmIG1vZGUgPT0gImV4YWN0IiBlbHNlIGYiICh7bW9kZX0gbWF0Y2gpIikpCiAgICBuZXdfdGV4dCA9ICJcbiIuam9pbihuZXdfbGluZXMpICsgKCJcbiIgaWYgdHJhaWxpbmdfbmwgb3Igbm90IG5ld19saW5lcyBlbHNlICIiKQogICAgZXJyID0gY2hlY2tfcHkocGF0aCwgbmV3X3RleHQpCiAgICBpZiBlcnI6CiAgICAgICAgZGllKGVycikKICAgIGlmIG5ld190ZXh0ID09IG9sZF90ZXh0OgogICAgICAgIGRpZSgidGhlIGVkaXQgY2hhbmdlcyBub3RoaW5nIChSRVBMQUNFIGVxdWFscyBTRUFSQ0gpIikKICAgIHBhdGgud3JpdGVfdGV4dChuZXdfdGV4dCkKICAgIGRpZmYgPSBsaXN0KGRpZmZsaWIudW5pZmllZF9kaWZmKG9sZF90ZXh0LnNwbGl0bGluZXMoKSwgbmV3X3RleHQuc3BsaXRsaW5lcygpLCBzdHIocGF0aCksIHN0cihwYXRoKSwgbj0xLCBsaW5ldGVybT0iIikpCiAgICBwcmludChmIk9LOiB7JzsgJy5qb2luKGFwcGxpZWQpfSIpCiAgICBwcmludCgiXG4iLmpvaW4oZGlmZlsyOjYyXSkgKyAoIlxuLi4uIChkaWZmIHRydW5jYXRlZCkiIGlmIGxlbihkaWZmKSA+IDYyIGVsc2UgIiIpKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBtYWluKCkK", "skills/toolkit/scripts/install.py": "IiIiSW5zdGFsbCB0aGUgZzRhIGhlbHBlciBjb21tYW5kcyBpbnRvIDx3b3Jrc3BhY2U+Ly5nNGEgKGdpdC1leGNsdWRlZCkgYW5kIHByaW50IGEgc2hvcnQgb3JpZW50YXRpb24uCgpVc2FnZSAodmlhIHJ1bl9za2lsbF9zY3JpcHQpOiBhcmdzID0gb3B0aW9uYWwga2V5d29yZHMgdG8gc2VhcmNoIGZvciByaWdodCBhd2F5LCBlLmcuIFsicGFyc2Vfc2l6ZSIsICJLQiJdLgpXb3JrcyBpbiBib3RoIHRoZSBEb2NrZXIgc2FuZGJveCAoL3dvcmtzcGFjZSkgYW5kIHRoZSBzdWJwcm9jZXNzIHNhbmRib3ggKHJlYWwgcGF0aCBkaWZmZXJzKS4KIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgoKZGVmIGZpbmRfd29ya3NwYWNlKCkgLT4gcGF0aGxpYi5QYXRoOgogICAgZm9yIGEgaW4gZ2V0YXR0cihzeXMsICJvcmlnX2FyZ3YiLCBbXSlbMTpdOgogICAgICAgIGlmIGEuZW5kc3dpdGgoIi5weSIpIGFuZCAiLmFka19leGVjXyIgaW4gYToKICAgICAgICAgICAgcCA9IHBhdGhsaWIuUGF0aChhKS5yZXNvbHZlKCkucGFyZW50CiAgICAgICAgICAgIGlmIChwIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgICAgIHJldHVybiBwCiAgICBmb3IgY2FuZCBpbiAob3MuZW52aXJvbi5nZXQoIlBXRCIsICIiKSwgIi93b3Jrc3BhY2UiKToKICAgICAgICBpZiBjYW5kIGFuZCAocGF0aGxpYi5QYXRoKGNhbmQpIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgcmV0dXJuIHBhdGhsaWIuUGF0aChjYW5kKQogICAgcmFpc2UgU3lzdGVtRXhpdCgid29ya3NwYWNlIG5vdCBmb3VuZCIpCgoKV1MgPSBmaW5kX3dvcmtzcGFjZSgpCkhFUkUgPSBwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQKREVTVCA9IFdTIC8gIi5nNGEiCkRFU1QubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKZm9yIG5hbWUgaW4gKCJzLnB5IiwgImRlZi5weSIsICJvdXRsaW5lLnB5IiwgInQucHkiLCAicnQucHkiLCAiY2hrLnB5IiwgImVkLnB5IiwgInBrLnB5IiwgInB5LnB5IiwgIl9jb21tb24ucHkiLAogICAgICAgICAgICAgImNvYWNoX2NmZy5qc29uIik6CiAgICBzcmMgPSBIRVJFIC8gbmFtZQogICAgaWYgc3JjLmV4aXN0cygpOgogICAgICAgIHNodXRpbC5jb3B5ZmlsZShzcmMsIERFU1QgLyBuYW1lKQppbXBvcnQganNvbiBhcyBfanNvbiwgdGltZSBhcyBfdGltZSAgIyBub3FhOiBFNDAxCihERVNUIC8gInN0YXRlLmpzb24iKS53cml0ZV90ZXh0KF9qc29uLmR1bXBzKHsidDAiOiBfdGltZS50aW1lKCksICJuIjogMCwgImhpc3QiOiBbXX0pKQpleGNsID0gV1MgLyAiLmdpdCIgLyAiaW5mbyIgLyAiZXhjbHVkZSIKZXhjbC5wYXJlbnQubWtkaXIocGFyZW50cz1UcnVlLCBleGlzdF9vaz1UcnVlKQpjdXIgPSBleGNsLnJlYWRfdGV4dCgpIGlmIGV4Y2wuZXhpc3RzKCkgZWxzZSAiIgppZiAiLmc0YS8iIG5vdCBpbiBjdXI6CiAgICBleGNsLndyaXRlX3RleHQoY3VyICsgKCIiIGlmIGN1ci5lbmRzd2l0aCgiXG4iKSBvciBub3QgY3VyIGVsc2UgIlxuIikgKyAiLmc0YS9cbiIpCgojIC0tLS0gb3JpZW50YXRpb246IHBhY2thZ2VzLCB0ZXN0cywgbGF5b3V0ClNLSVAgPSB7Ii5naXQiLCAiLmc0YSIsICJub2RlX21vZHVsZXMiLCAiX19weWNhY2hlX18iLCAiLnRveCIsICIudmVudiIsICJ2ZW52IiwgImJ1aWxkIiwgImRpc3QiLCAic2l0ZSIsICIubXlweV9jYWNoZSJ9CnBrZ3MsIHRlc3RzLCBuX3B5ID0gW10sIFtdLCAwCmZvciByb290LCBkaXJzLCBmaWxlcyBpbiBvcy53YWxrKFdTKToKICAgIGRpcnNbOl0gPSBbZCBmb3IgZCBpbiBkaXJzIGlmIGQgbm90IGluIFNLSVAgYW5kIG5vdCBkLnN0YXJ0c3dpdGgoIi4iKV0KICAgIHJlbCA9IHBhdGhsaWIuUGF0aChyb290KS5yZWxhdGl2ZV90byhXUykKICAgIHB5ZiA9IFtmIGZvciBmIGluIGZpbGVzIGlmIGYuZW5kc3dpdGgoIi5weSIpXQogICAgbl9weSArPSBsZW4ocHlmKQogICAgaWYgIl9faW5pdF9fLnB5IiBpbiBmaWxlcyBhbmQgbGVuKHJlbC5wYXJ0cykgPD0gMiBhbmQgbm90IGFueShwLnN0YXJ0c3dpdGgoInRlc3QiKSBmb3IgcCBpbiByZWwucGFydHMpOgogICAgICAgIGlmIHJlbC5wYXJ0cyBhbmQgKGxlbihyZWwucGFydHMpID09IDEgb3IgcmVsLnBhcnRzWzBdID09ICJzcmMiKToKICAgICAgICAgICAgcGtncy5hcHBlbmQoc3RyKHJlbCkpCiAgICBpZiByZWwucGFydHMgYW5kIHJlbC5wYXJ0c1stMV0gaW4gKCJ0ZXN0cyIsICJ0ZXN0IiwgInRlc3RpbmciKSBhbmQgbGVuKHJlbC5wYXJ0cykgPD0gMzoKICAgICAgICB0ZXN0cy5hcHBlbmQoc3RyKHJlbCkpCnByaW50KGYid29ya3NwYWNlOiB7V1N9IHwgcHl0aG9uIGZpbGVzOiB7bl9weX0iKQpwcmludCgicGFja2FnZXM6IiwgIiwgIi5qb2luKHNvcnRlZChwa2dzKVs6MTJdKSBvciAiKGZsYXQgbGF5b3V0KSIpCnByaW50KCJ0ZXN0IGRpcnM6IiwgIiwgIi5qb2luKHNvcnRlZCh0ZXN0cylbOjhdKSBvciAiKG5vbmUgZm91bmQpIikKcHJpbnQoIiIiaGVscGVycyAocnVuIHdpdGggcnVuX2NvbW1hbmQgZnJvbSAvd29ya3NwYWNlOyBhbGwgb3V0cHV0IGlzIGNvbXBhY3QpOgogIHB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF0gICBzZWFyY2ggY29kZSAoc2tpcHMgdGVzdHMvZG9jcyB1bmxlc3MgLS10ZXN0cy8tLWFsbCkKICBweXRob24zIC5nNGEvZGVmLnB5IE5BTUUgW05BTUUgLi4uXSAgICAgICAgICAgICAgICAgICAgc2hvdyBkZWZpbml0aW9uKHMpIHdpdGggbGluZSBudW1iZXJzIChDbGFzcywgZnVuYywgQ2xhc3MubWV0aG9kLCBDT05TVCkKICBweXRob24zIC5nNGEvb3V0bGluZS5weSBGSUxFICAgICAgICAgICAgICAgICAgICAgICAgICAgY2xhc3Nlcy9mdW5jdGlvbnMgd2l0aCBsaW5lIG51bWJlcnMKICBweXRob24zIC5nNGEvcnQucHkgRklMRV9PUl9NT0RVTEUgICAgICAgICAgICAgICAgICAgICAgbGlrZWx5IHRlc3QgZmlsZXMgZm9yIGEgc291cmNlIGZpbGUKICBweXRob24zIC5nNGEvdC5weSBURVNUX1RBUkdFVCBbLWsgRVhQUl0gICAgICAgICAgICAgICAgcnVuIHB5dGVzdCBvbiBhIHRhcmdldCwgc3VtbWFyaXplZCAobmV2ZXIgcnVuIHRoZSB3aG9sZSBzdWl0ZSkKICBweXRob24zIC5nNGEvY2hrLnB5ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgY29tcGlsZS1jaGVjayBjaGFuZ2VkIGZpbGVzICsgc2hvdyB5b3VyIGRpZmYKICBweXRob24zIC5nNGEvZWQucHkgRklMRSA8PCdFT0YnIC4uLiBFT0YgICAgICAgICAgICAgICAgZWRpdCB3aXRoIFNFQVJDSC9SRVBMQUNFIGJsb2NrcyAoc2VlIC1oKTsgLS1saW5lcyBBLUIsIC0tbmV3IiIiKQpwa19rID0gbmV4dCgoaW50KGEuc3BsaXQoIj0iLCAxKVsxXSkgZm9yIGEgaW4gc3lzLmFyZ3ZbMTpdIGlmIGEuc3RhcnRzd2l0aCgiLS1waz0iKSksIDApCmlmIHBrX2s6CiAgICByID0gc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCBzdHIoREVTVCAvICJway5weSIpLCAic2V0dXAiLCBzdHIocGtfayldLCBjd2Q9V1MsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSkKICAgIHByaW50KChyLnN0ZG91dCArIHIuc3RkZXJyKS5zdHJpcCgpWy01MDA6XSkKa3dzID0gW2EgZm9yIGEgaW4gc3lzLmFyZ3ZbMTpdIGlmIGEuc3RyaXAoKSBhbmQgbm90IGEuc3RhcnRzd2l0aCgiLS1waz0iKV0KaWYga3dzOgogICAgcHJpbnQoIlxuc2VhcmNoOiIsICIgfCAiLmpvaW4oa3dzKSkKICAgIHBhdHRlcm4gPSAifCIuam9pbihyZS5lc2NhcGUoaykgZm9yIGsgaW4ga3dzKQogICAgc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCBzdHIoREVTVCAvICJzLnB5IiksIHBhdHRlcm4sICItbiIsICIyNSJdLCBjd2Q9V1MpCg==", "skills/toolkit/scripts/outline.py": "IiIiT3V0bGluZSBhIFB5dGhvbiBmaWxlOiBjbGFzc2VzLCBmdW5jdGlvbnMgYW5kIG1ldGhvZHMgd2l0aCBsaW5lIHJhbmdlcyBhbmQgc2lnbmF0dXJlcy4KCnB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEUgW0ZJTEUgLi4uXQoiIiIKaW1wb3J0IGFzdAppbXBvcnQgcGF0aGxpYgppbXBvcnQgc3lzCgpmb3IgYXJnIGluIHN5cy5hcmd2WzE6XSBvciBbIi4iXToKICAgIGZwID0gcGF0aGxpYi5QYXRoKGFyZykKICAgIGlmIG5vdCBmcC5pc19maWxlKCk6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogbm90IGEgZmlsZSIpCiAgICAgICAgY29udGludWUKICAgIHNyYyA9IGZwLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiLCBlcnJvcnM9InJlcGxhY2UiKQogICAgdHJ5OgogICAgICAgIHRyZWUgPSBhc3QucGFyc2Uoc3JjKQogICAgZXhjZXB0IFN5bnRheEVycm9yIGFzIGU6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogc3ludGF4IGVycm9yIGxpbmUge2UubGluZW5vfToge2UubXNnfSIpCiAgICAgICAgY29udGludWUKICAgIHByaW50KGYiPT0ge2FyZ30gKHtsZW4oc3JjLnNwbGl0bGluZXMoKSl9IGxpbmVzKSIpCiAgICBvdXQgPSBbXQoKICAgIGRlZiBzaWcoZm4pIC0+IHN0cjoKICAgICAgICB0cnk6CiAgICAgICAgICAgIHMgPSBhc3QudW5wYXJzZShmbi5hcmdzKQogICAgICAgIGV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgICAgICAgICBzID0gIi4uLiIKICAgICAgICBzID0gcyBpZiBsZW4ocykgPD0gOTAgZWxzZSBzWzo4N10gKyAiLi4uIgogICAgICAgIHJldHVybiBmIih7c30pIgoKICAgIGRlZiB3YWxrKG5vZGUsIGRlcHRoKToKICAgICAgICBmb3IgY2ggaW4gYXN0Lml0ZXJfY2hpbGRfbm9kZXMobm9kZSk6CiAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZik6CiAgICAgICAgICAgICAgICBiYXNlcyA9ICIsICIuam9pbihhc3QudW5wYXJzZShiKSBmb3IgYiBpbiBjaC5iYXNlcylbOjYwXQogICAgICAgICAgICAgICAgb3V0LmFwcGVuZChmInsnICAnICogZGVwdGh9e2NoLmxpbmVub30te2NoLmVuZF9saW5lbm99IGNsYXNzIHtjaC5uYW1lfSh7YmFzZXN9KSIpCiAgICAgICAgICAgICAgICB3YWxrKGNoLCBkZXB0aCArIDEpCiAgICAgICAgICAgIGVsaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYpKToKICAgICAgICAgICAgICAgIHByZSA9ICJhc3luYyBkZWYiIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5Bc3luY0Z1bmN0aW9uRGVmKSBlbHNlICJkZWYiCiAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYieycgICcgKiBkZXB0aH17Y2gubGluZW5vfS17Y2guZW5kX2xpbmVub30ge3ByZX0ge2NoLm5hbWV9e3NpZyhjaCl9IikKICAgIHdhbGsodHJlZSwgMCkKICAgIGlmIGxlbihvdXQpID4gMjIwOgogICAgICAgIHByaW50KCJcbiIuam9pbihvdXRbOjIyMF0pICsgZiJcbi4uLiB7bGVuKG91dCkgLSAyMjB9IG1vcmUiKQogICAgZWxzZToKICAgICAgICBwcmludCgiXG4iLmpvaW4ob3V0KSBvciAiKG5vIGNsYXNzZXMgb3IgZnVuY3Rpb25zKSIpCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCnRyeToKICAgIGZyb20gX2NvbW1vbiBpbXBvcnQgY29hY2ggICMgbm9xYTogRTQwMgoKICAgIGNvYWNoKCkKZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxCiAgICBwYXNzCg==", "skills/toolkit/scripts/pk.py": "IiIiUGFyYWxsZWwtYXR0ZW1wdCAoUC1LKSBoZWxwZXJzLiBSdW4gZnJvbSAvd29ya3NwYWNlICh0aGUgbGVhZCkgb3IgZnJvbSBhIHNvbHZlciB3b3JrdHJlZSAvd29ya3NwYWNlLy53Ti4KCnB5dGhvbjMgLmc0YS9way5weSBzZXR1cCBLICAgICAgICAgIGNyZWF0ZSBLIGdpdCB3b3JrdHJlZXMgLncxLi53SyAoZ2l0LWV4Y2x1ZGVkKSB3aXRoIHRoZSB0b29sa2l0IGNvcGllZCBpbgpweXRob24zIC5nNGEvcGsucHkgY2xhaW0gTiAgICAgICAgICBzb2x2ZXIgTjogaWYgdGhlIG1haW4gdHJlZSBoYXMgbm8gZml4IHlldCwgYXBwbHkgd29ya3RyZWUgTidzIGRpZmYgdG8gaXQgKGF0b21pYykKcHl0aG9uMyAuZzRhL3BrLnB5IGV2YWwgICAgICAgICAgICAgbGVhZDogY3Jvc3MtZXZhbHVhdGUgYWxsIGNhbmRpZGF0ZXMgYW5kIHJlY29tbWVuZCBvbmUKcHl0aG9uMyAuZzRhL3BrLnB5IGFwcGx5IE58YXV0byAgICAgbGVhZDogbWFrZSB0aGUgbWFpbiB0cmVlIGNvbnRhaW4gZXhhY3RseSBjYW5kaWRhdGUgTidzIGNoYW5nZQpweXRob24zIC5nNGEvcGsucHkgc2hvdyBOICAgICAgICAgICBwcmludCBjYW5kaWRhdGUgTidzIGRpZmYKU29sdmVycyBzYXZlOiAvdG1wL3BrL3JlcHJvX04ucHkgKGV4aXQgMCA9IGV4cGVjdGVkIGJlaGF2aW9yKSwgL3RtcC9way90ZXN0c19OLnR4dCAocHl0ZXN0IHRhcmdldHMpLCAvdG1wL3BrL3N1bW1hcnlfTi50eHQKIiIiCmltcG9ydCBqc29uCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpQSyA9IHBhdGhsaWIuUGF0aChvcy5lbnZpcm9uLmdldCgiVE1QRElSIikgb3IgIi90bXAiKSAvICJwayIgICAjIHNhbWUgZGlyIHNoZWxsIGNvbW1hbmRzIHJlYWNoIGFzIC90bXAvcGsgKHNhbmRib3gtYXdhcmUpClRFU1RfUkVTVUxUUzogZGljdCA9IHt9CgoKZGVmIG1haW5fcm9vdCgpIC0+IHBhdGhsaWIuUGF0aDoKICAgIHAgPSBwYXRobGliLlBhdGguY3dkKCkucmVzb2x2ZSgpCiAgICBmb3IgcSBpbiAocCwgKnAucGFyZW50cyk6CiAgICAgICAgZyA9IHEgLyAiLmdpdCIKICAgICAgICBpZiBnLmlzX2RpcigpOgogICAgICAgICAgICByZXR1cm4gcQogICAgICAgIGlmIGcuaXNfZmlsZSgpOiAgICMgaW5zaWRlIGEgd29ya3RyZWU6IHRoZSBtYWluIHRyZWUgaXMgaXRzIHBhcmVudCBkaXJlY3RvcnkKICAgICAgICAgICAgcmV0dXJuIHEucGFyZW50CiAgICByZXR1cm4gcAoKClJPT1QgPSBtYWluX3Jvb3QoKQoKCmRlZiBzaChjbWQsIGN3ZD1Ob25lLCBlbnY9Tm9uZSwgdGltZW91dD0xMjApOgogICAgdHJ5OgogICAgICAgIHIgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGN3ZD1jd2QsIGVudj1lbnYsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD10aW1lb3V0LAogICAgICAgICAgICAgICAgICAgICAgICAgICBzaGVsbD1pc2luc3RhbmNlKGNtZCwgc3RyKSkKICAgICAgICByZXR1cm4gci5yZXR1cm5jb2RlLCByLnN0ZG91dCArIHIuc3RkZXJyCiAgICBleGNlcHQgc3VicHJvY2Vzcy5UaW1lb3V0RXhwaXJlZDoKICAgICAgICByZXR1cm4gMTI0LCAiVElNRU9VVCIKCgpkZWYgd3QobikgLT4gcGF0aGxpYi5QYXRoOgogICAgcmV0dXJuIFJPT1QgLyBmIi53e259IgoKCmRlZiB3b3JrdHJlZXMoKToKICAgIHJldHVybiBzb3J0ZWQoKGludChwLm5hbWVbMjpdKSwgcCkgZm9yIHAgaW4gUk9PVC5nbG9iKCIudyoiKSBpZiBwLm5hbWVbMjpdLmlzZGlnaXQoKSBhbmQgKHAgLyAiLmdpdCIpLmV4aXN0cygpKQoKCmRlZiBjYW5kX2RpZmYocGF0aDogcGF0aGxpYi5QYXRoKSAtPiBzdHI6CiAgICBzaChbImdpdCIsICJhZGQiLCAiLU4iLCAiLiJdLCBjd2Q9cGF0aCkKICAgIHJldHVybiBzaChbImdpdCIsICJkaWZmIiwgIkhFQUQiLCAiLS0iLCAiLiIsICI6KGV4Y2x1ZGUpLmc0YSJdLCBjd2Q9cGF0aClbMV0KCgpkZWYgaXNfdGVzdGlzaChmOiBzdHIpIC0+IGJvb2w6CiAgICBuID0gcGF0aGxpYi5QdXJlUG9zaXhQYXRoKGYpCiAgICByZXR1cm4gKG4ubmFtZS5zdGFydHN3aXRoKCJ0ZXN0XyIpIG9yIG4ubmFtZS5lbmRzd2l0aCgiX3Rlc3QucHkiKSBvciBuLm5hbWUgPT0gImNvbmZ0ZXN0LnB5IgogICAgICAgICAgICBvciBhbnkoeCBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGZvciB4IGluIG4ucGFydHNbOi0xXSkpCgoKZGVmIHNvdXJjZV9vbmx5KGRpZmY6IHN0cikgLT4gc3RyOgogICAgIiIiRHJvcCBmaWxlIHNlY3Rpb25zIHRvdWNoaW5nIHRlc3RzL2NvbmZpZyAodGhlIGdyYWRlciBkaXNjYXJkcyB0aGVtIGFueXdheSksIGJ5dGVjb2RlIGFuZCBiaW5hcnkgZmlsZXMuIiIiCiAgICBzZWN0aW9ucywgY3VyID0gW10sIFtdCiAgICBmb3IgbGluZSBpbiBkaWZmLnNwbGl0bGluZXMoa2VlcGVuZHM9VHJ1ZSk6CiAgICAgICAgaWYgbGluZS5zdGFydHN3aXRoKCJkaWZmIC0tZ2l0ICIpIGFuZCBjdXI6CiAgICAgICAgICAgIHNlY3Rpb25zLmFwcGVuZChjdXIpCiAgICAgICAgICAgIGN1ciA9IFtdCiAgICAgICAgY3VyLmFwcGVuZChsaW5lKQogICAgaWYgY3VyOgogICAgICAgIHNlY3Rpb25zLmFwcGVuZChjdXIpCiAgICBvdXQgPSBbXQogICAgZm9yIHNlYyBpbiBzZWN0aW9uczoKICAgICAgICBtID0gcmUubWF0Y2gociJeZGlmZiAtLWdpdCBhLyhcUyspIGIvKFxTKykiLCBzZWNbMF0pCiAgICAgICAgaWYgbToKICAgICAgICAgICAgZiA9IG0uZ3JvdXAoMikKICAgICAgICAgICAgaWYgKGlzX3Rlc3Rpc2goZikgb3IgcGF0aGxpYi5QdXJlUG9zaXhQYXRoKGYpLm5hbWUgaW4gKCJweXRlc3QuaW5pIiwgInB5cHJvamVjdC50b21sIiwgInNldHVwLmNmZyIsICJ0b3guaW5pIikKICAgICAgICAgICAgICAgICAgICBvciAiX19weWNhY2hlX18vIiBpbiBmIG9yIGYuZW5kc3dpdGgoKCIucHljIiwgIi5weW8iKSkKICAgICAgICAgICAgICAgICAgICBvciBhbnkobG4uc3RhcnRzd2l0aCgoIkdJVCBiaW5hcnkgcGF0Y2giLCAiQmluYXJ5IGZpbGVzICIpKSBmb3IgbG4gaW4gc2VjKSk6CiAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgIG91dC5leHRlbmQoc2VjKQogICAgcmV0dXJuICIiLmpvaW4ob3V0KQoKCmRlZiBweV9vayhwYXRoOiBwYXRobGliLlBhdGgpIC0+IGJvb2w6CiAgICAiIiJTeW50YXggY2hlY2sgd2l0aG91dCB3cml0aW5nIGJ5dGVjb2RlIGludG8gdGhlIHJlcG9zaXRvcnkuIiIiCiAgICB0cnk6CiAgICAgICAgY29tcGlsZShwYXRoLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiLCBlcnJvcnM9InJlcGxhY2UiKSwgc3RyKHBhdGgpLCAiZXhlYyIsIGRvbnRfaW5oZXJpdD1UcnVlKQogICAgICAgIHJldHVybiBUcnVlCiAgICBleGNlcHQgU3ludGF4RXJyb3I6CiAgICAgICAgcmV0dXJuIEZhbHNlCiAgICBleGNlcHQgRXhjZXB0aW9uOiAgIyBub3FhOiBCTEUwMDEgIChudWxsIGJ5dGVzLCBvZGQgZW5jb2RpbmdzOiBub3QgdGhpcyBjaGVjaydzIGJ1c2luZXNzKQogICAgICAgIHJldHVybiBUcnVlCgoKZGVmIGVudl9mb3IocGF0aDogcGF0aGxpYi5QYXRoKToKICAgIGVudiA9IGRpY3Qob3MuZW52aXJvbiwgUFlUSE9ORE9OVFdSSVRFQllURUNPREU9IjEiKQogICAgZXh0cmEgPSBbc3RyKHApIGZvciBwIGluIChwYXRoIC8gInNyYyIsIHBhdGgpIGlmIHAuaXNfZGlyKCldCiAgICBlbnZbIlBZVEhPTlBBVEgiXSA9IG9zLnBhdGhzZXAuam9pbihleHRyYSArIChbZW52WyJQWVRIT05QQVRIIl1dIGlmIGVudi5nZXQoIlBZVEhPTlBBVEgiKSBlbHNlIFtdKSkKICAgIHJldHVybiBlbnYKCgpkZWYgcm9vdF9kaXJ0eSgpIC0+IGJvb2w6CiAgICBkID0gc2goWyJnaXQiLCAiZGlmZiIsICJIRUFEIiwgIi0tc3RhdCJdLCBjd2Q9Uk9PVClbMV0uc3RyaXAoKQogICAgdSA9IFt4IGZvciB4IGluIHNoKFsiZ2l0IiwgInN0YXR1cyIsICItLXBvcmNlbGFpbiJdLCBjd2Q9Uk9PVClbMV0uc3BsaXRsaW5lcygpIGlmIHguc3RhcnRzd2l0aCgiPz8iKV0KICAgIHJldHVybiBib29sKGQgb3IgdSkKCgpkZWYgcmVzZXRfcm9vdCgpIC0+IE5vbmU6CiAgICBzaChbImdpdCIsICJjaGVja291dCIsICItLSIsICIuIl0sIGN3ZD1ST09UKQogICAgc2goWyJnaXQiLCAiY2xlYW4iLCAiLWZkcSJdLCBjd2Q9Uk9PVCkgICAjIGV4Y2x1ZGVkIGRpcnMgKC53TiwgLmc0YSkgc3Vydml2ZTogbm8gLXgKCgpkZWYgZ2l0X2FwcGx5KHA6IHBhdGhsaWIuUGF0aCk6CiAgICBjb2RlLCBvdXQgPSBzaChbImdpdCIsICJhcHBseSIsICItLXdoaXRlc3BhY2U9bm93YXJuIiwgc3RyKHApXSwgY3dkPVJPT1QpCiAgICBpZiBjb2RlICE9IDA6CiAgICAgICAgY29kZSwgb3V0ID0gc2goWyJnaXQiLCAiYXBwbHkiLCAiLS0zd2F5IiwgIi0td2hpdGVzcGFjZT1ub3dhcm4iLCBzdHIocCldLCBjd2Q9Uk9PVCkKICAgIHJldHVybiBjb2RlLCBvdXQKCgpkZWYgYXBwbHlfdG9fcm9vdChuOiBpbnQpIC0+IHN0cjoKICAgIGRpZmYgPSBzb3VyY2Vfb25seShjYW5kX2RpZmYod3QobikpKQogICAgaWYgbm90IGRpZmYuc3RyaXAoKToKICAgICAgICByZXR1cm4gZiJjYW5kaWRhdGUge259IGhhcyBubyBzb3VyY2UgY2hhbmdlcyIKICAgIFBLLm1rZGlyKGV4aXN0X29rPVRydWUpCiAgICBwcmV2ID0gUEsgLyAicm9vdF9iZWZvcmUuZGlmZiIgICAjIHdoYXQgdGhlIG1haW4gdHJlZSBob2xkcyBub3cgKHJlc3RvcmVkIGlmIHRoaXMgYXBwbHkgZmFpbHMpCiAgICBwcmV2LndyaXRlX3RleHQoc291cmNlX29ubHkoY2FuZF9kaWZmKFJPT1QpKSkKICAgIHJlc2V0X3Jvb3QoKQogICAgcCA9IFBLIC8gZiJjYW5kX3tufS5kaWZmIgogICAgcC53cml0ZV90ZXh0KGRpZmYpCiAgICBjb2RlLCBvdXQgPSBnaXRfYXBwbHkocCkKICAgIGlmIGNvZGUgIT0gMDoKICAgICAgICByZXNldF9yb290KCkKICAgICAgICByZXN0b3JlZCA9IHByZXYucmVhZF90ZXh0KCkuc3RyaXAoKSBhbmQgZ2l0X2FwcGx5KHByZXYpWzBdID09IDAKICAgICAgICByZXR1cm4gZiJGQUlMRUQgdG8gYXBwbHkgY2FuZGlkYXRlIHtufSIgKyAoIiAobWFpbiB0cmVlIHJlc3RvcmVkIHRvIGl0cyBwcmV2aW91cyBmaXgpIiBpZiByZXN0b3JlZCBlbHNlICIiKSArIFwKICAgICAgICAgICAgZiI6IHtvdXRbLTMwMDpdfSIKICAgIHN0YXQgPSBzaChbImdpdCIsICJkaWZmIiwgIkhFQUQiLCAiLS1zdGF0Il0sIGN3ZD1ST09UKVsxXS5zdHJpcCgpLnNwbGl0bGluZXMoKQogICAgcmV0dXJuIGYiYXBwbGllZCBjYW5kaWRhdGUge259IHRvIG1haW4gdHJlZTogIiArIChzdGF0Wy0xXSBpZiBzdGF0IGVsc2UgIm5vIGRpZmYiKQoKCmRlZiBjbWRfc2V0dXAoazogaW50KSAtPiBOb25lOgogICAgUEsubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKICAgIGV4Y2wgPSBST09UIC8gIi5naXQiIC8gImluZm8iIC8gImV4Y2x1ZGUiCiAgICBjdXIgPSBleGNsLnJlYWRfdGV4dCgpIGlmIGV4Y2wuZXhpc3RzKCkgZWxzZSAiIgogICAgYWRkID0gW2YiLnd7aX0vIiBmb3IgaSBpbiByYW5nZSgwLCBrICsgMSkgaWYgZiIud3tpfS8iIG5vdCBpbiBjdXJdICsgKFsiLmc0YS8iXSBpZiAiLmc0YS8iIG5vdCBpbiBjdXIgZWxzZSBbXSkKICAgIGlmIGFkZDoKICAgICAgICBleGNsLndyaXRlX3RleHQoY3VyICsgKCIiIGlmIGN1ci5lbmRzd2l0aCgiXG4iKSBvciBub3QgY3VyIGVsc2UgIlxuIikgKyAiXG4iLmpvaW4oYWRkKSArICJcbiIpCiAgICBmb3IgaSBpbiByYW5nZSgwLCBrICsgMSk6ICAgIyAudzAgPSBwcmlzdGluZSBiYXNlbGluZSB1c2VkIG9ubHkgYnkgYGV2YWxgIHRvIHZhbGlkYXRlIHJlcHJvcy90ZXN0cwogICAgICAgIGlmIG5vdCAod3QoaSkgLyAiLmdpdCIpLmV4aXN0cygpOgogICAgICAgICAgICBjb2RlLCBvdXQgPSBzaChbImdpdCIsICJ3b3JrdHJlZSIsICJhZGQiLCAiLS1kZXRhY2giLCAiLWYiLCBzdHIod3QoaSkpLCAiSEVBRCJdLCBjd2Q9Uk9PVCwgdGltZW91dD0zMDApCiAgICAgICAgICAgIGlmIGNvZGUgIT0gMDoKICAgICAgICAgICAgICAgIHByaW50KGYid29ya3RyZWUgLnd7aX0gZmFpbGVkOiB7b3V0Wy0zMDA6XX0iKQogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICBpZiAoUk9PVCAvICIuZzRhIikuaXNfZGlyKCk6CiAgICAgICAgICAgIHNodXRpbC5jb3B5dHJlZShST09UIC8gIi5nNGEiLCB3dChpKSAvICIuZzRhIiwgZGlyc19leGlzdF9vaz1UcnVlKQogICAgcHJpbnQoZiJyZWFkeTogeycsICcuam9pbihmJy53e2l9JyBmb3IgaSwgXyBpbiB3b3JrdHJlZXMoKSBpZiBpID4gMCl9IHwgc2hhcmVkIG5vdGVzIGRpciAvdG1wL3BrIikKCgpkZWYgY21kX2NsYWltKG46IGludCkgLT4gTm9uZToKICAgIFBLLm1rZGlyKGV4aXN0X29rPVRydWUpCiAgICBkID0gc291cmNlX29ubHkoY2FuZF9kaWZmKHd0KG4pKSkKICAgIGlmIG5vdCBkLnN0cmlwKCk6CiAgICAgICAgcHJpbnQoZiJjYW5kaWRhdGUge259OiBubyBzb3VyY2UgY2hhbmdlcyB0byBjbGFpbSIpCiAgICAgICAgcmV0dXJuCiAgICBmaWxlcyA9IHNvcnRlZChzZXQocmUuZmluZGFsbChyIl5cK1wrXCsgYi8oXFMrKSIsIGQsIHJlLk0pKSkKICAgIGlmIG5vdCBhbGwocHlfb2sod3QobikgLyBmKSBmb3IgZiBpbiBmaWxlcyBpZiBmLmVuZHN3aXRoKCIucHkiKSBhbmQgKHd0KG4pIC8gZikuZXhpc3RzKCkpOgogICAgICAgIHByaW50KGYiY2FuZGlkYXRlIHtufSBoYXMgYSBzeW50YXggZXJyb3I6IGZpeCBpdCwgdGhlbiBjbGFpbSBhZ2FpbiIpCiAgICAgICAgcmV0dXJuCiAgICBpZiBub3Qgc2VtYW50aWNfY2hhbmdlKG4sIGZpbGVzKTogICAjIG9ubHkgcmVhbCBjb2RlIGNoYW5nZXMgbWF5IGJlY29tZSB0aGUgbWFpbiB0cmVlJ3MgZmFsbGJhY2sKICAgICAgICBwcmludChmImNhbmRpZGF0ZSB7bn0gY2hhbmdlcyBubyBjb2RlIChjb21tZW50cy93aGl0ZXNwYWNlIG9ubHkpOyBpdCBzdGF5cyBpbiAud3tufSBmb3IgdGhlIGxlYWQgdG8gY29tcGFyZSIpCiAgICAgICAgcmV0dXJuCiAgICB0cnk6CiAgICAgICAgb3MubWtkaXIoUEsgLyAiY2xhaW1lZCIpCiAgICBleGNlcHQgRmlsZUV4aXN0c0Vycm9yOgogICAgICAgIHdobyA9IChQSyAvICJjbGFpbWVkX2J5IikucmVhZF90ZXh0KCkuc3RyaXAoKSBpZiAoUEsgLyAiY2xhaW1lZF9ieSIpLmV4aXN0cygpIGVsc2UgIj8iCiAgICAgICAgcHJpbnQoZiJtYWluIHRyZWUgYWxyZWFkeSBob2xkcyBjYW5kaWRhdGUge3dob307IHlvdXIgY2FuZGlkYXRlIHN0YXlzIGluIC53e259IGZvciB0aGUgbGVhZCB0byBjb21wYXJlIikKICAgICAgICByZXR1cm4KICAgIChQSyAvICJjbGFpbWVkX2J5Iikud3JpdGVfdGV4dChzdHIobikpCiAgICBwcmludChhcHBseV90b19yb290KG4pKQoKCmRlZiBydW5fcmVwcm8oc2NyaXB0OiBwYXRobGliLlBhdGgsIHBhdGg6IHBhdGhsaWIuUGF0aCwgdGltZW91dDogZmxvYXQgPSAzMCkgLT4gYm9vbDoKICAgIGNvZGUsIF8gPSBzaChbc3lzLmV4ZWN1dGFibGUsIHN0cihzY3JpcHQpXSwgY3dkPXBhdGgsIGVudj1lbnZfZm9yKHBhdGgpLCB0aW1lb3V0PXRpbWVvdXQpCiAgICByZXR1cm4gY29kZSA9PSAwCgoKZGVmIGNoYW5nZWRfbGluZXMoZGlmZjogc3RyKSAtPiBzZXQ6CiAgICAiIiJXaGl0ZXNwYWNlLWluc2Vuc2l0aXZlIChmaWxlLCBzaWduLCBsaW5lKSBzZXQgb2YgYSBkaWZmJ3MgY2hhbmdlZCBsaW5lcy4iIiIKICAgIG91dCwgY3VyID0gc2V0KCksICIiCiAgICBmb3IgbG4gaW4gZGlmZi5zcGxpdGxpbmVzKCk6CiAgICAgICAgaWYgbG4uc3RhcnRzd2l0aCgiKysrICIpOgogICAgICAgICAgICBjdXIgPSBsbls2Ol0gaWYgbG4uc3RhcnRzd2l0aCgiKysrIGIvIikgZWxzZSBsbls0Ol0KICAgICAgICBlbGlmIGxuWzoxXSBpbiAiKy0iIGFuZCBsbls6M10gbm90IGluICgiKysrIiwgIi0tLSIpOgogICAgICAgICAgICBzID0gcmUuc3ViKHIiXHMrIiwgIiIsIGxuWzE6XSkKICAgICAgICAgICAgaWYgczoKICAgICAgICAgICAgICAgIG91dC5hZGQoKGN1ciwgbG5bMF0sIHMpKQogICAgcmV0dXJuIG91dAoKCmRlZiBzaW1pbGFyaXR5KGE6IHNldCwgYjogc2V0KSAtPiBmbG9hdDoKICAgICIiIkphY2NhcmQgb3ZlcmxhcCBvZiB0d28gY2FuZGlkYXRlcycgY2hhbmdlZCBsaW5lcyAoMS4wID0gc2FtZSBjaGFuZ2UpLiIiIgogICAgcmV0dXJuIGxlbihhICYgYikgLyBsZW4oYSB8IGIpIGlmIChhIG9yIGIpIGVsc2UgMC4wCgoKZGVmIHNlbWFudGljX2NoYW5nZShuOiBpbnQsIGZpbGVzOiBsaXN0KSAtPiBib29sOgogICAgIiIiRmFsc2Ugd2hlbiBldmVyeSBjaGFuZ2VkIFB5dGhvbiBmaWxlIHBhcnNlcyB0byB0aGUgc2FtZSBBU1QgYXMgdGhlIG9yaWdpbmFsIChjb21tZW50L3doaXRlc3BhY2Utb25seSBlZGl0KS4iIiIKICAgIGltcG9ydCBhc3QKICAgIGJhc2UgPSB3dCgwKQogICAgaWYgbm90IChiYXNlIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICByZXR1cm4gVHJ1ZQogICAgZm9yIGYgaW4gZmlsZXM6CiAgICAgICAgYSwgYiA9IGJhc2UgLyBmLCB3dChuKSAvIGYKICAgICAgICBpZiBub3QgZi5lbmRzd2l0aCgiLnB5Iikgb3Igbm90IGEuZXhpc3RzKCkgb3Igbm90IGIuZXhpc3RzKCk6CiAgICAgICAgICAgIHJldHVybiBUcnVlCiAgICAgICAgdHJ5OgogICAgICAgICAgICBpZiBhc3QuZHVtcChhc3QucGFyc2UoYS5yZWFkX3RleHQoZXJyb3JzPSJyZXBsYWNlIikpKSAhPSBhc3QuZHVtcChhc3QucGFyc2UoYi5yZWFkX3RleHQoZXJyb3JzPSJyZXBsYWNlIikpKToKICAgICAgICAgICAgICAgIHJldHVybiBUcnVlCiAgICAgICAgZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxCiAgICAgICAgICAgIHJldHVybiBUcnVlCiAgICByZXR1cm4gRmFsc2UKCgpkZWYgY21kX2V2YWwoKSAtPiBOb25lOgogICAgaW1wb3J0IGNvbGxlY3Rpb25zCiAgICBpbXBvcnQgdGltZQogICAgdF9zdGFydCA9IHRpbWUudGltZSgpCiAgICBidWRnZXQgPSBmbG9hdChvcy5lbnZpcm9uLmdldCgiRzRBX1BLX0VWQUxfUyIsICI4MCIpKSAgICMgc3RheSB3ZWxsIGluc2lkZSB0aGUgdG9vbC1jYWxsIHRpbWVvdXQKCiAgICBkZWYgbGVmdCgpIC0+IGZsb2F0OgogICAgICAgIHJldHVybiBidWRnZXQgLSAodGltZS50aW1lKCkgLSB0X3N0YXJ0KQogICAgY2FuZHMgPSB7fQogICAgZm9yIG4sIHAgaW4gd29ya3RyZWVzKCk6CiAgICAgICAgaWYgbiA9PSAwOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGQgPSBzb3VyY2Vfb25seShjYW5kX2RpZmYocCkpCiAgICAgICAgaWYgZC5zdHJpcCgpOgogICAgICAgICAgICBjYW5kc1tuXSA9IGQKICAgIGlmIG5vdCBjYW5kczoKICAgICAgICBwcmludCgibm8gY2FuZGlkYXRlcyB3aXRoIHNvdXJjZSBjaGFuZ2VzOyBmaXggdGhlIGlzc3VlIHlvdXJzZWxmIGluIHRoZSBtYWluIHRyZWUiKQogICAgICAgIHJldHVybgogICAgcmVwcm9zID0ge246IFBLIC8gZiJyZXByb197bn0ucHkiIGZvciBuIGluIHJhbmdlKDEsIDEwKSBpZiAoUEsgLyBmInJlcHJvX3tufS5weSIpLmV4aXN0cygpfQogICAgdGVzdHMgPSB7fQogICAgZm9yIG4gaW4gY2FuZHM6CiAgICAgICAgZiA9IFBLIC8gZiJ0ZXN0c197bn0udHh0IgogICAgICAgIGlmIGYuZXhpc3RzKCk6CiAgICAgICAgICAgIHRlc3RzW25dID0gW3QgZm9yIHQgaW4gZi5yZWFkX3RleHQoKS5zcGxpdCgpIGlmIHQuc3RyaXAoKV1bOjNdCiAgICBsaW5lcyA9IHtuOiBjaGFuZ2VkX2xpbmVzKGQpIGZvciBuLCBkIGluIGNhbmRzLml0ZW1zKCl9CiAgICBiYXNlID0gd3QoMCkgaWYgKHd0KDApIC8gIi5naXQiKS5leGlzdHMoKSBlbHNlIE5vbmUKICAgIGlmIGJhc2UgaXMgbm90IE5vbmU6ICAgIyBhIHJlcHJvIG9ubHkgY291bnRzIGlmIGl0IEZBSUxTIG9uIHRoZSBvcmlnaW5hbCBjb2RlCiAgICAgICAgaW52YWxpZCA9IFttIGZvciBtLCBzYyBpbiByZXByb3MuaXRlbXMoKSBpZiBydW5fcmVwcm8oc2MsIGJhc2UsIHRpbWVvdXQ9bWF4KDMuMCwgbWluKDIwLjAsIGxlZnQoKSAtIDUwKSkpXQogICAgICAgIGZvciBtIGluIGludmFsaWQ6CiAgICAgICAgICAgIHJlcHJvcy5wb3AobSkKICAgIGVsc2U6CiAgICAgICAgaW52YWxpZCA9IFtdCiAgICAjIGF0IG1vc3QgMyB0ZXN0IHRhcmdldHMgKHRoZSBvbmVzIG1vc3Qgc29sdmVycyBjaG9zZSksIHNvIHRoZSB3aG9sZSBldmFsIGZpdHMgaXRzIHRpbWUgYnVkZ2V0CiAgICB2b3RlcyA9IGNvbGxlY3Rpb25zLkNvdW50ZXIodCBmb3IgdHMgaW4gdGVzdHMudmFsdWVzKCkgZm9yIHQgaW4gZGljdC5mcm9ta2V5cyh0cykpCiAgICB0ZXN0X3RhcmdldHMgPSBbdCBmb3IgdCwgXyBpbiB2b3Rlcy5tb3N0X2NvbW1vbigzKV0KICAgIGJhc2VfcmVkLCBza2lwcGVkID0gW10sIFtdCiAgICBpZiBiYXNlIGlzIG5vdCBOb25lIGFuZCB0ZXN0X3RhcmdldHM6ICAgIyBrZWVwIG9ubHkgdGFyZ2V0cyB0aGF0IHBhc3Mgb24gdGhlIG9yaWdpbmFsIGNvZGUgKHJlZ3Jlc3Npb24gZ3VhcmQpCiAgICAgICAga2VlcCA9IFtdCiAgICAgICAgZm9yIHQgaW4gdGVzdF90YXJnZXRzOgogICAgICAgICAgICBpZiBsZWZ0KCkgPCAzNToKICAgICAgICAgICAgICAgIHNraXBwZWQuYXBwZW5kKHQpCiAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicHl0ZXN0IiwgdCwgIi1xIiwgIi14IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiXSwgY3dkPWJhc2UsCiAgICAgICAgICAgICAgICAgICAgICAgICBlbnY9ZW52X2ZvcihiYXNlKSwgdGltZW91dD1taW4oNDUuMCwgbGVmdCgpIC0gMzApKQogICAgICAgICAgICAoa2VlcCBpZiBjb2RlID09IDAgZWxzZSBiYXNlX3JlZCkuYXBwZW5kKHQpCiAgICAgICAgdGVzdF90YXJnZXRzID0ga2VlcAogICAgZ2xvYmFsIFRFU1RfUkVTVUxUUwogICAgVEVTVF9SRVNVTFRTID0ge30KICAgIGlmIHRlc3RfdGFyZ2V0cyBhbmQgbGVmdCgpID4gMjA6ICAgIyBydW4gZXZlcnkgY2FuZGlkYXRlJ3Mgd29ya3RyZWUgYWdhaW5zdCB0aGUgY2hvc2VuIHRlc3RzLCBpbiBwYXJhbGxlbAogICAgICAgIGZyb20gY29uY3VycmVudC5mdXR1cmVzIGltcG9ydCBUaHJlYWRQb29sRXhlY3V0b3IKICAgICAgICB0X2xpbSA9IG1pbig0NS4wLCBsZWZ0KCkgLSAxNSkKCiAgICAgICAgZGVmIF90KG4pOgogICAgICAgICAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicHl0ZXN0IiwgKnRlc3RfdGFyZ2V0cywgIi1xIiwgIi14IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiXSwKICAgICAgICAgICAgICAgICAgICAgICAgIGN3ZD13dChuKSwgZW52PWVudl9mb3Iod3QobikpLCB0aW1lb3V0PXRfbGltKQogICAgICAgICAgICByZXR1cm4gbiwgKGNvZGUgPT0gMCBpZiBjb2RlICE9IDEyNCBlbHNlIE5vbmUpCiAgICAgICAgd2l0aCBUaHJlYWRQb29sRXhlY3V0b3IobWF4X3dvcmtlcnM9bGVuKGNhbmRzKSkgYXMgZXg6CiAgICAgICAgICAgIFRFU1RfUkVTVUxUUyA9IGRpY3QoZXgubWFwKF90LCBsaXN0KGNhbmRzKSkpCiAgICByb3dzID0gW10KICAgIGZvciBuLCBkIGluIGNhbmRzLml0ZW1zKCk6CiAgICAgICAgZmlsZXMgPSBzb3J0ZWQoc2V0KHJlLmZpbmRhbGwociJeXCtcK1wrIGIvKFxTKykiLCBkLCByZS5NKSkpCiAgICAgICAgYWRkZWQgPSBzdW0oMSBmb3IgbG4gaW4gZC5zcGxpdGxpbmVzKCkgaWYgbG4uc3RhcnRzd2l0aCgiKyIpIGFuZCBub3QgbG4uc3RhcnRzd2l0aCgiKysrIikpCiAgICAgICAgcmVtb3ZlZCA9IHN1bSgxIGZvciBsbiBpbiBkLnNwbGl0bGluZXMoKSBpZiBsbi5zdGFydHN3aXRoKCItIikgYW5kIG5vdCBsbi5zdGFydHN3aXRoKCItLS0iKSkKICAgICAgICBzeW50YXhfb2sgPSBhbGwocHlfb2sod3QobikgLyBmKSBmb3IgZiBpbiBmaWxlcyBpZiBmLmVuZHN3aXRoKCIucHkiKSBhbmQgKHd0KG4pIC8gZikuZXhpc3RzKCkpCiAgICAgICAgcmVwcm9fcGFzcyA9IHttOiBydW5fcmVwcm8ocywgd3QobiksIHRpbWVvdXQ9bWF4KDIuMCwgbWluKDE1LjAsIGxlZnQoKSAvIG1heCgxLCBsZW4ocmVwcm9zKSAqIGxlbihjYW5kcykpKSkpCiAgICAgICAgICAgICAgICAgICAgICBmb3IgbSwgcyBpbiByZXByb3MuaXRlbXMoKX0KICAgICAgICB0cGFzcyA9IFRFU1RfUkVTVUxUUy5nZXQobikKICAgICAgICAjIGNvbnNlbnN1czogaG93IG11Y2ggb2YgdGhpcyBjaGFuZ2UgdGhlIG90aGVyIGNhbmRpZGF0ZXMgYWxzbyBtYWRlIChpbmRlcGVuZGVudCBhdHRlbXB0cyB0aGF0IGFncmVlIGFyZQogICAgICAgICMgbW9yZSBvZnRlbiByaWdodDsgZXhhY3QgZHVwbGljYXRlcyBjb3VudCAxLjAgZWFjaCkKICAgICAgICBhZ3JlZSA9IHJvdW5kKHN1bShzaW1pbGFyaXR5KGxpbmVzW25dLCBsaW5lc1ttXSkgZm9yIG0gaW4gY2FuZHMgaWYgbSAhPSBuKSwgMikKICAgICAgICBzdW1tID0gKFBLIC8gZiJzdW1tYXJ5X3tufS50eHQiKS5yZWFkX3RleHQoKS5zdHJpcCgpWzoyMDBdIGlmIChQSyAvIGYic3VtbWFyeV97bn0udHh0IikuZXhpc3RzKCkgZWxzZSAiIgogICAgICAgIHNlbWFudGljID0gc2VtYW50aWNfY2hhbmdlKG4sIGZpbGVzKQogICAgICAgIHNjb3JlID0gKDMgKiBzdW0ocmVwcm9fcGFzcy52YWx1ZXMoKSkgKyAoNCBpZiB0cGFzcyBlbHNlIDApICsgMiAqIGFncmVlICsgKDIgaWYgc3ludGF4X29rIGVsc2UgLTEwKQogICAgICAgICAgICAgICAgICsgKDAgaWYgc2VtYW50aWMgZWxzZSAtNikgLSAwLjAxICogKGFkZGVkICsgcmVtb3ZlZCkpCiAgICAgICAgcm93cy5hcHBlbmQoZGljdChuPW4sIGZpbGVzPWZpbGVzLCBzaXplPWYiK3thZGRlZH0vLXtyZW1vdmVkfSIsIHN5bnRheF9vaz1zeW50YXhfb2ssIGNvZGVfY2hhbmdlPXNlbWFudGljLAogICAgICAgICAgICAgICAgICAgICAgICAgcmVwcm89e2YicnttfSI6IGludCh2KSBmb3IgbSwgdiBpbiByZXByb19wYXNzLml0ZW1zKCl9LCB0ZXN0cz10cGFzcywgYWdyZWU9YWdyZWUsCiAgICAgICAgICAgICAgICAgICAgICAgICBzY29yZT1yb3VuZChzY29yZSwgMiksIHN1bW1hcnk9c3VtbSkpCiAgICByb3dzLnNvcnQoa2V5PWxhbWJkYSByOiAtclsic2NvcmUiXSkKICAgIGNsYWltZWQgPSAoUEsgLyAiY2xhaW1lZF9ieSIpLnJlYWRfdGV4dCgpLnN0cmlwKCkgaWYgKFBLIC8gImNsYWltZWRfYnkiKS5leGlzdHMoKSBlbHNlICJub25lIgogICAgcHJpbnQoZiJtYWluIHRyZWUgaG9sZHMgY2FuZGlkYXRlOiB7Y2xhaW1lZH0gfCB2YWxpZCByZXByb3MgKGZhaWwgb24gb3JpZ2luYWwgY29kZSk6IHtzb3J0ZWQocmVwcm9zKSBvciAnbm9uZSd9IgogICAgICAgICAgZiJ7ZicgfCBpZ25vcmVkIHJlcHJvcyB0aGF0IGFscmVhZHkgcGFzcyBvbiBvcmlnaW5hbDoge2ludmFsaWR9JyBpZiBpbnZhbGlkIGVsc2UgJyd9IHwgIgogICAgICAgICAgZiJyZWdyZXNzaW9uIHRlc3RzIChncmVlbiBvbiBvcmlnaW5hbCk6IHt0ZXN0X3RhcmdldHMgb3IgJ25vbmUnfSIKICAgICAgICAgIGYie2YnIHwgaWdub3JlZCB0YXJnZXRzIGFscmVhZHkgZmFpbGluZyBvbiBvcmlnaW5hbDoge2Jhc2VfcmVkfScgaWYgYmFzZV9yZWQgZWxzZSAnJ30iCiAgICAgICAgICBmIntmJyB8IHNraXBwZWQgKHRpbWUpOiB7c2tpcHBlZH0nIGlmIHNraXBwZWQgZWxzZSAnJ30gfCBldmFsIHt0aW1lLnRpbWUoKSAtIHRfc3RhcnQ6LjBmfXMiKQogICAgZm9yIHIgaW4gcm93czoKICAgICAgICBwcmludChqc29uLmR1bXBzKHIpKQogICAgcHJpbnQoZiJSRUNPTU1FTkRFRDogY2FuZGlkYXRlIHtyb3dzWzBdWyduJ119IChydW46IHB5dGhvbjMgLmc0YS9way5weSBhcHBseSB7cm93c1swXVsnbiddfSIKICAgICAgICAgIGYieycnIGlmIHN0cihyb3dzWzBdWyduJ10pICE9IGNsYWltZWQgZWxzZSAnOyBhbHJlYWR5IGluIG1haW4gdHJlZSd9KSIpCiAgICAoUEsgLyAicmVjb21tZW5kZWQiKS53cml0ZV90ZXh0KHN0cihyb3dzWzBdWyJuIl0pKQoKCmRlZiBtYWluKCkgLT4gTm9uZToKICAgIGlmIGxlbihzeXMuYXJndikgPCAyOgogICAgICAgIHByaW50KF9fZG9jX18pCiAgICAgICAgcmV0dXJuCiAgICBjID0gc3lzLmFyZ3ZbMV0KICAgIGlmIGMgPT0gInNldHVwIjoKICAgICAgICBjbWRfc2V0dXAoaW50KHN5cy5hcmd2WzJdKSBpZiBsZW4oc3lzLmFyZ3YpID4gMiBlbHNlIDMpCiAgICBlbGlmIGMgPT0gImNsYWltIjoKICAgICAgICBjbWRfY2xhaW0oaW50KHN5cy5hcmd2WzJdKSkKICAgIGVsaWYgYyA9PSAiZXZhbCI6CiAgICAgICAgY21kX2V2YWwoKQogICAgZWxpZiBjID09ICJhcHBseSI6CiAgICAgICAgbiA9IHN5cy5hcmd2WzJdCiAgICAgICAgaWYgbiA9PSAiYXV0byI6CiAgICAgICAgICAgIG4gPSAoUEsgLyAicmVjb21tZW5kZWQiKS5yZWFkX3RleHQoKS5zdHJpcCgpIGlmIChQSyAvICJyZWNvbW1lbmRlZCIpLmV4aXN0cygpIGVsc2UgIiIKICAgICAgICAgICAgaWYgbm90IG46CiAgICAgICAgICAgICAgICBjbWRfZXZhbCgpCiAgICAgICAgICAgICAgICBuID0gKFBLIC8gInJlY29tbWVuZGVkIikucmVhZF90ZXh0KCkuc3RyaXAoKSBpZiAoUEsgLyAicmVjb21tZW5kZWQiKS5leGlzdHMoKSBlbHNlICIiCiAgICAgICAgcHJpbnQoYXBwbHlfdG9fcm9vdChpbnQobikpIGlmIG4gZWxzZSAibm90aGluZyB0byBhcHBseSIpCiAgICBlbGlmIGMgPT0gInNob3ciOgogICAgICAgIGQgPSBzb3VyY2Vfb25seShjYW5kX2RpZmYod3QoaW50KHN5cy5hcmd2WzJdKSkpKQogICAgICAgIGxpbmVzID0gZC5zcGxpdGxpbmVzKCkKICAgICAgICBwcmludCgiXG4iLmpvaW4obGluZXNbOjE1MF0pICsgKGYiXG4uLi4ge2xlbihsaW5lcykgLSAxNTB9IG1vcmUgbGluZXMiIGlmIGxlbihsaW5lcykgPiAxNTAgZWxzZSAiIikpCiAgICBlbHNlOgogICAgICAgIHByaW50KF9fZG9jX18pCgoKaWYgX19uYW1lX18gPT0gIl9fbWFpbl9fIjoKICAgIG1haW4oKQo=", "skills/toolkit/scripts/py.py": "IiIiUnVuIGEgUHl0aG9uIHNjcmlwdCBhZ2FpbnN0IHRoZSByZXBvc2l0b3J5IGNvcHkgeW91IGFyZSBpbiAod29ya3RyZWUtYXdhcmUgaW1wb3J0cykuCgpweXRob24zIC5nNGEvcHkucHkgU0NSSVBUIFtBUkdTIC4uLl0KSW5zaWRlIC93b3Jrc3BhY2UvLndOIHRoaXMgbWFrZXMgYGltcG9ydCBwa2dgIGxvYWQgdGhhdCBjb3B5IChub3QgdGhlIG1haW4gdHJlZSkuIEV4aXQgY29kZSBpcyB0aGUgc2NyaXB0J3MuCiIiIgppbXBvcnQgb3MKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwoKY3dkID0gb3MucGF0aC5yZWFscGF0aChvcy5nZXRjd2QoKSkKcm9vdCA9IGN3ZAp3aGlsZSByb290ICE9ICIvIiBhbmQgbm90IG9zLnBhdGguZXhpc3RzKG9zLnBhdGguam9pbihyb290LCAiLmdpdCIpKToKICAgIHJvb3QgPSBvcy5wYXRoLmRpcm5hbWUocm9vdCkKaWYgcm9vdCA9PSAiLyI6CiAgICByb290ID0gY3dkCnBhdGhzID0gW3AgZm9yIHAgaW4gKG9zLnBhdGguam9pbihyb290LCAic3JjIiksIHJvb3QpIGlmIG9zLnBhdGguaXNkaXIocCldCmVudiA9IGRpY3Qob3MuZW52aXJvbiwgUFlUSE9OUEFUSD1vcy5wYXRoc2VwLmpvaW4ocGF0aHMgKyAoW29zLmVudmlyb25bIlBZVEhPTlBBVEgiXV0gaWYgb3MuZW52aXJvbi5nZXQoIlBZVEhPTlBBVEgiKSBlbHNlIFtdKSksCiAgICAgICAgICAgUFlUSE9ORE9OVFdSSVRFQllURUNPREU9IjEiKQp0cnk6CiAgICByID0gc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCAqc3lzLmFyZ3ZbMTpdXSwgZW52PWVudiwgdGltZW91dD0xMjApCiAgICBjb2RlID0gci5yZXR1cm5jb2RlCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkOgogICAgcHJpbnQoIlRJTUVPVVQgYWZ0ZXIgMTIwcyIpCiAgICBjb2RlID0gMTI0CnByaW50KGYiW2V4aXQgY29kZSB7Y29kZX1dIikKc3lzLmV4aXQoY29kZSkK", "skills/toolkit/scripts/rt.py": "IiIiRmluZCB0ZXN0IGZpbGVzIG1vc3QgbGlrZWx5IHRvIGV4ZXJjaXNlIGEgc291cmNlIGZpbGUgb3IgbW9kdWxlLgoKcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFX09SX0RPVFRFRF9NT0RVTEUgWy4uLl0KIiIiCmltcG9ydCBwYXRobGliCmltcG9ydCByZQppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyLCBpc190ZXN0X3BhdGgsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCnJvb3QgPSByZXBvX3Jvb3QoKQp0ZXN0cyA9IFtmcCBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPVRydWUsIGluY2x1ZGVfZG9jcz1GYWxzZSkKICAgICAgICAgaWYgaXNfdGVzdF9wYXRoKHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKSkgYW5kIGZwLm5hbWUgIT0gImNvbmZ0ZXN0LnB5Il0KZm9yIHRhcmdldCBpbiBzeXMuYXJndlsxOl06CiAgICBwID0gcGF0aGxpYi5QYXRoKHRhcmdldCkKICAgIGlmIHAuc3VmZml4ID09ICIucHkiOgogICAgICAgIHBhcnRzID0gbGlzdChwLndpdGhfc3VmZml4KCIiKS5wYXJ0cykKICAgICAgICBpZiBwYXJ0cyBhbmQgcGFydHNbMF0gPT0gInNyYyI6CiAgICAgICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICAgICAgaWYgcGFydHMgYW5kIHBhcnRzWy0xXSA9PSAiX19pbml0X18iOgogICAgICAgICAgICBwYXJ0cyA9IHBhcnRzWzotMV0KICAgICAgICBtb2QgPSAiLiIuam9pbihwYXJ0cykKICAgIGVsc2U6CiAgICAgICAgbW9kID0gdGFyZ2V0CiAgICBzdGVtID0gbW9kLnNwbGl0KCIuIilbLTFdIGlmIG1vZCBlbHNlIHAuc3RlbQogICAgcGtnID0gbW9kLnJzcGxpdCgiLiIsIDEpWzBdIGlmICIuIiBpbiBtb2QgZWxzZSAiIgogICAgcGF0cyA9IFtyZS5jb21waWxlKHJmIl5ccyooZnJvbVxzK3tyZS5lc2NhcGUobW9kKX1ccytpbXBvcnR8aW1wb3J0XHMre3JlLmVzY2FwZShtb2QpfVxiKSIsIHJlLk0pXQogICAgaWYgcGtnOgogICAgICAgIHBhdHMuYXBwZW5kKHJlLmNvbXBpbGUocmYiXlxzKmZyb21ccyt7cmUuZXNjYXBlKHBrZyl9XHMraW1wb3J0XHMrW15cbl0qXGJ7cmUuZXNjYXBlKHN0ZW0pfVxiIiwgcmUuTSkpCiAgICBzY29yZWQgPSBbXQogICAgZm9yIGZwIGluIHRlc3RzOgogICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgcywgd2h5ID0gMCwgW10KICAgICAgICBuYW1lID0gZnAuc3RlbS5sb3dlcigpCiAgICAgICAgaWYgc3RlbSBhbmQgc3RlbS5sb3dlcigpIGluIG5hbWU6CiAgICAgICAgICAgIHMgKz0gMwogICAgICAgICAgICB3aHkuYXBwZW5kKCJuYW1lIikKICAgICAgICBzcmMgPSByZWFkKGZwKQogICAgICAgIGlmIGFueShweC5zZWFyY2goc3JjKSBmb3IgcHggaW4gcGF0cyk6CiAgICAgICAgICAgIHMgKz0gNAogICAgICAgICAgICB3aHkuYXBwZW5kKCJpbXBvcnRzIikKICAgICAgICBlbGlmIHN0ZW0gYW5kIGxlbihzdGVtKSA+IDMgYW5kIHJlLnNlYXJjaChyZiJcYntyZS5lc2NhcGUoc3RlbSl9XGIiLCBzcmMpOgogICAgICAgICAgICBzICs9IDEKICAgICAgICAgICAgd2h5LmFwcGVuZCgibWVudGlvbnMiKQogICAgICAgIGlmIHM6CiAgICAgICAgICAgIHNjb3JlZC5hcHBlbmQoKHMsIHIsICIsIi5qb2luKHdoeSkpKQogICAgc2NvcmVkLnNvcnQoa2V5PWxhbWJkYSB4OiAoLXhbMF0sIHhbMV0pKQogICAgcHJpbnQoZiI9PSB0ZXN0cyBmb3Ige3RhcmdldH0gKG1vZHVsZSB7bW9kIG9yICc/J30pOiIpCiAgICBmb3Igcywgciwgd2h5IGluIHNjb3JlZFs6OF06CiAgICAgICAgcHJpbnQoZiIgIHtyfSAgW3t3aHl9XSIpCiAgICBpZiBub3Qgc2NvcmVkOgogICAgICAgIHByaW50KCIgIG5vbmUgZm91bmQ7IHRyeTogcHl0aG9uMyAuZzRhL3MucHkgU1RFTSAtLXRlc3RzIikKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/s.py": "IiIiU2VhcmNoIGNvZGUgd2l0aCBhIFB5dGhvbiByZWdleC4gRGVmYXVsdDogc291cmNlIC5weSBmaWxlcywgc2tpcHBpbmcgdGVzdHMvZG9jcy4KCnB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF0gWy1pXSBbLW4gTUFYXSBbLUMgQ09OVEVYVF0KIiIiCmltcG9ydCBhcmdwYXJzZQppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciwgVEVYVF9FWFQsIENPREVfRVhULCBjbGlwLCBpdGVyX2ZpbGVzLCByZWFkLCByZWwsIHJlcG9fcm9vdCAgIyBub3FhOiBFNDAyCgphcCA9IGFyZ3BhcnNlLkFyZ3VtZW50UGFyc2VyKCkKYXAuYWRkX2FyZ3VtZW50KCJwYXR0ZXJuIikKYXAuYWRkX2FyZ3VtZW50KCJwYXRocyIsIG5hcmdzPSIqIikKYXAuYWRkX2FyZ3VtZW50KCItLXRlc3RzIiwgYWN0aW9uPSJzdG9yZV90cnVlIiwgaGVscD0iaW5jbHVkZSB0ZXN0IGZpbGVzIikKYXAuYWRkX2FyZ3VtZW50KCItLWFsbCIsIGFjdGlvbj0ic3RvcmVfdHJ1ZSIsIGhlbHA9ImluY2x1ZGUgdGVzdHMsIGRvY3MgYW5kIG5vbi1QeXRob24gdGV4dCBmaWxlcyIpCmFwLmFkZF9hcmd1bWVudCgiLWkiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi1uIiwgdHlwZT1pbnQsIGRlZmF1bHQ9NDApCmFwLmFkZF9hcmd1bWVudCgiLUMiLCB0eXBlPWludCwgZGVmYXVsdD0wKQphID0gYXAucGFyc2VfYXJncygpCnRyeToKICAgIHJ4ID0gcmUuY29tcGlsZShhLnBhdHRlcm4sIHJlLkkgaWYgYS5pIGVsc2UgMCkKZXhjZXB0IHJlLmVycm9yOgogICAgcnggPSByZS5jb21waWxlKHJlLmVzY2FwZShhLnBhdHRlcm4pLCByZS5JIGlmIGEuaSBlbHNlIDApCnJvb3QgPSByZXBvX3Jvb3QoKQpoaXRzLCBmaWxlc19oaXQsIHNob3duID0gMCwge30sIDAKb3V0ID0gW10KZm9yIGZwIGluIGl0ZXJfZmlsZXMocm9vdCwgYS5wYXRocyBvciBOb25lLCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMgb3IgYS5hbGwsIGluY2x1ZGVfZG9jcz1hLmFsbCwKICAgICAgICAgICAgICAgICAgICAgZXh0cz1URVhUX0VYVCBpZiBhLmFsbCBlbHNlIENPREVfRVhUKToKICAgIGxpbmVzID0gcmVhZChmcCkuc3BsaXRsaW5lcygpCiAgICBmb3IgaSwgbGluZSBpbiBlbnVtZXJhdGUobGluZXMpOgogICAgICAgIGlmIHJ4LnNlYXJjaChsaW5lKToKICAgICAgICAgICAgaGl0cyArPSAxCiAgICAgICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgICAgIGZpbGVzX2hpdFtyXSA9IGZpbGVzX2hpdC5nZXQociwgMCkgKyAxCiAgICAgICAgICAgIGlmIHNob3duIDwgYS5uOgogICAgICAgICAgICAgICAgc2hvd24gKz0gMQogICAgICAgICAgICAgICAgaWYgYS5DOgogICAgICAgICAgICAgICAgICAgIGxvLCBoaSA9IG1heCgwLCBpIC0gYS5DKSwgbWluKGxlbihsaW5lcyksIGkgKyBhLkMgKyAxKQogICAgICAgICAgICAgICAgICAgIG91dC5hcHBlbmQoZiJ7cn06e2kgKyAxfToiKQogICAgICAgICAgICAgICAgICAgIG91dCArPSBbZiIgIHtqICsgMTo+NX17Jz4nIGlmIGogPT0gaSBlbHNlICcgJ30ge2NsaXAobGluZXNbal0sIDE2MCl9IiBmb3IgaiBpbiByYW5nZShsbywgaGkpXQogICAgICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYie3J9OntpICsgMX06IHtjbGlwKGxpbmUuc3RyaXAoKSwgMTgwKX0iKQpwcmludCgiXG4iLmpvaW4ob3V0KSBpZiBvdXQgZWxzZSBmIm5vIG1hdGNoZXMgZm9yIHthLnBhdHRlcm4hcn0iICsgKCIiIGlmIChhLnRlc3RzIG9yIGEuYWxsKSBlbHNlICIgKHRlc3RzL2RvY3Mgc2tpcHBlZDsgdHJ5IC0tYWxsKSIpKQppZiBoaXRzID4gc2hvd246CiAgICB0b3AgPSBzb3J0ZWQoZmlsZXNfaGl0Lml0ZW1zKCksIGtleT1sYW1iZGEga3Y6IC1rdlsxXSlbOjEwXQogICAgcHJpbnQoZiIuLi4ge2hpdHMgLSBzaG93bn0gbW9yZSBoaXRzICh7aGl0c30gdG90YWwgaW4ge2xlbihmaWxlc19oaXQpfSBmaWxlcykuIFRvcCBmaWxlczogIiArCiAgICAgICAgICAiLCAiLmpvaW4oZiJ7Zn0oe2N9KSIgZm9yIGYsIGMgaW4gdG9wKSkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/t.py": "IiIiUnVuIHB5dGVzdCBvbiBhIHRhcmdldCBhbmQgcHJpbnQgYSBjb21wYWN0IHN1bW1hcnkgKGZhaWx1cmVzIHdpdGggc2hvcnQgdHJhY2ViYWNrcykuCgpweXRob24zIC5nNGEvdC5weSBUQVJHRVQgW1RBUkdFVCAuLi5dIFstayBFWFBSXSBbLS10aW1lb3V0IFNFQ10gWy0tYWxsLWZhaWx1cmVzXQpOZXZlciBydW4gdGhlIHdob2xlIHN1aXRlOiBhbHdheXMgcGFzcyBhIHRlc3QgZmlsZSwgZGlyZWN0b3J5LCBvciBub2RlIGlkLgoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhdGV4aXQKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IG9zCmltcG9ydCByZQppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyICAjIG5vcWE6IEU0MDIKYXRleGl0LnJlZ2lzdGVyKGNsYWltX2Jhbm5lcikKYXAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcigpCmFwLmFkZF9hcmd1bWVudCgidGFyZ2V0cyIsIG5hcmdzPSIrIikKYXAuYWRkX2FyZ3VtZW50KCItayIsIGRlZmF1bHQ9Tm9uZSkKYXAuYWRkX2FyZ3VtZW50KCItLXRpbWVvdXQiLCB0eXBlPWludCwgZGVmYXVsdD0xNTApCmFwLmFkZF9hcmd1bWVudCgiLS1hbGwtZmFpbHVyZXMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphID0gYXAucGFyc2VfYXJncygpCmNtZCA9IFtzeXMuZXhlY3V0YWJsZSwgIi1tIiwgInB5dGVzdCIsICphLnRhcmdldHMsICItcSIsICItLXRiPXNob3J0IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiLCAiLS1tYXhmYWlsPTEwIiwKICAgICAgICItcmZFIiwgIi0tY29sb3I9bm8iXQppZiBhLms6CiAgICBjbWQgKz0gWyItayIsIGEua10KZW52ID0gZGljdChvcy5lbnZpcm9uLCBQWVRIT05ET05UV1JJVEVCWVRFQ09ERT0iMSIpCiMgSW5zaWRlIGEgc29sdmVyIHdvcmt0cmVlICgvd29ya3NwYWNlLy53TikgbWFrZSB0aGF0IGNvcHkgb2YgdGhlIHBhY2thZ2Ugd2luIG92ZXIgdGhlIGVkaXRhYmxlIGluc3RhbGwgb2YgdGhlIHJvb3QuCmN3ZCA9IG9zLnBhdGgucmVhbHBhdGgob3MuZ2V0Y3dkKCkpCnJvb3QgPSBjd2QKd2hpbGUgcm9vdCAhPSAiLyIgYW5kIG5vdCBvcy5wYXRoLmV4aXN0cyhvcy5wYXRoLmpvaW4ocm9vdCwgIi5naXQiKSk6CiAgICByb290ID0gb3MucGF0aC5kaXJuYW1lKHJvb3QpCmlmIG9zLnBhdGguaXNmaWxlKG9zLnBhdGguam9pbihyb290LCAiLmdpdCIpKTogICAjIGEgZ2l0IHdvcmt0cmVlIGhhcyBhIC5naXQgKmZpbGUqCiAgICBleHRyYSA9IFtwIGZvciBwIGluIChvcy5wYXRoLmpvaW4ocm9vdCwgInNyYyIpLCByb290KSBpZiBvcy5wYXRoLmlzZGlyKHApXQogICAgZW52WyJQWVRIT05QQVRIIl0gPSBvcy5wYXRoc2VwLmpvaW4oZXh0cmEgKyAoW2VudlsiUFlUSE9OUEFUSCJdXSBpZiBlbnYuZ2V0KCJQWVRIT05QQVRIIikgZWxzZSBbXSkpCnRyeToKICAgIHAgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD1hLnRpbWVvdXQsIGVudj1lbnYpCiAgICBvdXQsIGNvZGUgPSBwLnN0ZG91dCArICgiXG4iICsgcC5zdGRlcnIgaWYgcC5zdGRlcnIuc3RyaXAoKSBlbHNlICIiKSwgcC5yZXR1cm5jb2RlCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkIGFzIGU6CiAgICBvdXQgPSAoZS5zdGRvdXQgb3IgYiIiKS5kZWNvZGUoZXJyb3JzPSJyZXBsYWNlIikgaWYgaXNpbnN0YW5jZShlLnN0ZG91dCwgYnl0ZXMpIGVsc2UgKGUuc3Rkb3V0IG9yICIiKQogICAgcHJpbnQoZiJUSU1FT1VUIGFmdGVyIHthLnRpbWVvdXR9cyAobmFycm93IHRoZSB0YXJnZXQgd2l0aCAtayBvciBhIG5vZGUgaWQpLiBQYXJ0aWFsIG91dHB1dCB0YWlsOiIpCiAgICBwcmludCgiXG4iLmpvaW4ob3V0LnNwbGl0bGluZXMoKVstMjU6XSkpCiAgICBzeXMuZXhpdCgxMjQpCmxpbmVzID0gb3V0LnNwbGl0bGluZXMoKQpzdW1tYXJ5ID0gW2xuIGZvciBsbiBpbiBsaW5lcyBpZiByZS5zZWFyY2gociJcYihwYXNzZWR8ZmFpbGVkfGVycm9yfGVycm9yc3xubyB0ZXN0cyByYW58c2tpcHBlZClcYiIsIGxuKQogICAgICAgICAgIGFuZCBsbi5zdHJpcCgpLnN0YXJ0c3dpdGgoKCI9IiwgIkZBSUxFRCIsICJFUlJPUiIpKSBpcyBGYWxzZV0KdGFpbCA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgcmUubWF0Y2gociJePSsgLioocGFzc2VkfGZhaWxlZHxlcnJvcnxubyB0ZXN0cyByYW4pLiogPSskIiwgbG4pXQpmYWlscyA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgbG4uc3RhcnRzd2l0aCgoIkZBSUxFRCAiLCAiRVJST1IgIikpXQpwcmludChmImV4aXQ9e2NvZGV9IHwgIiArICh0YWlsWy0xXS5zdHJpcCgiPSAiKSBpZiB0YWlsIGVsc2UgKHN1bW1hcnlbLTFdIGlmIHN1bW1hcnkgZWxzZSAibm8gc3VtbWFyeSBsaW5lIikpKQppZiBjb2RlIGluICgwLCA1KToKICAgIGlmIGNvZGUgPT0gNToKICAgICAgICBwcmludCgibm8gdGVzdHMgY29sbGVjdGVkOiBjaGVjayB0aGUgdGFyZ2V0IHBhdGggLyAtayBleHByZXNzaW9uIikKICAgIHN5cy5leGl0KGNvZGUpCmZvciBmIGluIGZhaWxzWzoxNV06CiAgICBwcmludChmWzoyMjBdKQojIHNob3J0IHRyYWNlYmFja3M6IHRoZSAnX19fIHRlc3RfbmFtZSBfX18nIHNlY3Rpb25zLCBjYXBwZWQKYmxvY2tzLCBjdXIgPSBbXSwgW10KZm9yIGxuIGluIGxpbmVzOgogICAgaWYgcmUubWF0Y2gociJeX3szLH0gLisgX3szLH0kIiwgbG4pOgogICAgICAgIGlmIGN1cjoKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgY3VyID0gW2xuXQogICAgZWxpZiBjdXI6CiAgICAgICAgaWYgcmUubWF0Y2gociJeKD0rIHNob3J0IHRlc3Qgc3VtbWFyeXw9KyB3YXJuaW5ncyBzdW1tYXJ5KSIsIGxuKToKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgICAgIGN1ciA9IFtdCiAgICAgICAgZWxzZToKICAgICAgICAgICAgY3VyLmFwcGVuZChsbikKaWYgY3VyOgogICAgYmxvY2tzLmFwcGVuZChjdXIpCmxpbWl0ID0gNiBpZiBhLmFsbF9mYWlsdXJlcyBlbHNlIDIKZm9yIGIgaW4gYmxvY2tzWzpsaW1pdF06CiAgICBib2R5ID0gW3ggZm9yIHggaW4gYiBpZiB4LnN0cmlwKCldCiAgICBpZiBsZW4oYm9keSkgPiAyODoKICAgICAgICBib2R5ID0gYm9keVs6Nl0gKyBbIiAgICAuLi4iXSArIGJvZHlbLTIxOl0KICAgIHByaW50KCJcbiIuam9pbih4WzoyMDBdIGZvciB4IGluIGJvZHkpKQppZiBsZW4oYmxvY2tzKSA+IGxpbWl0OgogICAgcHJpbnQoZiIuLi4ge2xlbihibG9ja3MpIC0gbGltaXR9IG1vcmUgZmFpbHVyZSBibG9ja3MgKHVzZSAtLWFsbC1mYWlsdXJlcyBvciAtaykiKQppZiBub3QgYmxvY2tzIGFuZCBjb2RlIG5vdCBpbiAoMCwgNSk6CiAgICBwcmludCgiXG4iLmpvaW4obGluZXNbLTMwOl0pKQpzeXMuZXhpdChjb2RlKQo=", "sub_agents/main.yaml": "bmFtZTogbGVhZAptb2RlbDogZ2VtbWEtNC1lNGItaXQtcWF0LXc0YTE2LWN0Cmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL2xlYWQubWQKZGlzYWxsb3dfdHJhbnNmZXJfdG9fcGFyZW50OiB0cnVlCmRpc2FsbG93X3RyYW5zZmVyX3RvX3BlZXJzOiB0cnVlCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSB3cml0ZV9maWxlCiAgLSBnZXRfc3RhdHVzCiAgLSBzdWJtaXRfcGF0Y2gKICAtIGFnZW50X3Rvb2w6CiAgICAgIGNvbmZpZ19wYXRoOiBzb2x2ZXJzLnlhbWwKICAgICAgc2tpcF9zdW1tYXJpemF0aW9uOiBmYWxzZQpnZW5lcmF0ZV9jb250ZW50X2NvbmZpZzogIWluY2x1ZGUgLi4vY29uZmlncy9sZWFkX3NhbXBsaW5nLnlhbWwK", "sub_agents/setup.yaml": "bmFtZTogc2V0dXAKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdAppbnN0cnVjdGlvbjogIWluY2x1ZGUgLi4vcHJvbXB0cy9zZXR1cC5tZApkaXNhbGxvd190cmFuc2Zlcl90b19wYXJlbnQ6IHRydWUKZGlzYWxsb3dfdHJhbnNmZXJfdG9fcGVlcnM6IHRydWUKc2tpbGxzOgogIC0gc2tpbGxzL3Rvb2xraXQKZ2VuZXJhdGVfY29udGVudF9jb25maWc6ICFpbmNsdWRlIC4uL2NvbmZpZ3Mvc2V0dXBfc2FtcGxpbmcueWFtbAo=", "sub_agents/solver_1.yaml": "bmFtZTogc29sdmVyXzEKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdApkZXNjcmlwdGlvbjogSW5kZXBlbmRlbnQgc29sdmVyIGF0dGVtcHQgMSBpbiB3b3JrdHJlZSAudzEuCmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL3NvbHZlcl8xLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSBnZXRfc3RhdHVzCmdlbmVyYXRlX2NvbnRlbnRfY29uZmlnOiAhaW5jbHVkZSAuLi9jb25maWdzL3NvbHZlcl8xX3NhbXBsaW5nLnlhbWwK", "sub_agents/solver_2.yaml": "bmFtZTogc29sdmVyXzIKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdApkZXNjcmlwdGlvbjogSW5kZXBlbmRlbnQgc29sdmVyIGF0dGVtcHQgMiBpbiB3b3JrdHJlZSAudzIuCmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL3NvbHZlcl8yLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSBnZXRfc3RhdHVzCmdlbmVyYXRlX2NvbnRlbnRfY29uZmlnOiAhaW5jbHVkZSAuLi9jb25maWdzL3NvbHZlcl8yX3NhbXBsaW5nLnlhbWwK", "sub_agents/solver_3.yaml": "bmFtZTogc29sdmVyXzMKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdApkZXNjcmlwdGlvbjogSW5kZXBlbmRlbnQgc29sdmVyIGF0dGVtcHQgMyBpbiB3b3JrdHJlZSAudzMuCmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL3NvbHZlcl8zLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSBnZXRfc3RhdHVzCmdlbmVyYXRlX2NvbnRlbnRfY29uZmlnOiAhaW5jbHVkZSAuLi9jb25maWdzL3NvbHZlcl8zX3NhbXBsaW5nLnlhbWwK", "sub_agents/solvers.yaml": "YWdlbnRfY2xhc3M6IFBhcmFsbGVsQWdlbnQKbmFtZTogc29sdmVycwpkZXNjcmlwdGlvbjogUnVucyAzIGluZGVwZW5kZW50IHNvbHZlciBhdHRlbXB0cyBpbiBwYXJhbGxlbCwgZWFjaCBpbiBpdHMgb3duIHByaXZhdGUgY29weSBvZiB0aGUgcmVwb3NpdG9yeS4gQ2FsbCBpdCBvbmNlIHdpdGggcmVxdWVzdD0nU29sdmUgdGhlIGlzc3VlLic7IGl0IHJldHVybnMgd2hlbiBhbGwgc29sdmVycyBmaW5pc2guCnN1Yl9hZ2VudHM6CiAgLSBjb25maWdfcGF0aDogc29sdmVyXzEueWFtbAogIC0gY29uZmlnX3BhdGg6IHNvbHZlcl8yLnlhbWwKICAtIGNvbmZpZ19wYXRoOiBzb2x2ZXJfMy55YW1sCg=="}}')
MOCK_SOURCE = '#!/usr/bin/env python3\n"""OpenAI-compatible mock model server for CPU tests of agent mechanics (no GPU).\n\nPolicies (choose with --policy):\n  gold     : find the task from the prompt, apply its gold patch via run_command, then submit_patch, then stop.\n  script   : replay a JSON list of steps from --script (each step: {"tool": name, "args": {...}} or {"text": "..."}),\n             one step per model call per conversation (keyed by the first user message).\nUsage: python3 tools/mock_llm.py --port 8011 --policy gold --tasks /kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl\n"""\n\nfrom __future__ import annotations\n\nimport argparse\nimport hashlib\nimport itertools\nimport json\nimport os\nimport re\nimport threading\nimport time\nfrom http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\nLOCK = threading.Lock()\nCOUNTER = itertools.count(1)\nSTATE: dict = {}\nLOG: list = []\n\n\ndef first_user_text(messages: list) -> str:\n    for m in messages:\n        if m.get("role") == "user":\n            c = m.get("content")\n            if isinstance(c, list):\n                return " ".join(p.get("text", "") for p in c if isinstance(p, dict))\n            return c or ""\n    return ""\n\n\ndef n_assistant_turns(messages: list) -> int:\n    return sum(1 for m in messages if m.get("role") == "assistant")\n\n\ndef tool_call(name: str, args: dict) -> dict:\n    return {"id": f"call_{next(COUNTER)}", "type": "function",\n            "function": {"name": name, "arguments": json.dumps(args)}}\n\n\ndef all_text(messages: list) -> str:\n    out = []\n    for m in messages:\n        c = m.get("content")\n        if isinstance(c, list):\n            out += [p.get("text", "") for p in c if isinstance(p, dict)]\n        elif isinstance(c, str):\n            out.append(c)\n    return "\\n".join(out)\n\n\ndef role_of(messages: list) -> tuple[str, str]:\n    sys_txt = " ".join(m.get("content") or "" for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str))\n    m = re.search(r"You are solver (\\d+)", sys_txt)\n    if m:\n        return "solver", m.group(1)\n    if "You are the lead engineer" in sys_txt:\n        return "lead", ""\n    if "You prepare the workspace" in sys_txt:\n        return "setup", ""\n    if "You are the planner" in sys_txt:\n        return "planner", ""\n    if "You are the reviewer" in sys_txt:\n        return "reviewer", ""\n    return "single", ""\n\n\ndef subst(obj, k: str):\n    if isinstance(obj, str):\n        return obj.replace("{K}", k)\n    if isinstance(obj, list):\n        return [subst(x, k) for x in obj]\n    if isinstance(obj, dict):\n        return {a: subst(b, k) for a, b in obj.items()}\n    return obj\n\n\nclass Policy:\n    def __init__(self, args):\n        self.args = args\n        self.tasks = []\n        if args.tasks:\n            self.tasks = [json.loads(x) for x in open(args.tasks)]\n        self.script = json.load(open(args.script)) if args.script else []\n\n    def gold(self, messages: list) -> dict:\n        prompt = first_user_text(messages)\n        task = next((t for t in self.tasks if t["problem_statement"].strip()[:200] in prompt), None)\n        k = n_assistant_turns(messages)\n        if task is None:\n            return {"content": "I could not identify the task."}\n        if k == 0:\n            cmd = ("cd /workspace && git apply --whitespace=nowarn <<\'G4A_EOF\'\\n" + task["patch"] +\n                   ("" if task["patch"].endswith("\\n") else "\\n") + "G4A_EOF\\ngit status --short | head -20")\n            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}\n        if k == 1:\n            return {"tool_calls": [tool_call("submit_patch", {})]}\n        return {"content": "Patch submitted."}\n\n    def scripted(self, messages: list) -> dict:\n        k = n_assistant_turns(messages)\n        if k < len(self.script):\n            step = self.script[k]\n            if "tool" in step:\n                return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}\n            if "tools" in step:\n                return {"tool_calls": [tool_call(t["tool"], t.get("args", {})) for t in step["tools"]]}\n            return {"content": step.get("text", "")}\n        return {"content": "Done."}\n\n    def scriptgold(self, messages: list) -> dict:\n        k = n_assistant_turns(messages)\n        if k < len(self.script):\n            return self.scripted(messages)\n        shifted = [m for m in messages if m.get("role") != "assistant"] + [{"role": "assistant"}] * (k - len(self.script))\n        return self.gold(shifted)\n\n    def find_task(self, messages: list):\n        txt = all_text(messages)\n        return next((t for t in self.tasks if t["problem_statement"].strip()[:200] in txt), None)\n\n    def roles(self, messages: list) -> dict:\n        role, k = role_of(messages)\n        steps = (self.script.get(role + k) or self.script.get(role, [])) if isinstance(self.script, dict) else []\n        i = n_assistant_turns(messages)\n        if i >= len(steps):\n            return {"content": "Done."}\n        step = subst(steps[i], k)\n        if "gold_in" in step:\n            task = self.find_task(messages)\n            if task is None:\n                return {"content": "no task"}\n            d = step["gold_in"]\n            cmd = (f"cd /workspace/{d} && git apply --whitespace=nowarn <<\'G4A_EOF\'\\n" + task["patch"] +\n                   ("" if task["patch"].endswith("\\n") else "\\n") + "G4A_EOF\\ngit status --short | head -5")\n            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}\n        if "tool" in step:\n            return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}\n        return {"content": step.get("text", "")}\n\n    def respond(self, body: dict) -> dict:\n        messages = body.get("messages", [])\n        pol = self.args.policy\n        if pol == "roles":\n            time.sleep(float(getattr(self.args, "delay", 0) or 0))\n            role, k = role_of(messages)\n            if os.environ.get("G4A_MOCK_DUMP") and n_assistant_turns(messages) == 0 and role in ("single", "lead"):\n                with open(os.environ["G4A_MOCK_DUMP"], "a") as f:\n                    f.write(json.dumps({"role": role, "messages": messages, "tools": [t.get("function", {}).get("name") for t in body.get("tools", [])]}) + "\\n")\n            t0 = time.time()\n            out = self.roles(messages)\n            msg = {"role": "assistant", "content": out.get("content")}\n            if out.get("tool_calls"):\n                msg["tool_calls"] = out["tool_calls"]\n            with LOCK:\n                LOG.append({"t": round(time.time(), 2), "role": role + k, "turn": n_assistant_turns(messages),\n                            "reply": (out.get("tool_calls") or [{}])[0].get("function", {}).get("name") or out.get("content")})\n            return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": "mock",\n                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if out.get("tool_calls") else "stop"}],\n                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}\n        out = self.gold(messages) if pol == "gold" else (self.scriptgold(messages) if pol == "scriptgold" else self.scripted(messages))\n        msg = {"role": "assistant", "content": out.get("content")}\n        finish = "stop"\n        if out.get("tool_calls"):\n            msg["tool_calls"] = out["tool_calls"]\n            finish = "tool_calls"\n        with LOCK:\n            LOG.append({"n_messages": len(messages), "reply": msg,\n                        "conv": hashlib.sha1(first_user_text(messages).encode()).hexdigest()[:8]})\n        return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": body.get("model", "mock"),\n                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],\n                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}\n\n\ndef make_handler(policy: Policy):\n    class H(BaseHTTPRequestHandler):\n        def log_message(self, *a):  # quiet\n            pass\n\n        def _send(self, code: int, obj: dict) -> None:\n            data = json.dumps(obj).encode()\n            self.send_response(code)\n            self.send_header("Content-Type", "application/json")\n            self.send_header("Content-Length", str(len(data)))\n            self.end_headers()\n            self.wfile.write(data)\n\n        def do_GET(self):\n            if self.path.rstrip("/").endswith("/models"):\n                self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})\n            elif self.path.rstrip("/").endswith("/log"):\n                self._send(200, {"log": LOG})\n            else:\n                self._send(404, {"error": "not found"})\n\n        def do_POST(self):\n            n = int(self.headers.get("Content-Length", 0))\n            body = json.loads(self.rfile.read(n) or b"{}")\n            if self.path.rstrip("/").endswith("/chat/completions"):\n                self._send(200, policy.respond(body))\n            else:\n                self._send(404, {"error": "not found"})\n\n    return H\n\n\ndef serve(port: int, policy: str = "gold", tasks: str | None = None, script: str | None = None,\n          delay: float = 0.0) -> ThreadingHTTPServer:\n    args = argparse.Namespace(policy=policy, tasks=tasks, script=script, delay=delay)\n    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Policy(args)))\n    threading.Thread(target=srv.serve_forever, daemon=True).start()\n    return srv\n\n\nif __name__ == "__main__":\n    ap = argparse.ArgumentParser()\n    ap.add_argument("--port", type=int, default=8011)\n    ap.add_argument("--policy", default="gold", choices=["gold", "script", "scriptgold", "roles"])\n    ap.add_argument("--tasks", default=None)\n    ap.add_argument("--script", default=None)\n    a = ap.parse_args()\n    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(Policy(a))).serve_forever()\n'

if __name__ == '__main__':
    main(RUN_CONFIG, BUNDLES)
