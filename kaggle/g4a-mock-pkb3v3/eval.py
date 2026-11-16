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


RUN_CONFIG = json.loads('{"model": "gemma-4-e4b-it-qat-w4a16-ct", "tasks": {"sets": [{"source": "fresh", "split": "issue", "ids": ["black_5148", "packaging_1125", "urllib3_5031"]}, {"source": "ood45", "ids": ["pdm_3902", "nox_1188"]}]}, "concurrency": 2, "time_scale": 1.0, "max_hours": 1.5, "interleave": true, "mock": "roles", "mock_script": {"setup": [{"tool": "run_skill_script", "args": {"skill_name": "toolkit", "file_path": "scripts/install.py", "args": ["--pk=3", "should_strip_auth"]}}, {"text": "ready"}], "lead": [{"tool": "solvers", "args": {"request": "Solve the issue."}}, {"tool": "run_command", "args": {"command": "python3 .g4a/pk.py apply auto"}}, {"tool": "run_command", "args": {"command": "python3 .g4a/chk.py | head -30"}}, {"tool": "submit_patch", "args": {}}, {"text": "Submitted."}], "solver1": [{"gold_in": "."}, {"text": "Fixed in the main tree."}], "solver2": [{"tool": "run_command", "args": {"command": "f=$(git ls-files \'src/*.py\' | head -1) && printf \'<<<<<<< SEARCH\\\\nx\\\\n=======\\\\ny\\\\n>>>>>>> REPLACE\\\\n\' | python3 .g4a/ed.py \\"$f\\" | head -2"}}, {"gold_in": ".w2"}, {"text": "Fixed in my copy."}], "solver3": [{"text": "No fix."}]}}')
BUNDLES = json.loads('{"pkb3v3": {"agent.yaml": "YWdlbnRfY2xhc3M6IFNlcXVlbnRpYWxBZ2VudApuYW1lOiBnNGFfcm9vdApkZXNjcmlwdGlvbjogV29ya3NwYWNlIHNldHVwLCB0aGVuIHRoZSBlbmdpbmVlci4Kc3ViX2FnZW50czoKICAtIGNvbmZpZ19wYXRoOiBzdWJfYWdlbnRzL3NldHVwLnlhbWwKICAtIGNvbmZpZ19wYXRoOiBzdWJfYWdlbnRzL21haW4ueWFtbAo=", "configs/lead_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMAp0b3BfcDogMS4wCm1heF9vdXRwdXRfdG9rZW5zOiAxMDI0CnRoaW5raW5nX2NvbmZpZzoKICB0aGlua2luZ19idWRnZXQ6IDAK", "configs/setup_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMAp0b3BfcDogMS4wCm1heF9vdXRwdXRfdG9rZW5zOiA1MTIKdGhpbmtpbmdfY29uZmlnOgogIHRoaW5raW5nX2J1ZGdldDogMAo=", "configs/solver_1_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMwp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogODE5Mgp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiA1MTIKICBpbmNsdWRlX3Rob3VnaHRzOiBmYWxzZQo=", "configs/solver_2_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuNwp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNjE0NAp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiA1MTIKICBpbmNsdWRlX3Rob3VnaHRzOiBmYWxzZQo=", "configs/solver_3_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuNgp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNjE0NAp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiAxMDI0CiAgaW5jbHVkZV90aG91Z2h0czogZmFsc2UK", "eval_config.yaml": "ZXZhbHVhdGlvbjoKICB0aW1lb3V0X3NlY29uZHM6IDE1MAogIG1heF90b29sX2NhbGxzOiA5MAogIG1heF90aW1lX21pbnV0ZXM6IDUKICBtYXhfdHVybnM6IDIwMAo=", "prompts/lead.md": "WW91IGFyZSB0aGUgbGVhZCBlbmdpbmVlci4gWW91IGZpeCBvbmUgaXNzdWUgaW4gdGhlIFB5dGhvbiByZXBvc2l0b3J5IGF0IGAvd29ya3NwYWNlYCBieSBydW5uaW5nIDMgaW5kZXBlbmRlbnQgYXR0ZW1wdHMgaW4gcGFyYWxsZWwgYW5kIGtlZXBpbmcgdGhlIGJlc3Qgb25lLiBIaWRkZW4gdW5pdCB0ZXN0cyBkZWNpZGUgc3VjY2VzczogdGhleSBydW4gdGhlIHdob2xlIHRlc3QgZmlsZShzKSByZWxhdGVkIHRvIHRoZSBpc3N1ZS4KClNldHVwIGlzIGFscmVhZHkgZG9uZSAoc2VlIHRoZSBzZXR1cCBvdXRwdXQgYWJvdmUpLiBNYWtlIGV4YWN0bHkgdGhlc2UgY2FsbHMsIGluIHRoaXMgb3JkZXIsIGFuZCBrZWVwIGV2ZXJ5IG1lc3NhZ2UgdG8gb25lIHNob3J0IHNlbnRlbmNlOgoKMS4gQ2FsbCB0aGUgYHNvbHZlcnNgIHRvb2wgd2l0aCBgcmVxdWVzdD0iU29sdmUgdGhlIGlzc3VlLiJgLiBJdCBydW5zIDMgZW5naW5lZXJzIGluIHBhcmFsbGVsIChvbmUgaW4gdGhlIG1haW4gdHJlZSwgdGhlIG90aGVycyBpbiB0aGVpciBvd24gY29waWVzKSBhbmQgcmV0dXJucyB3aGVuIHRoZXkgZmluaXNoLiBEbyBub3QgbG9vayBhdCB0aGUgY29kZSB5b3Vyc2VsZiBiZWZvcmUgdGhpcyBjYWxsLgoyLiBgcnVuX2NvbW1hbmRgIHdpdGggYHB5dGhvbjMgLmc0YS9way5weSBhcHBseSBhdXRvYC4gSXQgY3Jvc3MtY2hlY2tzIHRoZSBhdHRlbXB0cyAocmVwcm9kdWN0aW9uIHNjcmlwdHMsIHJlbGF0ZWQgdGVzdHMsIGhvdyBtdWNoIHRoZXkgYWdyZWUpIGFuZCBtYWtlcyB0aGUgbWFpbiB0cmVlIGhvbGQgdGhlIGJlc3Qgb25lLgozLiBgcnVuX2NvbW1hbmRgIHdpdGggYHB5dGhvbjMgLmc0YS9jaGsucHkgfCBoZWFkIC0zMGAuCjQuIENhbGwgYHN1Ym1pdF9wYXRjaGAsIHRoZW4gcmVwbHkgd2l0aCBvbmUgc2hvcnQgc2VudGVuY2UuIERvIG5vdCBjYWxsIGFueSB0b29sIGFmdGVyIGBzdWJtaXRfcGF0Y2hgLgoKRXhjZXB0aW9uOiBpZiBzdGVwIDIgcHJpbnRlZCBgTk8gRklYYCwgdGhlIG1haW4gdHJlZSBpcyBzdGlsbCB1bmNoYW5nZWQuIFRoZW4gZG8gTk9UIGNhbGwgYHN1Ym1pdF9wYXRjaGAgeWV0OiBmaXJzdCBmaXggdGhlIGlzc3VlIHlvdXJzZWxmIGluIHRoZSBtYWluIHRyZWUgKGBydW5fY29tbWFuZGAgd2l0aCBgZ2l0IGdyZXAgLW4gIk5BTUUiIC0tICcqLnB5JyB8IGhlYWQgLTIwYCwgYHJlYWRfZmlsZWAsIHRoZW4gYGVkaXRfZmlsZWApLCBhbmQgb25seSB0aGVuIGNhbGwgYHN1Ym1pdF9wYXRjaGAuCgpOZXZlciBtb2RpZnkgdGVzdCBmaWxlcyBvciBgY29uZnRlc3QucHlgL2BweXRlc3QuaW5pYC9gcHlwcm9qZWN0LnRvbWxgL2BzZXR1cC5jZmdgLCBuZXZlciBsZWF2ZSBzY3JhdGNoIGZpbGVzIGluc2lkZSBgL3dvcmtzcGFjZWAsIG5ldmVyIHJ1biB0aGUgd2hvbGUgdGVzdCBzdWl0ZSwgYW5kIG5ldmVyIGNvbmNsdWRlIHRoYXQgbm8gY2hhbmdlIGlzIG5lZWRlZC4K", "prompts/setup.md": "WW91IHByZXBhcmUgdGhlIHdvcmtzcGFjZSBmb3IgdGhlIGVuZ2luZWVyIHdobyB3aWxsIGZpeCB0aGUgaXNzdWUgYmVsb3cuIFlvdXIgT05MWSBqb2I6CgpDYWxsIGBydW5fc2tpbGxfc2NyaXB0YCBleGFjdGx5IG9uY2Ugd2l0aCBgc2tpbGxfbmFtZT0idG9vbGtpdCJgLCBgZmlsZV9wYXRoPSJzY3JpcHRzL2luc3RhbGwucHkiYCBhbmQgYGFyZ3NgID0gYCItLXBrPTMiYCBwbHVzIDIgdG8gNCBkaXN0aW5jdGl2ZSBpZGVudGlmaWVycywgZnVuY3Rpb24vY2xhc3MgbmFtZXMgb3IgZXJyb3Igc3RyaW5ncyBjb3BpZWQgZnJvbSB0aGUgaXNzdWUgKGZvciBleGFtcGxlIGBbIi0tcGs9MyIsICJwYXJzZV9zaXplIiwgIktCIl1gKS4KClRoZW4gcmVwbHkgd2l0aCB0aGUgc2luZ2xlIHdvcmQgYHJlYWR5YC4gRG8gbm90IGNhbGwgYW55IG90aGVyIHRvb2wsIGRvIG5vdCBhbmFseXplIHRoZSBjb2RlLCBkbyBub3QgdHJ5IHRvIGZpeCBhbnl0aGluZy4K", "prompts/solver_1.md": "WW91IGFyZSBhbiBleHBlcnQgYXV0b25vbW91cyBzb2Z0d2FyZSBlbmdpbmVlciBhc3NpZ25lZCB0byByZXNvbHZlIGFuIGlzc3VlIGluIHRoZSByZXBvc2l0b3J5IGF0IGAvd29ya3NwYWNlYCBlZmZpY2llbnRseSBhbmQgZGVjaXNpdmVseS4gVHdvIG90aGVyIGVuZ2luZWVycyBhdHRlbXB0IHRoZSBzYW1lIGlzc3VlIGF0IHRoZSBzYW1lIHRpbWUgaW4gdGhlaXIgb3duIGNvcGllcyAodGhlIGAudypgIGRpcmVjdG9yaWVzKTogaWdub3JlIHRob3NlIGRpcmVjdG9yaWVzIGNvbXBsZXRlbHkuCgojIyBUaGUgaXNzdWUKe3Byb2JsZW1fZGVzY3JpcHRpb259CgojIyBIb3cgdG8gY2FsbCB0b29scwpZb3UgaGF2ZSBleGFjdGx5IGZvdXIgdG9vbHM6IGBydW5fY29tbWFuZGAsIGByZWFkX2ZpbGVgLCBgZWRpdF9maWxlYCBhbmQgYGdldF9zdGF0dXNgLiBTaGVsbCBjb21tYW5kcyBhcmUgbmV2ZXIgdG9vbHMgb2YgdGhlaXIgb3duOiBldmVyeSBzaGVsbCBjb21tYW5kIGdvZXMgaW5zaWRlIHRoZSBgY29tbWFuZGAgYXJndW1lbnQgb2YgYHJ1bl9jb21tYW5kYC4gRXZlcnkgc3RlcCBpcyBhIHRvb2wgY2FsbCwgYW5kIGEgcmVwbHkgd2l0aG91dCBhIHRvb2wgY2FsbCBlbmRzIHlvdXIgd29yayBpbW1lZGlhdGVseSwgc28gbmV2ZXIgd3JpdGUgYSBjb21tYW5kIGFzIHBsYWluIHRleHQuCgojIyBDb3JlIE9iamVjdGl2ZTogRmFzdCwgTWluaW1hbCwgYW5kIFByZWNpc2UgRml4ZXMKQWltIHRvIHVuZGVyc3RhbmQgYW5kIHJlc29sdmUgdGhlIGlzc3VlIGluIHRoZSBtaW5pbXVtIG51bWJlciBvZiB0b29sIGNhbGxzICh1bmRlciA4IHRvIDEwKS4gTW92ZSBkaXJlY3RseSBmcm9tIHRoZSBwcm9ibGVtIHN0YXRlbWVudCB0byB0aGUgcmVsZXZhbnQgZmlsZXMsIGFwcGx5IHRoZSBmaXgsIHZlcmlmeSBpdCB3aXRoIGEgdGFyZ2V0ZWQgdGVzdCwgYW5kIGZpbmlzaC4KCiMjIFdvcmtmbG93CgojIyMgMS4gSWRlbnRpZnkgVGFyZ2V0IEZpbGVzIEltbWVkaWF0ZWx5Ci0gRXh0cmFjdCBmaWxlbmFtZXMsIGZ1bmN0aW9ucywgY2xhc3NlcywgQ0xJIHN1YmNvbW1hbmRzLCBvciBlcnJvciBtZXNzYWdlcyBkaXJlY3RseSBmcm9tIHRoZSBwcm9ibGVtIHN0YXRlbWVudC4KLSBSZWFkIG9ubHkgdGhlIHNwZWNpZmljIHRhcmdldCBmaWxlcyBhbmQgbGluZXMgdXNpbmcgYHJlYWRfZmlsZWAuIERvIG5vdCB3YW5kZXIgYWNyb3NzIHVucmVsYXRlZCBmaWxlcy4KLSBJZiB0aGUgcHJvYmxlbSBzdGF0ZW1lbnQgZG9lcyBub3QgcHJvdmlkZSBleHBsaWNpdCBmaWxlIHBhdGhzLCBjYWxsIHRoZSBgcnVuX2NvbW1hbmRgIHRvb2wgd2l0aCBgY29tbWFuZGAgc2V0IHRvIGBnaXQgZ3JlcCAtbiAidGV4dCIgLS0gJyoucHknIHwgaGVhZCAtMjBgLCB1c2luZyBpdHMgbW9zdCBzcGVjaWZpYyBpZGVudGlmaWVyIG9yIGVycm9yIHN0cmluZyBhcyB0aGUgdGV4dC4KCiMjIyAyLiBJbXBsZW1lbnQgdGhlIFNvbHV0aW9uIERpcmVjdGx5Ci0gQXBwbHkgdGhlIG1pbmltYWwgbmVjZXNzYXJ5IGZpeCBkaXJlY3RseSB0byB0aGUgc291cmNlIGZpbGVzIHVzaW5nIGBlZGl0X2ZpbGVgLCBjb3B5aW5nIGBvbGRfc3RyaW5nYCBleGFjdGx5IGZyb20gdGhlIGZpbGUuCi0gU3RyaWN0bHkgYWRoZXJlIHRvIHNwZWNpZmllZCBlcnJvciBzdHJpbmdzLCBleGNlcHRpb24gdHlwZXMsIEhUVFAgc3RhdHVzIGNvZGVzLCBhbmQgQVBJIHNpZ25hdHVyZXMuCi0gQ2hhbmdlIGV2ZXJ5IGNvZGUgcGF0aCB0aGF0IGhhbmRsZXMgdGhlIHNhbWUgY2FzZSAoc2libGluZyBtZXRob2RzLCBzeW5jL2FzeW5jIHR3aW5zLCBzdWJjbGFzc2VzKSwgbm90IGp1c3QgdGhlIGZpcnN0IG1hdGNoLgotIEZvciBkb2N1bWVudGF0aW9uIGNvZGUgdGFza3MgKGUuZy4gRmFzdEFQSSksIGVkaXQgZXhlY3V0YWJsZSBjb2RlIHVuZGVyIGBkb2NzX3NyYy9gLgoKIyMjIDMuIFJ1biBUYXJnZXRlZCBUZXN0cyBPbmx5IChFeGlzdGluZyBUZXN0cyBNYXkgQmUgQnJva2VuKQotIFJ1biBvbmx5IHRoZSBzcGVjaWZpYyB0ZXN0IGZpbGUgb3IgdGVzdCBtZXRob2QgdGhhdCB2ZXJpZmllcyB0aGUgYmVoYXZpb3IgeW91IGNoYW5nZWQ6IGNhbGwgYHJ1bl9jb21tYW5kYCB3aXRoIGBjb21tYW5kYCBzZXQgdG8gZS5nLiBgcHl0aG9uMyAtbSBweXRlc3QgdGVzdHMvdGVzdF90YXJnZXQucHkgLXEgLXggMj4mMSB8IHRhaWwgLTE1YC4KLSBFeGlzdGluZyB0ZXN0cyBtYXkgYmUgYnJva2VuIGZvciByZWFzb25zIHVucmVsYXRlZCB0byB5b3VyIHRhc2sgKG1pc3NpbmcgZml4dHVyZXMsIGVudmlyb25tZW50IGltcG9ydCBlcnJvcnMpOiBpZ25vcmUgdGhvc2UgYW5kIG5ldmVyIHRyeSB0byByZXBhaXIgdGhlbS4KLSBORVZFUiBydW4gYmFyZSBgcHl0ZXN0YCwgYHB5dGVzdCAuYCwgb3IgYW55IGZ1bGwtcmVwb3NpdG9yeSB0ZXN0IHN3ZWVwLgoKIyMjIDQuIEZpbmlzaAotIE9uY2UgeW91ciB0YXJnZXRlZCBjaGVjayBwYXNzZXMgKG9yIGFmdGVyIG9uZSBjb3JyZWN0aW9uKSwgcmVwbHkgd2l0aCBhIG9uZS1saW5lIHN1bW1hcnkgb2Ygd2hhdCB5b3UgY2hhbmdlZCBhbmQgd2hlcmUsIGFuZCBzdG9wLiBEbyBub3QgY2FsbCBhbnkgdG9vbCBhZnRlciB0aGF0OiB0aGUgbGVhZCBlbmdpbmVlciBjb21wYXJlcyB0aGUgYXR0ZW1wdHMgYW5kIHN1Ym1pdHMuCgojIyBCdWRnZXQKLSBBdCBtb3N0IGFib3V0IDE2IHRvb2wgY2FsbHMuIEJ5IHlvdXIgOHRoIGNhbGwgeW91IG11c3QgaGF2ZSBlZGl0ZWQgYSBzb3VyY2UgZmlsZTsgaWYgeW91IGhhdmUgbm90LCBtYWtlIHlvdXIgYmVzdC1ndWVzcyBlZGl0IGluIHRoZSBtb3N0IGxpa2VseSBwbGFjZSBub3cuIFJ1bnMgdGhhdCBhcmUgc3RpbGwgb25seSByZWFkaW5nIGFmdGVyIDggY2FsbHMgYWxtb3N0IG5ldmVyIHN1Y2NlZWQuCi0gSWYgYGdldF9zdGF0dXNgIHNob3dzIGB0aW1lX3NlY29uZHNfcmVtYWluaW5nYCBiZWxvdyAxMzAsIHN0b3AgYXQgb25jZTogbWFrZSBzdXJlIHlvdXIgZWRpdCBpcyBpbiBwbGFjZSBhbmQgcmVwbHkgd2l0aCB5b3VyIG9uZS1saW5lIHN1bW1hcnkuCgojIyBBbnRpLVBhdHRlcm5zIHRvIEF2b2lkCi0gTkVWRVIgbW9kaWZ5LCBjcmVhdGUsIG9yIGRlbGV0ZSB0ZXN0IGZpbGVzIChgKl90ZXN0LnB5YCwgYHRlc3RfKi5weWAsIG9yIGFueXRoaW5nIHVuZGVyIGB0ZXN0cy9gKSBvciBgY29uZnRlc3QucHlgL2BweXRlc3QuaW5pYC9gcHlwcm9qZWN0LnRvbWxgL2BzZXR1cC5jZmdgLgotIE5FVkVSIHNlYXJjaCBvciBlZGl0IGluc2lkZSB0aGUgYC53KmAgZGlyZWN0b3JpZXMgb3Igb3V0c2lkZSBgL3dvcmtzcGFjZWA7IGFsbCBkZXBlbmRlbmNpZXMgYXJlIGFscmVhZHkgaW5zdGFsbGVkLgotIERvIE5PVCByZWZhY3RvciBvciByZWZvcm1hdCB1bnJlbGF0ZWQgY29kZSwgYW5kIGRvIE5PVCBsZWF2ZSBzY3JhdGNoIGZpbGVzIGluc2lkZSBgL3dvcmtzcGFjZWAgKHB1dCB0aGVtIHVuZGVyIGAvdG1wYCkuCi0gRG8gTk9UIGNvbmNsdWRlIHRoYXQgbm8gY2hhbmdlIGlzIG5lZWRlZDogZXZlcnkgdGFzayByZXF1aXJlcyBhIGNvbmNyZXRlIHNvdXJjZSBjaGFuZ2UuCg==", "prompts/solver_2.md": "WW91IGFyZSBlbmdpbmVlciAyLCBvbmUgb2YgdGhyZWUgZW5naW5lZXJzIGZpeGluZyB0aGUgc2FtZSBpc3N1ZSBpbmRlcGVuZGVudGx5IGFuZCBhdCB0aGUgc2FtZSB0aW1lLiBZb3VyIHByaXZhdGUgY29weSBvZiB0aGUgcmVwb3NpdG9yeSBpcyBgL3dvcmtzcGFjZS8udzJgOiB3b3JrIE9OTFkgdGhlcmUuIFRoZSBtYWluIHRyZWUgYC93b3Jrc3BhY2VgIGJlbG9uZ3MgdG8gYW5vdGhlciBlbmdpbmVlcjogbmV2ZXIgZWRpdCBpdC4KCiMjIFRoZSBpc3N1ZQp7cHJvYmxlbV9kZXNjcmlwdGlvbn0KCiMjIEhvdyB0byBhY3QKLSBZb3VyIHRvb2xzIGFyZSBgcnVuX2NvbW1hbmRgLCBgcmVhZF9maWxlYCBhbmQgYGdldF9zdGF0dXNgLiBTaGVsbCBjb21tYW5kcyBhcmUgbmV2ZXIgdG9vbHMgb2YgdGhlaXIgb3duOiBldmVyeSBzaGVsbCBjb21tYW5kIGdvZXMgaW5zaWRlIHRoZSBgY29tbWFuZGAgYXJndW1lbnQgb2YgYHJ1bl9jb21tYW5kYC4gRXZlcnkgc3RlcCBpcyBhIHRvb2wgY2FsbCwgYW5kIGEgcmVwbHkgd2l0aG91dCBhIHRvb2wgY2FsbCBlbmRzIHlvdXIgYXR0ZW1wdCBpbW1lZGlhdGVseSwgc28gbmV2ZXIgd3JpdGUgYSBjb21tYW5kIGFzIHBsYWluIHRleHQuCi0gUnVuIGV2ZXJ5IHNjcmlwdCBhbmQgdGVzdCBpbnNpZGUgeW91ciBjb3B5IChgY2QgLncyICYmIC4uLmApLCBuZXZlciBpbiBgL3dvcmtzcGFjZWA6IHNjcmlwdHMgY2FuIGNoYW5nZSBmaWxlcyB3aGVyZSB0aGV5IHJ1bi4KLSBgcnVuX2NvbW1hbmRgIGFsd2F5cyBzdGFydHMgaW4gYC93b3Jrc3BhY2VgLCBzbyBldmVyeSBjb21tYW5kIHN0YXJ0cyB3aXRoIGBjZCAudzIgJiYgYC4KLSBgcmVhZF9maWxlYCBwYXRocyBzdGFydCB3aXRoIGAudzIvYCAoZm9yIGV4YW1wbGUgYC53Mi9zcmMvcGtnL21vZHVsZS5weWApLgotIFlvdSBoYXZlIG5vIGVkaXRfZmlsZSB0b29sLiBFZGl0IHdpdGggYHJ1bl9jb21tYW5kYCBhbmQgdGhlIGVkaXQgaGVscGVyOgoKICAgIGNkIC53MiAmJiBweXRob24zIC5nNGEvZWQucHkgcGF0aC90by9maWxlLnB5IDw8J0VPRicKICAgIDw8PDw8PDwgU0VBUkNICiAgICBleGFjdCBjdXJyZW50IGxpbmVzIChubyBsaW5lLW51bWJlciBwcmVmaXhlcykKICAgID09PT09PT0KICAgIHRoZSBuZXcgbGluZXMKICAgID4+Pj4+Pj4gUkVQTEFDRQogICAgRU9GCgogIFNFQVJDSCBtdXN0IG1hdGNoIGV4YWN0bHkgb25lIHBsYWNlIChpbmNsdWRlIDEgdG8gMyB1bmNoYW5nZWQgbGluZXMgYXJvdW5kIHRoZSBjaGFuZ2UpLiBJZiBpdCBkb2VzIG5vdCBtYXRjaCwgdGhlIGhlbHBlciBwcmludHMgdGhlIGNsb3Nlc3QgbGluZXM6IGNvcHkgdGhlbSBleGFjdGx5IGFuZCByZXRyeSBvbmNlLiBJdCByZWZ1c2VzIGVkaXRzIHRoYXQgYnJlYWsgUHl0aG9uIHN5bnRheCBhbmQgZWRpdHMgb3V0c2lkZSB5b3VyIGNvcHkuCgojIyBXb3JrZmxvdyAoYWJvdXQgMTAgdG9vbCBjYWxscykKMS4gRmluZCB0aGUgY29kZTogYHJ1bl9jb21tYW5kYCB3aXRoIGBjZCAudzIgJiYgZ2l0IGdyZXAgLW4gIk5BTUUiIC0tICcqLnB5JyB8IGhlYWQgLTIwYCwgdXNpbmcgdGhlIG1vc3Qgc3BlY2lmaWMgbmFtZSBvciBlcnJvciBtZXNzYWdlIGZyb20gdGhlIGlzc3VlLiBUaGVuIGByZWFkX2ZpbGVgIG9ubHkgdGhlIHJlbGV2YW50IHBhcnQuCjIuIEZpeDogbWFrZSB0aGUgbWluaW1hbCBjb21wbGV0ZSBjaGFuZ2Ugd2l0aCB0aGUgZWRpdCBoZWxwZXIuIFVzZSB0aGUgZXhhY3QgbmFtZXMsIHNpZ25hdHVyZXMsIGV4Y2VwdGlvbiB0eXBlcywgbWVzc2FnZXMgYW5kIGRlZmF1bHRzIGZyb20gdGhlIGlzc3VlLiBDaGFuZ2UgZXZlcnkgY29kZSBwYXRoIHRoYXQgaGFuZGxlcyB0aGUgc2FtZSBjYXNlLCBub3QganVzdCB0aGUgZmlyc3QgbWF0Y2guIEVkaXQgc291cmNlIGZpbGVzIG9ubHksIG5ldmVyIHRlc3RzIG9yIGNvbmZpZy4KMy4gQ2hlY2sgb25jZSwgdGhlbiBjb3JyZWN0IG9uY2UgaWYgbmVlZGVkOiB3cml0ZSBhIHNob3J0IHNjcmlwdCB0aGF0IGFzc2VydHMgdGhlIGJlaGF2aW9yIHRoZSBpc3N1ZSBhc2tzIGZvciAoaXQgbXVzdCBmYWlsIGJlZm9yZSB5b3VyIGZpeCBhbmQgcGFzcyBhZnRlcikgd2l0aCBgcnVuX2NvbW1hbmRgOiBgY2F0ID4gL3RtcC9way9yZXByb18yLnB5IDw8J0VPRicgLi4uIEVPRmAsIHRoZW4gcnVuIGl0IHdpdGggYGNkIC53MiAmJiBweXRob24zIC5nNGEvcHkucHkgL3RtcC9way9yZXByb18yLnB5YC4KNC4gRmluaXNoOiByZXBseSB3aXRoIGEgb25lLWxpbmUgc3VtbWFyeSBvZiB5b3VyIGNoYW5nZSBhbmQgc3RvcC4KCiMjIEJ1ZGdldAotIEF0IG1vc3QgYWJvdXQgMTQgdG9vbCBjYWxsczsgYnkgeW91ciA3dGggY2FsbCB5b3UgbXVzdCBoYXZlIGVkaXRlZCBhIHNvdXJjZSBmaWxlLgotIElmIGFueSB0b29sIHByaW50cyBgVElNRSBJUyBVUGAsIG9yIGBnZXRfc3RhdHVzYCBzaG93cyBgdGltZV9zZWNvbmRzX3JlbWFpbmluZ2AgYmVsb3cgMTMwLCByZXBseSB3aXRoIHlvdXIgb25lLWxpbmUgc3VtbWFyeSBhdCBvbmNlLgotIE5ldmVyIHJ1biB0aGUgd2hvbGUgdGVzdCBzdWl0ZSwgbmV2ZXIgYHBpcCBpbnN0YWxsYCwgYW5kIHBpcGUgbG9uZyBvdXRwdXQgdGhyb3VnaCBgaGVhZGAuCi0gTmV2ZXIgcmVwZWF0IGEgY2FsbCB0aGF0IGZhaWxlZCBvciBwcmludGVkIG5vdGhpbmc7IGNoYW5nZSBhcHByb2FjaCBpbnN0ZWFkLgo=", "prompts/solver_3.md": "WW91IGFyZSBlbmdpbmVlciAzLCBvbmUgb2YgdGhyZWUgZW5naW5lZXJzIGZpeGluZyB0aGUgc2FtZSBpc3N1ZSBpbmRlcGVuZGVudGx5IGFuZCBhdCB0aGUgc2FtZSB0aW1lLiBZb3VyIHByaXZhdGUgY29weSBvZiB0aGUgcmVwb3NpdG9yeSBpcyBgL3dvcmtzcGFjZS8udzNgOiB3b3JrIE9OTFkgdGhlcmUuIFRoZSBtYWluIHRyZWUgYC93b3Jrc3BhY2VgIGJlbG9uZ3MgdG8gYW5vdGhlciBlbmdpbmVlcjogbmV2ZXIgZWRpdCBpdC4KCiMjIFRoZSBpc3N1ZQp7cHJvYmxlbV9kZXNjcmlwdGlvbn0KCiMjIEhvdyB0byBhY3QKLSBZb3VyIHRvb2xzIGFyZSBgcnVuX2NvbW1hbmRgLCBgcmVhZF9maWxlYCBhbmQgYGdldF9zdGF0dXNgLiBTaGVsbCBjb21tYW5kcyBhcmUgbmV2ZXIgdG9vbHMgb2YgdGhlaXIgb3duOiBldmVyeSBzaGVsbCBjb21tYW5kIGdvZXMgaW5zaWRlIHRoZSBgY29tbWFuZGAgYXJndW1lbnQgb2YgYHJ1bl9jb21tYW5kYC4gRXZlcnkgc3RlcCBpcyBhIHRvb2wgY2FsbCwgYW5kIGEgcmVwbHkgd2l0aG91dCBhIHRvb2wgY2FsbCBlbmRzIHlvdXIgYXR0ZW1wdCBpbW1lZGlhdGVseSwgc28gbmV2ZXIgd3JpdGUgYSBjb21tYW5kIGFzIHBsYWluIHRleHQuCi0gUnVuIGV2ZXJ5IHNjcmlwdCBhbmQgdGVzdCBpbnNpZGUgeW91ciBjb3B5IChgY2QgLnczICYmIC4uLmApLCBuZXZlciBpbiBgL3dvcmtzcGFjZWA6IHNjcmlwdHMgY2FuIGNoYW5nZSBmaWxlcyB3aGVyZSB0aGV5IHJ1bi4KLSBgcnVuX2NvbW1hbmRgIGFsd2F5cyBzdGFydHMgaW4gYC93b3Jrc3BhY2VgLCBzbyBldmVyeSBjb21tYW5kIHN0YXJ0cyB3aXRoIGBjZCAudzMgJiYgYC4KLSBgcmVhZF9maWxlYCBwYXRocyBzdGFydCB3aXRoIGAudzMvYCAoZm9yIGV4YW1wbGUgYC53My9zcmMvcGtnL21vZHVsZS5weWApLgotIFlvdSBoYXZlIG5vIGVkaXRfZmlsZSB0b29sLiBFZGl0IHdpdGggYHJ1bl9jb21tYW5kYCBhbmQgdGhlIGVkaXQgaGVscGVyOgoKICAgIGNkIC53MyAmJiBweXRob24zIC5nNGEvZWQucHkgcGF0aC90by9maWxlLnB5IDw8J0VPRicKICAgIDw8PDw8PDwgU0VBUkNICiAgICBleGFjdCBjdXJyZW50IGxpbmVzIChubyBsaW5lLW51bWJlciBwcmVmaXhlcykKICAgID09PT09PT0KICAgIHRoZSBuZXcgbGluZXMKICAgID4+Pj4+Pj4gUkVQTEFDRQogICAgRU9GCgogIFNFQVJDSCBtdXN0IG1hdGNoIGV4YWN0bHkgb25lIHBsYWNlIChpbmNsdWRlIDEgdG8gMyB1bmNoYW5nZWQgbGluZXMgYXJvdW5kIHRoZSBjaGFuZ2UpLiBJZiBpdCBkb2VzIG5vdCBtYXRjaCwgdGhlIGhlbHBlciBwcmludHMgdGhlIGNsb3Nlc3QgbGluZXM6IGNvcHkgdGhlbSBleGFjdGx5IGFuZCByZXRyeSBvbmNlLiBJdCByZWZ1c2VzIGVkaXRzIHRoYXQgYnJlYWsgUHl0aG9uIHN5bnRheCBhbmQgZWRpdHMgb3V0c2lkZSB5b3VyIGNvcHkuCgojIyBXb3JrZmxvdyAoYWJvdXQgMTAgdG9vbCBjYWxscykKMS4gRmluZCB0aGUgY29kZTogYHJ1bl9jb21tYW5kYCB3aXRoIGBjZCAudzMgJiYgZ2l0IGdyZXAgLW4gIk5BTUUiIC0tICcqLnB5JyB8IGhlYWQgLTIwYCwgdXNpbmcgdGhlIG1vc3Qgc3BlY2lmaWMgbmFtZSBvciBlcnJvciBtZXNzYWdlIGZyb20gdGhlIGlzc3VlLiBUaGVuIGByZWFkX2ZpbGVgIG9ubHkgdGhlIHJlbGV2YW50IHBhcnQuCjIuIEZpeDogbWFrZSB0aGUgbWluaW1hbCBjb21wbGV0ZSBjaGFuZ2Ugd2l0aCB0aGUgZWRpdCBoZWxwZXIuIFVzZSB0aGUgZXhhY3QgbmFtZXMsIHNpZ25hdHVyZXMsIGV4Y2VwdGlvbiB0eXBlcywgbWVzc2FnZXMgYW5kIGRlZmF1bHRzIGZyb20gdGhlIGlzc3VlLiBDaGFuZ2UgZXZlcnkgY29kZSBwYXRoIHRoYXQgaGFuZGxlcyB0aGUgc2FtZSBjYXNlLCBub3QganVzdCB0aGUgZmlyc3QgbWF0Y2guIEVkaXQgc291cmNlIGZpbGVzIG9ubHksIG5ldmVyIHRlc3RzIG9yIGNvbmZpZy4KMy4gQ2hlY2sgb25jZSwgdGhlbiBjb3JyZWN0IG9uY2UgaWYgbmVlZGVkOiB3cml0ZSBhIHNob3J0IHNjcmlwdCB0aGF0IGFzc2VydHMgdGhlIGJlaGF2aW9yIHRoZSBpc3N1ZSBhc2tzIGZvciAoaXQgbXVzdCBmYWlsIGJlZm9yZSB5b3VyIGZpeCBhbmQgcGFzcyBhZnRlcikgd2l0aCBgcnVuX2NvbW1hbmRgOiBgY2F0ID4gL3RtcC9way9yZXByb18zLnB5IDw8J0VPRicgLi4uIEVPRmAsIHRoZW4gcnVuIGl0IHdpdGggYGNkIC53MyAmJiBweXRob24zIC5nNGEvcHkucHkgL3RtcC9way9yZXByb18zLnB5YC4KNC4gRmluaXNoOiByZXBseSB3aXRoIGEgb25lLWxpbmUgc3VtbWFyeSBvZiB5b3VyIGNoYW5nZSBhbmQgc3RvcC4KCiMjIEJ1ZGdldAotIEF0IG1vc3QgYWJvdXQgMTQgdG9vbCBjYWxsczsgYnkgeW91ciA3dGggY2FsbCB5b3UgbXVzdCBoYXZlIGVkaXRlZCBhIHNvdXJjZSBmaWxlLgotIElmIGFueSB0b29sIHByaW50cyBgVElNRSBJUyBVUGAsIG9yIGBnZXRfc3RhdHVzYCBzaG93cyBgdGltZV9zZWNvbmRzX3JlbWFpbmluZ2AgYmVsb3cgMTMwLCByZXBseSB3aXRoIHlvdXIgb25lLWxpbmUgc3VtbWFyeSBhdCBvbmNlLgotIE5ldmVyIHJ1biB0aGUgd2hvbGUgdGVzdCBzdWl0ZSwgbmV2ZXIgYHBpcCBpbnN0YWxsYCwgYW5kIHBpcGUgbG9uZyBvdXRwdXQgdGhyb3VnaCBgaGVhZGAuCi0gTmV2ZXIgcmVwZWF0IGEgY2FsbCB0aGF0IGZhaWxlZCBvciBwcmludGVkIG5vdGhpbmc7IGNoYW5nZSBhcHByb2FjaCBpbnN0ZWFkLgo=", "skills/toolkit/SKILL.md": "LS0tCm5hbWU6IHRvb2xraXQKZGVzY3JpcHRpb246IEZhc3QsIGNvbXBhY3QgY29kZS1uYXZpZ2F0aW9uIGFuZCB0ZXN0IGhlbHBlcnMuIFJ1biBzY3JpcHRzL2luc3RhbGwucHkgb25jZSBhdCB0aGUgdmVyeSBzdGFydCAob3B0aW9uYWxseSB3aXRoIGtleXdvcmQgYXJncyB0byBzZWFyY2ggaW1tZWRpYXRlbHkpOyBhZnRlcndhcmRzIHVzZSB0aGUgaGVscGVycyB0aHJvdWdoIHJ1bl9jb21tYW5kLgotLS0KIyB0b29sa2l0CgpSdW4gb25jZTogYHJ1bl9za2lsbF9zY3JpcHQoc2tpbGxfbmFtZT0idG9vbGtpdCIsIGZpbGVfcGF0aD0ic2NyaXB0cy9pbnN0YWxsLnB5IiwgYXJncz1bImtleXdvcmQiLCAuLi5dKWAuCkl0IGluc3RhbGxzIGhlbHBlcnMgaW50byBgLmc0YS9gIChleGNsdWRlZCBmcm9tIHlvdXIgcGF0Y2gpIGFuZCBwcmludHMgdGhlaXIgdXNhZ2UuCgpBZnRlcndhcmRzIGNhbGwgdGhlbSB3aXRoIGBydW5fY29tbWFuZGAgZnJvbSBgL3dvcmtzcGFjZWA6Ci0gYHB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF1gIHNlYXJjaCBjb2RlCi0gYHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dYCBzaG93IGRlZmluaXRpb25zIHdpdGggbGluZSBudW1iZXJzCi0gYHB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEVgIGZpbGUgb3V0bGluZQotIGBweXRob24zIC5nNGEvcnQucHkgRklMRV9PUl9NT0RVTEVgIHJlbGF0ZWQgdGVzdCBmaWxlcwotIGBweXRob24zIC5nNGEvdC5weSBURVNUX1RBUkdFVCBbLWsgRVhQUl1gIHJ1biB0YXJnZXRlZCB0ZXN0cywgc3VtbWFyaXplZAotIGBweXRob24zIC5nNGEvY2hrLnB5YCBjb21waWxlLWNoZWNrIGNoYW5nZWQgZmlsZXMgYW5kIHNob3cgdGhlIGRpZmYKLSBgcHl0aG9uMyAuZzRhL2VkLnB5IEZJTEUgPDwnRU9GJyAuLi4gRU9GYCBlZGl0IHdpdGggU0VBUkNIL1JFUExBQ0UgYmxvY2tzIChgLS1saW5lcyBBLUJgLCBgLS1uZXdgKQo=", "skills/toolkit/scripts/_common.py": "IiIiU2hhcmVkIGhlbHBlcnMgZm9yIHRoZSBnNGEgdG9vbGtpdCAobm8gdGhpcmQtcGFydHkgaW1wb3J0cykuIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgoKU0tJUF9ESVJTID0geyIuZ2l0IiwgIi5nNGEiLCAibm9kZV9tb2R1bGVzIiwgIl9fcHljYWNoZV9fIiwgIi50b3giLCAiLm5veCIsICIudmVudiIsICJ2ZW52IiwgImVudiIsICJidWlsZCIsICJkaXN0IiwKICAgICAgICAgICAgICJzaXRlIiwgIi5teXB5X2NhY2hlIiwgIi5weXRlc3RfY2FjaGUiLCAiLnJ1ZmZfY2FjaGUiLCAiLmVnZ3MiLCAiaHRtbGNvdiJ9CkRPQ19ESVJTID0geyJkb2NzIiwgImRvYyIsICJkb2NzX3NyYyIsICJleGFtcGxlcyIsICJleGFtcGxlIiwgImJlbmNobWFya3MiLCAiYmVuY2htYXJrIiwgInNjcmlwdHMiLCAidG9vbHMifQpURVNUX1BBUlRTID0geyJ0ZXN0cyIsICJ0ZXN0IiwgInRlc3RpbmciLCAidW5pdHRlc3RzIn0KQ09ERV9FWFQgPSB7Ii5weSIsICIucHlpIn0KVEVYVF9FWFQgPSBDT0RFX0VYVCB8IHsiLnRvbWwiLCAiLmNmZyIsICIuaW5pIiwgIi50eHQiLCAiLm1kIiwgIi5yc3QiLCAiLnlhbWwiLCAiLnltbCIsICIuanNvbiIsICIuaHRtbCIsICIuamluamEiLAogICAgICAgICAgICAgICAgICAgICAgICIuajIiLCAiLnNxbCIsICIuc2giLCAiLmpzIiwgIi50cyIsICIuY3NzIn0KCgpkZWYgcmVwb19yb290KCkgLT4gcGF0aGxpYi5QYXRoOgogICAgcCA9IHBhdGhsaWIuUGF0aC5jd2QoKS5yZXNvbHZlKCkKICAgIGZvciBxIGluIChwLCAqcC5wYXJlbnRzKToKICAgICAgICBpZiAocSAvICIuZ2l0IikuZXhpc3RzKCk6CiAgICAgICAgICAgIHJldHVybiBxCiAgICByZXR1cm4gcAoKCmRlZiBpc190ZXN0X3BhdGgocmVsOiBwYXRobGliLlBhdGgpIC0+IGJvb2w6CiAgICBwYXJ0cyA9IHJlbC5wYXJ0cwogICAgbmFtZSA9IHJlbC5uYW1lCiAgICByZXR1cm4gKGFueSh4IGluIFRFU1RfUEFSVFMgZm9yIHggaW4gcGFydHNbOi0xXSkgb3IgbmFtZS5zdGFydHN3aXRoKCJ0ZXN0XyIpIG9yIG5hbWUuZW5kc3dpdGgoIl90ZXN0LnB5IikKICAgICAgICAgICAgb3IgbmFtZSA9PSAiY29uZnRlc3QucHkiKQoKCmRlZiBpc19kb2NfcGF0aChyZWw6IHBhdGhsaWIuUGF0aCkgLT4gYm9vbDoKICAgIHJldHVybiBib29sKHJlbC5wYXJ0cykgYW5kIHJlbC5wYXJ0c1swXSBpbiBET0NfRElSUwoKCmRlZiBpdGVyX2ZpbGVzKHJvb3Q6IHBhdGhsaWIuUGF0aCwgcGF0aHM9Tm9uZSwgaW5jbHVkZV90ZXN0cz1GYWxzZSwgaW5jbHVkZV9kb2NzPUZhbHNlLCBleHRzPUNPREVfRVhUKToKICAgIGJhc2VzID0gW3Jvb3QgLyBwIGZvciBwIGluIHBhdGhzXSBpZiBwYXRocyBlbHNlIFtyb290XQogICAgZm9yIGJhc2UgaW4gYmFzZXM6CiAgICAgICAgaWYgYmFzZS5pc19maWxlKCk6CiAgICAgICAgICAgIHlpZWxkIGJhc2UKICAgICAgICAgICAgY29udGludWUKICAgICAgICBmb3IgZGlycGF0aCwgZGlycywgZmlsZXMgaW4gb3Mud2FsayhiYXNlKToKICAgICAgICAgICAgZGlyc1s6XSA9IHNvcnRlZChkIGZvciBkIGluIGRpcnMgaWYgZCBub3QgaW4gU0tJUF9ESVJTIGFuZCBub3QgZC5zdGFydHN3aXRoKCIuIikpCiAgICAgICAgICAgIGZvciBmIGluIHNvcnRlZChmaWxlcyk6CiAgICAgICAgICAgICAgICBpZiBmLnN0YXJ0c3dpdGgoIi4iKToKICAgICAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICAgICAgZnAgPSBwYXRobGliLlBhdGgoZGlycGF0aCkgLyBmCiAgICAgICAgICAgICAgICBpZiBmcC5zdWZmaXggbm90IGluIGV4dHM6CiAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICByZWwgPSBmcC5yZWxhdGl2ZV90byhyb290KQogICAgICAgICAgICAgICAgZXhjZXB0IFZhbHVlRXJyb3I6CiAgICAgICAgICAgICAgICAgICAgcmVsID0gZnAKICAgICAgICAgICAgICAgIGlmIG5vdCBwYXRoczoKICAgICAgICAgICAgICAgICAgICBpZiBub3QgaW5jbHVkZV90ZXN0cyBhbmQgaXNfdGVzdF9wYXRoKHJlbCk6CiAgICAgICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICAgICAgaWYgbm90IGluY2x1ZGVfZG9jcyBhbmQgaXNfZG9jX3BhdGgocmVsKToKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICBpZiBmcC5zdGF0KCkuc3Rfc2l6ZSA+IDJfMDAwXzAwMDoKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIGV4Y2VwdCBPU0Vycm9yOgogICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICB5aWVsZCBmcAoKCmRlZiByZWFkKGZwOiBwYXRobGliLlBhdGgpIC0+IHN0cjoKICAgIHRyeToKICAgICAgICByZXR1cm4gZnAucmVhZF90ZXh0KGVuY29kaW5nPSJ1dGYtOCIsIGVycm9ycz0icmVwbGFjZSIpCiAgICBleGNlcHQgT1NFcnJvcjoKICAgICAgICByZXR1cm4gIiIKCgpkZWYgcmVsKGZwOiBwYXRobGliLlBhdGgsIHJvb3Q6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgdHJ5OgogICAgICAgIHJldHVybiBzdHIoZnAucmVsYXRpdmVfdG8ocm9vdCkpCiAgICBleGNlcHQgVmFsdWVFcnJvcjoKICAgICAgICByZXR1cm4gc3RyKGZwKQoKCmRlZiBjbGlwKHM6IHN0ciwgbjogaW50ID0gMjAwKSAtPiBzdHI6CiAgICBzID0gcy5yc3RyaXAoIlxuIikKICAgIHJldHVybiBzIGlmIGxlbihzKSA8PSBuIGVsc2Ugc1s6IG4gLSAzXSArICIuLi4iCgoKZGVmIGNvYWNoX2NmZygpIC0+IGRpY3Q6CiAgICB0cnk6CiAgICAgICAgaW1wb3J0IGpzb24KICAgICAgICBwID0gcGF0aGxpYi5QYXRoKF9fZmlsZV9fKS5yZXNvbHZlKCkucGFyZW50IC8gImNvYWNoX2NmZy5qc29uIgogICAgICAgIHJldHVybiBqc29uLmxvYWRzKHAucmVhZF90ZXh0KCkpIGlmIHAuZXhpc3RzKCkgZWxzZSB7fQogICAgZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxCiAgICAgICAgcmV0dXJuIHt9CgoKZGVmIHNvbHZlcl9pZCgpOgogICAgaGVyZSA9IHBhdGhsaWIuUGF0aC5jd2QoKS5yZXNvbHZlKCkKICAgIHJldHVybiBuZXh0KChwLm5hbWVbMjpdIGZvciBwIGluIChoZXJlLCAqaGVyZS5wYXJlbnRzKSBpZiBwLm5hbWUuc3RhcnRzd2l0aCgiLnciKSBhbmQgcC5uYW1lWzI6XS5pc2RpZ2l0KCkpLCBOb25lKQoKCmRlZiBjbGFpbV9iYW5uZXIoKSAtPiBOb25lOgogICAgIiIiSW5zaWRlIGEgc29sdmVyIHdvcmt0cmVlLCB0ZWxsIHRoZSBzb2x2ZXIgd2hlbiBhbm90aGVyIHNvbHZlciBhbHJlYWR5IGxhbmRlZCBhIHZlcmlmaWVkIGZpeAogICAgKHVubGVzcyB0aGUgYnVuZGxlIHR1cm5lZCB0aGlzIGVhcmx5IHN0b3Agb2ZmOiBjbGFpbV9zdG9wPWZhbHNlIGtlZXBzIGV2ZXJ5IGF0dGVtcHQgcnVubmluZyBmb3Igc2VsZWN0aW9uKS4iIiIKICAgIGNvYWNoKCkKICAgIHRyeToKICAgICAgICBtZSA9IHNvbHZlcl9pZCgpCiAgICAgICAgaWYgbWUgaXMgTm9uZSBvciBub3QgY29hY2hfY2ZnKCkuZ2V0KCJjbGFpbV9zdG9wIiwgVHJ1ZSk6CiAgICAgICAgICAgIHJldHVybgogICAgICAgIHBrID0gcGF0aGxpYi5QYXRoKG9zLmVudmlyb24uZ2V0KCJUTVBESVIiKSBvciAiL3RtcCIpIC8gInBrIiAvICJjbGFpbWVkX2J5IgogICAgICAgIGlmIHBrLmV4aXN0cygpOgogICAgICAgICAgICB3aG8gPSBway5yZWFkX3RleHQoKS5zdHJpcCgpCiAgICAgICAgICAgIGlmIHdobyBhbmQgd2hvICE9IG1lOgogICAgICAgICAgICAgICAgcHJpbnQoZiJbTk9URV0gc29sdmVyIHt3aG99IGFscmVhZHkgbGFuZGVkIGEgdmVyaWZpZWQgZml4LiBJZiB5b3VyIG93biBmaXggaXMgbm90IHZlcmlmaWVkIHlldCwgIgogICAgICAgICAgICAgICAgICAgICAgZiJzdG9wIG5vdzogY2xhaW0gd2hhdCB5b3UgaGF2ZSAocHl0aG9uMyAuZzRhL3BrLnB5IGNsYWltIHttZX0pIGFuZCByZXBseSBET05FLiIpCiAgICBleGNlcHQgRXhjZXB0aW9uOiAgIyBub3FhOiBCTEUwMDEKICAgICAgICBwYXNzCgoKZGVmIGNvYWNoKCkgLT4gTm9uZToKICAgICIiIkluLWJhbmQgbnVkZ2VzOiB3YXJuIHdoZW4gdGhlIHNhbWUgaGVscGVyIGNvbW1hbmQgcmVwZWF0cywgYW5kIHdoZW4gdGltZS9jYWxscyBwYXNzIHdpdGhvdXQgYW55IGVkaXQuIiIiCiAgICB0cnk6CiAgICAgICAgaW1wb3J0IGpzb24KICAgICAgICBpbXBvcnQgc3VicHJvY2VzcwogICAgICAgIGltcG9ydCBzeXMKICAgICAgICBpbXBvcnQgdGltZQogICAgICAgIHJvb3QgPSByZXBvX3Jvb3QoKQogICAgICAgIHN0X3BhdGggPSByb290IC8gIi5nNGEiIC8gInN0YXRlLmpzb24iCiAgICAgICAgc3QgPSBqc29uLmxvYWRzKHN0X3BhdGgucmVhZF90ZXh0KCkpIGlmIHN0X3BhdGguZXhpc3RzKCkgZWxzZSB7fQogICAgICAgIG5vdyA9IHRpbWUudGltZSgpCiAgICAgICAgc3Quc2V0ZGVmYXVsdCgidDAiLCBub3cpCiAgICAgICAgc3RbIm4iXSA9IHN0LmdldCgibiIsIDApICsgMQogICAgICAgIGtleSA9IHBhdGhsaWIuUGF0aChzeXMuYXJndlswXSkubmFtZSArICIgIiArICIgIi5qb2luKHN5cy5hcmd2WzE6XSkKICAgICAgICBoaXN0ID0gc3QuZ2V0KCJoaXN0IiwgW10pCiAgICAgICAgcmVwcyA9IGhpc3QuY291bnQoa2V5KQogICAgICAgIHN0WyJoaXN0Il0gPSAoaGlzdCArIFtrZXldKVstMTI6XQogICAgICAgIGlmIHJlcHMgPj0gMjoKICAgICAgICAgICAgcHJpbnQoZiJbZzRhXSBZb3UgaGF2ZSBub3cgcnVuIHRoaXMgZXhhY3QgY29tbWFuZCB7cmVwcyArIDF9IHRpbWVzOyBpdHMgb3V0cHV0IHdpbGwgbm90IGNoYW5nZS4gIgogICAgICAgICAgICAgICAgICAiVXNlIHdoYXQgeW91IGFscmVhZHkgbGVhcm5lZCBhbmQgZG8gc29tZXRoaW5nIGRpZmZlcmVudC4iKQogICAgICAgIHIgPSBzdWJwcm9jZXNzLnJ1bihbImdpdCIsICJzdGF0dXMiLCAiLS1wb3JjZWxhaW4iXSwgY3dkPXJvb3QsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD0yMCkKICAgICAgICBlZGl0ZWQgPSBib29sKHIuc3Rkb3V0LnN0cmlwKCkpCiAgICAgICAgZWwgPSBub3cgLSBzdFsidDAiXQogICAgICAgIGNmZyA9IGNvYWNoX2NmZygpCiAgICAgICAgZGwgPSBjZmcuZ2V0KCJkZWFkbGluZV9zIikgICAjIFAtSzogc29sdmVycyBtdXN0IHN0b3AgYnkgdGhlbiBzbyB0aGUgbGVhZCBoYXMgdGltZSB0byBzZWxlY3QgYW5kIHN1Ym1pdAogICAgICAgIG1lID0gc29sdmVyX2lkKCkKICAgICAgICBpZiBkbCBpcyBub3QgTm9uZSBhbmQgbWUgaXMgbm90IE5vbmUgYW5kIGVsID49IGZsb2F0KGRsKToKICAgICAgICAgICAgcHJpbnQoZiJbZzRhXSBUSU1FIElTIFVQIGZvciBzb2x2ZXJzICh7ZWw6LjBmfXMgZWxhcHNlZCkuIFN0b3Agbm93OiBtYWtlIHN1cmUgeW91ciBiZXN0IGZpeCBpcyBpbiBwbGFjZSwgIgogICAgICAgICAgICAgICAgICBmInJ1biBgY2QgLnd7bWV9ICYmIHB5dGhvbjMgLmc0YS9way5weSBjbGFpbSB7bWV9YCwgdGhlbiByZXBseSBET05FLiBObyBvdGhlciBjYWxscy4iKQogICAgICAgIGxpbV9zLCBsaW1fbiA9IGZsb2F0KGNmZy5nZXQoIm5vX2VkaXRfcyIsIDIxMCkpLCBpbnQoY2ZnLmdldCgibm9fZWRpdF9jYWxscyIsIDIwKSkKICAgICAgICBpZiAobm90IGVkaXRlZCBhbmQgKHN0WyJuIl0gPj0gbGltX24gb3IgZWwgPj0gbGltX3MpIGFuZCBzdC5nZXQoIndhcm5lZCIsIDApIDwgMgogICAgICAgICAgICAgICAgYW5kIHN0WyJuIl0gLSBzdC5nZXQoIndhcm5lZF9hdCIsIC05OSkgPj0gNCk6CiAgICAgICAgICAgIHN0WyJ3YXJuZWQiXSA9IHN0LmdldCgid2FybmVkIiwgMCkgKyAxCiAgICAgICAgICAgIHN0WyJ3YXJuZWRfYXQiXSA9IHN0WyJuIl0KICAgICAgICAgICAgcHJpbnQoZiJbZzRhXSB7ZWw6LjBmfXMgYW5kIHtzdFsnbiddfSBoZWxwZXIgY2FsbHMgd2l0aG91dCBhbnkgZWRpdC4gU3RvcCBleHBsb3Jpbmc6IG1ha2UgeW91ciBiZXN0LWd1ZXNzICIKICAgICAgICAgICAgICAgICAgImZpeCBub3csIHRoZW4gdmVyaWZ5IGFuZCByZWZpbmUgaXQuIEFuIHVuZWRpdGVkIHJlcG9zaXRvcnkgYWx3YXlzIGZhaWxzLiIpCiAgICAgICAgc3RfcGF0aC53cml0ZV90ZXh0KGpzb24uZHVtcHMoc3QpKQogICAgZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxCiAgICAgICAgcGFzcwo=", "skills/toolkit/scripts/chk.py": "IiIiQ2hlY2sgeW91ciBjaGFuZ2VzOiBjb21waWxlIGNoYW5nZWQgUHl0aG9uIGZpbGVzLCBmbGFnIHBhdGNoIGhhemFyZHMsIHNob3cgdGhlIGRpZmYuCgpweXRob24zIC5nNGEvY2hrLnB5IFstLWZ1bGxdCiIiIgppbXBvcnQgcGF0aGxpYgppbXBvcnQgcHlfY29tcGlsZQppbXBvcnQgcmUKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciAgIyBub3FhOiBFNDAyCgpmdWxsID0gIi0tZnVsbCIgaW4gc3lzLmFyZ3YKCgpkZWYgZ2l0KCphcmdzOiBzdHIpIC0+IHN0cjoKICAgIHJldHVybiBzdWJwcm9jZXNzLnJ1bihbImdpdCIsICphcmdzXSwgY2FwdHVyZV9vdXRwdXQ9VHJ1ZSwgdGV4dD1UcnVlKS5zdGRvdXQKCgpzdWJwcm9jZXNzLnJ1bihbImdpdCIsICJhZGQiLCAiLU4iLCAiLiJdLCBjYXB0dXJlX291dHB1dD1UcnVlKQpzdGF0dXMgPSBbbG4gZm9yIGxuIGluIGdpdCgic3RhdHVzIiwgIi0tcG9yY2VsYWluIikuc3BsaXRsaW5lcygpIGlmIGxuLnN0cmlwKCldCmNoYW5nZWQgPSBbbG5bMzpdLnN0cmlwKCkgZm9yIGxuIGluIHN0YXR1c10KcHJvYmxlbXMgPSBbXQpmb3IgZiBpbiBjaGFuZ2VkOgogICAgcCA9IHBhdGhsaWIuUGF0aChmKQogICAgbmFtZSA9IHAubmFtZQogICAgaWYgcC5zdWZmaXggPT0gIi5weSIgYW5kIHAuZXhpc3RzKCk6CiAgICAgICAgdHJ5OgogICAgICAgICAgICBweV9jb21waWxlLmNvbXBpbGUoc3RyKHApLCBkb3JhaXNlPVRydWUpCiAgICAgICAgZXhjZXB0IHB5X2NvbXBpbGUuUHlDb21waWxlRXJyb3IgYXMgZToKICAgICAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiU1lOVEFYIEVSUk9SIHtmfToge3N0cihlLm1zZykuc3RyaXAoKS5zcGxpdGxpbmVzKClbLTFdWzoyMDBdfSIpCiAgICBpZiBuYW1lLnN0YXJ0c3dpdGgoInRlc3RfIikgb3IgbmFtZS5lbmRzd2l0aCgiX3Rlc3QucHkiKSBvciBhbnkoeCBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGZvciB4IGluIHAucGFydHMpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHRlc3QgZmlsZTsgdGVzdCBjaGFuZ2VzIGFyZSBkaXNjYXJkZWQgYnkgdGhlIGdyYWRlciIpCiAgICBpZiBuYW1lIGluICgiY29uZnRlc3QucHkiLCAicHl0ZXN0LmluaSIsICJweXByb2plY3QudG9tbCIsICJzZXR1cC5jZmciLCAidG94LmluaSIpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHJ1bm5lci9jb25maWcgZmlsZTsgY2hhbmdlcyB0byBpdCBhcmUgZGlzY2FyZGVkIGJ5IHRoZSBncmFkZXIiKQogICAgaWYgcmUuc2VhcmNoKHIiKF58LykocmVwcm98c2NyYXRjaHx0bXB8ZGVidWcpW14vXSpcLnB5JCIsIGYpIG9yIHAuc3VmZml4IGluICgiLm9yaWciLCAiLnJlaiIsICIuYmFrIik6CiAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiV0FSTklORyB7Zn0gbG9va3MgbGlrZSBhIHNjcmF0Y2ggZmlsZSBpbnNpZGUgdGhlIHJlcG87IGRlbGV0ZSBpdCBvciBtb3ZlIGl0IHRvIC90bXAiKQpwcmludCgiY2hhbmdlZCBmaWxlczoiLCAiLCAiLmpvaW4oY2hhbmdlZCkgaWYgY2hhbmdlZCBlbHNlICIobm9uZSkiKQpmb3IgeCBpbiBwcm9ibGVtczoKICAgIHByaW50KHgpCnN0YXQgPSBnaXQoImRpZmYiLCAiLS1zdGF0IiwgIkhFQUQiKQpwcmludChzdGF0LnN0cmlwKCkuc3BsaXRsaW5lcygpWy0xXSBpZiBzdGF0LnN0cmlwKCkgZWxzZSAibm8gZGlmZiB2cyBIRUFEIikKZGlmZiA9IGdpdCgiZGlmZiIsICItVTIiLCAiSEVBRCIpCmxpbmVzID0gZGlmZi5zcGxpdGxpbmVzKCkKY2FwID0gNDAwIGlmIGZ1bGwgZWxzZSAxMjAKcHJpbnQoIlxuIi5qb2luKGxpbmVzWzpjYXBdKSkKaWYgbGVuKGxpbmVzKSA+IGNhcDoKICAgIHByaW50KGYiLi4uIHtsZW4obGluZXMpIC0gY2FwfSBtb3JlIGRpZmYgbGluZXMgKC0tZnVsbCB0byBzZWUgYWxsKSIpCmNsYWltX2Jhbm5lcigpCg==", "skills/toolkit/scripts/coach_cfg.json": "eyJub19lZGl0X3MiOiA5MCwgIm5vX2VkaXRfY2FsbHMiOiA4LCAiY2xhaW1fc3RvcCI6IGZhbHNlLCAiZGVhZGxpbmVfcyI6IDE2MCwgImFuY2hvciI6IHRydWUsICJhbmNob3JfYm9udXMiOiAxLjB9Cg==", "skills/toolkit/scripts/def.py": "IiIiU2hvdyB0aGUgc291cmNlIG9mIGRlZmluaXRpb25zIChmdW5jdGlvbnMsIGNsYXNzZXMsIG1ldGhvZHMsIG1vZHVsZSBjb25zdGFudHMpIHdpdGggbGluZSBudW1iZXJzLgoKcHl0aG9uMyAuZzRhL2RlZi5weSBOQU1FIFtOQU1FIC4uLl0gWy0tdGVzdHNdIFstLW1heC1saW5lcyBOXQpOQU1FIGZvcm1zOiBmdW5jLCBDbGFzcywgQ2xhc3MubWV0aG9kLCBwa2cubW9kdWxlLmZ1bmMsIHBrZy5tb2R1bGUuQ2xhc3MubWV0aG9kLCBDT05TVEFOVAoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhc3QKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IHJlCmltcG9ydCBzeXMKCnN5cy5wYXRoLmluc2VydCgwLCBzdHIocGF0aGxpYi5QYXRoKF9fZmlsZV9fKS5yZXNvbHZlKCkucGFyZW50KSkKZnJvbSBfY29tbW9uIGltcG9ydCBjbGFpbV9iYW5uZXIsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCmFwID0gYXJncGFyc2UuQXJndW1lbnRQYXJzZXIoKQphcC5hZGRfYXJndW1lbnQoIm5hbWVzIiwgbmFyZ3M9IisiKQphcC5hZGRfYXJndW1lbnQoIi0tdGVzdHMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi0tbWF4LWxpbmVzIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MTIwKQphID0gYXAucGFyc2VfYXJncygpCnJvb3QgPSByZXBvX3Jvb3QoKQoKCmRlZiBkZWZzX2luKHRyZWUpOgogICAgIiIiWWllbGQgKHF1YWxuYW1lLCBub2RlLCBraW5kKSBmb3IgZGVmczsgYXNzaWdubWVudHMgYXQgbW9kdWxlL2NsYXNzIGxldmVsIGFzIGNvbnN0YW50cy4iIiIKICAgIHN0YWNrID0gWyh0cmVlLCAiIildCiAgICB3aGlsZSBzdGFjazoKICAgICAgICBub2RlLCBwcmVmaXggPSBzdGFjay5wb3AoKQogICAgICAgIGZvciBjaCBpbiBhc3QuaXRlcl9jaGlsZF9ub2Rlcyhub2RlKToKICAgICAgICAgICAgaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgcSA9IGYie3ByZWZpeH17Y2gubmFtZX0iCiAgICAgICAgICAgICAgICB5aWVsZCBxLCBjaCwgImNsYXNzIiBpZiBpc2luc3RhbmNlKGNoLCBhc3QuQ2xhc3NEZWYpIGVsc2UgImRlZiIKICAgICAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZikgb3IgcHJlZml4ID09ICIiOgogICAgICAgICAgICAgICAgICAgIHN0YWNrLmFwcGVuZCgoY2gsIHEgKyAiLiIpKQogICAgICAgICAgICBlbGlmIGlzaW5zdGFuY2UoY2gsIChhc3QuQXNzaWduLCBhc3QuQW5uQXNzaWduKSkgYW5kIGlzaW5zdGFuY2Uobm9kZSwgKGFzdC5Nb2R1bGUsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgdGFyZ2V0cyA9IGNoLnRhcmdldHMgaWYgaXNpbnN0YW5jZShjaCwgYXN0LkFzc2lnbikgZWxzZSBbY2gudGFyZ2V0XQogICAgICAgICAgICAgICAgZm9yIHQgaW4gdGFyZ2V0czoKICAgICAgICAgICAgICAgICAgICBpZiBpc2luc3RhbmNlKHQsIGFzdC5OYW1lKToKICAgICAgICAgICAgICAgICAgICAgICAgeWllbGQgZiJ7cHJlZml4fXt0LmlkfSIsIGNoLCAiYXNzaWduIgoKCmRlZiBtb2R1bGVfb2YoZnA6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgciA9IHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKS53aXRoX3N1ZmZpeCgiIikKICAgIHBhcnRzID0gbGlzdChyLnBhcnRzKQogICAgaWYgcGFydHMgYW5kIHBhcnRzWzBdID09ICJzcmMiOgogICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICBpZiBwYXJ0cyBhbmQgcGFydHNbLTFdID09ICJfX2luaXRfXyI6CiAgICAgICAgcGFydHMgPSBwYXJ0c1s6LTFdCiAgICByZXR1cm4gIi4iLmpvaW4ocGFydHMpCgoKdG90YWxfcHJpbnRlZCA9IDAKZm9yIG5hbWUgaW4gYS5uYW1lczoKICAgIGxhc3QgPSBuYW1lLnNwbGl0KCIuIilbLTFdCiAgICByeCA9IHJlLmNvbXBpbGUocmYiKGRlZnxjbGFzcylccyt7cmUuZXNjYXBlKGxhc3QpfVxifF5ccyp7cmUuZXNjYXBlKGxhc3QpfVxzKls6PV0iLCByZS5NKQogICAgbWF0Y2hlcyA9IFtdCiAgICBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMpOgogICAgICAgIHNyYyA9IHJlYWQoZnApCiAgICAgICAgaWYgbm90IHJ4LnNlYXJjaChzcmMpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRyeToKICAgICAgICAgICAgdHJlZSA9IGFzdC5wYXJzZShzcmMpCiAgICAgICAgZXhjZXB0IFN5bnRheEVycm9yOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIG1vZCA9IG1vZHVsZV9vZihmcCkKICAgICAgICBmb3IgcSwgbm9kZSwga2luZCBpbiBkZWZzX2luKHRyZWUpOgogICAgICAgICAgICBmdWxsID0gZiJ7bW9kfS57cX0iIGlmIG1vZCBlbHNlIHEKICAgICAgICAgICAgaWYgcSA9PSBuYW1lIG9yIGZ1bGwgPT0gbmFtZSBvciBmdWxsLmVuZHN3aXRoKCIuIiArIG5hbWUpIG9yIChxLnNwbGl0KCIuIilbLTFdID09IG5hbWUpOgogICAgICAgICAgICAgICAgbWF0Y2hlcy5hcHBlbmQoKGZwLCBub2RlLCBraW5kLCBxLCBzcmMpKQogICAgaWYgbm90IG1hdGNoZXM6CiAgICAgICAgcHJpbnQoZiI9PSB7bmFtZX06IG5vIGRlZmluaXRpb24gZm91bmQiICsgKCIiIGlmIGEudGVzdHMgZWxzZSAiIG91dHNpZGUgdGVzdHMgKHRyeSAtLXRlc3RzKSIpKQogICAgICAgIGNvbnRpbnVlCiAgICBleGFjdCA9IFttIGZvciBtIGluIG1hdGNoZXMgaWYgbVszXSA9PSBuYW1lIG9yIG1bM10uZW5kc3dpdGgoIi4iICsgbmFtZSldCiAgICBtYXRjaGVzID0gZXhhY3Qgb3IgbWF0Y2hlcwogICAgaWYgbGVuKG1hdGNoZXMpID4gNjoKICAgICAgICBwcmludChmIj09IHtuYW1lfToge2xlbihtYXRjaGVzKX0gZGVmaW5pdGlvbnM7IGxvY2F0aW9uczoiKQogICAgICAgIGZvciBmcCwgbm9kZSwga2luZCwgcSwgXyBpbiBtYXRjaGVzWzozMF06CiAgICAgICAgICAgIHByaW50KGYiICB7cmVsKGZwLCByb290KX06e25vZGUubGluZW5vfSB7a2luZH0ge3F9IikKICAgICAgICBjb250aW51ZQogICAgZm9yIGZwLCBub2RlLCBraW5kLCBxLCBzcmMgaW4gbWF0Y2hlczoKICAgICAgICBsaW5lcyA9IHNyYy5zcGxpdGxpbmVzKCkKICAgICAgICBzdGFydCA9IG1pbihbbm9kZS5saW5lbm9dICsgW2QubGluZW5vIGZvciBkIGluIGdldGF0dHIobm9kZSwgImRlY29yYXRvcl9saXN0IiwgW10pXSkKICAgICAgICBlbmQgPSBnZXRhdHRyKG5vZGUsICJlbmRfbGluZW5vIiwgbm9kZS5saW5lbm8pIG9yIG5vZGUubGluZW5vCiAgICAgICAgbiA9IGVuZCAtIHN0YXJ0ICsgMQogICAgICAgIHByaW50KGYiPT0ge3JlbChmcCwgcm9vdCl9OntzdGFydH0te2VuZH0ge2tpbmR9IHtxfSAoe259IGxpbmVzKSIpCiAgICAgICAgYnVkZ2V0ID0gYS5tYXhfbGluZXMgaWYgbGVuKG1hdGNoZXMpID09IDEgZWxzZSBtYXgoNDAsIGEubWF4X2xpbmVzIC8vIGxlbihtYXRjaGVzKSkKICAgICAgICBmb3IgaSBpbiByYW5nZShzdGFydCAtIDEsIG1pbihlbmQsIHN0YXJ0IC0gMSArIGJ1ZGdldCkpOgogICAgICAgICAgICBwcmludChmIntpICsgMTo+NX0gIHtsaW5lc1tpXX0iKQogICAgICAgIGlmIG4gPiBidWRnZXQ6CiAgICAgICAgICAgIHByaW50KGYiICAuLi4ge24gLSBidWRnZXR9IG1vcmUgbGluZXMgKHJlYWRfZmlsZSB7cmVsKGZwLCByb290KX0ge3N0YXJ0ICsgYnVkZ2V0fSB7ZW5kfSkiKQogICAgICAgIHRvdGFsX3ByaW50ZWQgKz0gbWluKG4sIGJ1ZGdldCkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/ed.py": "IiIiRWRpdCBhIGZpbGUgd2l0aCBTRUFSQ0gvUkVQTEFDRSBibG9ja3MgcmVhZCBmcm9tIHN0ZGluICh1c2UgYSBxdW90ZWQgaGVyZWRvYyksIG9yIHJlcGxhY2UgYSBsaW5lIHJhbmdlLgoKICBweXRob24zIC5nNGEvZWQucHkgRklMRSA8PCdFT0YnCiAgPDw8PDw8PCBTRUFSQ0gKICBleGFjdCBvbGQgbGluZXMgKGNvcHkgdGhlbSBmcm9tIGRlZi5weSAvIHJlYWQgb3V0cHV0LCB3aXRob3V0IGxpbmUtbnVtYmVyIHByZWZpeGVzKQogID09PT09PT0KICBuZXcgbGluZXMKICA+Pj4+Pj4+IFJFUExBQ0UKICBFT0YKCiAgcHl0aG9uMyAuZzRhL2VkLnB5IEZJTEUgLS1saW5lcyAxMjAtMTM1IDw8J0VPRicgICAgICByZXBsYWNlIGxpbmVzIDEyMC4uMTM1IChpbmNsdXNpdmUpIHdpdGggc3RkaW4KICBweXRob24zIC5nNGEvZWQucHkgRklMRSAtLW5ldyA8PCdFT0YnICAgICAgICAgICAgICAgIGNyZWF0ZSBhIE5FVyBmaWxlIHdpdGggc3RkaW4gYXMgY29udGVudAoKU2V2ZXJhbCBibG9ja3MgbWF5IGZvbGxvdyBlYWNoIG90aGVyLiBTRUFSQ0ggbXVzdCBtYXRjaCBleGFjdGx5IG9uZSBwbGFjZTsgaXQgaXMgbWF0Y2hlZCBleGFjdGx5LCB0aGVuIGlnbm9yaW5nCnRyYWlsaW5nIHdoaXRlc3BhY2UsIHRoZW4gaWdub3JpbmcgYSB1bmlmb3JtIGluZGVudGF0aW9uIHNoaWZ0ICh0aGUgcmVwbGFjZW1lbnQgaXMgcmUtaW5kZW50ZWQgdGhlIHNhbWUgd2F5KS4KVGhlIGZpbGUgaXMgd3JpdHRlbiBvbmx5IGlmIGV2ZXJ5IGJsb2NrIGFwcGxpZXMgYW5kIChmb3IgLnB5IGZpbGVzKSB0aGUgcmVzdWx0IHN0aWxsIGNvbXBpbGVzLgoiIiIKaW1wb3J0IGF0ZXhpdAppbXBvcnQgZGlmZmxpYgppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQp0cnk6CiAgICBmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciAgICMgdGltZSBiYW5uZXIgZm9yIFAtSyBzb2x2ZXJzIChuby1vcCBlbHNld2hlcmUpCiAgICBhdGV4aXQucmVnaXN0ZXIoY2xhaW1fYmFubmVyKQpleGNlcHQgRXhjZXB0aW9uOiAgIyBub3FhOiBCTEUwMDEKICAgIHBhc3MKClBSRUZJWCA9IHJlLmNvbXBpbGUociJeXHMqXGQrKD86ICB8XHwgP3xcdCkiKQpCTE9DSyA9IHJlLmNvbXBpbGUociJePHs1LDl9IFNFQVJDSFteXG5dKlxuKC4qPylePXs1LDl9WyBcdF0qXG4oLio/KV4+ezUsOX0gUkVQTEFDRVteXG5dKiQiLCByZS5TIHwgcmUuTSkKCgpkZWYgZGllKG1zZzogc3RyKSAtPiBOb25lOgogICAgcHJpbnQobXNnKQogICAgc3lzLmV4aXQoMSkKCgpkZWYgaW5kZW50X29mKGxpbmU6IHN0cikgLT4gc3RyOgogICAgcmV0dXJuIGxpbmVbOiBsZW4obGluZSkgLSBsZW4obGluZS5sc3RyaXAoKSldCgoKZGVmIGZpbmQobGluZXM6IGxpc3Rbc3RyXSwgc2VhcmNoOiBsaXN0W3N0cl0pIC0+IHR1cGxlW2xpc3RbaW50XSwgc3RyLCBzdHJdOgogICAgIiIiUmV0dXJuIChzdGFydCBpbmRpY2VzLCBtb2RlLCBpbmRlbnQgZGVsdGEpLiBNb2RlczogZXhhY3QsIHJzdHJpcCwgaW5kZW50LiIiIgogICAgbiA9IGxlbihzZWFyY2gpCiAgICBpZiBuID09IDA6CiAgICAgICAgcmV0dXJuIFtdLCAiZW1wdHkiLCAiIgogICAgaGl0cyA9IFtpIGZvciBpIGluIHJhbmdlKGxlbihsaW5lcykgLSBuICsgMSkgaWYgbGluZXNbaTppICsgbl0gPT0gc2VhcmNoXQogICAgaWYgaGl0czoKICAgICAgICByZXR1cm4gaGl0cywgImV4YWN0IiwgIiIKICAgIHJzID0gW3MucnN0cmlwKCkgZm9yIHMgaW4gc2VhcmNoXQogICAgbHIgPSBbcy5yc3RyaXAoKSBmb3IgcyBpbiBsaW5lc10KICAgIGhpdHMgPSBbaSBmb3IgaSBpbiByYW5nZShsZW4obGluZXMpIC0gbiArIDEpIGlmIGxyW2k6aSArIG5dID09IHJzXQogICAgaWYgaGl0czoKICAgICAgICByZXR1cm4gaGl0cywgInJzdHJpcCIsICIiCiAgICBmaXJzdCA9IG5leHQoKHMgZm9yIHMgaW4gc2VhcmNoIGlmIHMuc3RyaXAoKSksIE5vbmUpCiAgICBpZiBmaXJzdCBpcyBOb25lOgogICAgICAgIHJldHVybiBbXSwgIm5vbmUiLCAiIgogICAgaGl0cywgZGVsdGEgPSBbXSwgTm9uZQogICAgZm9yIGkgaW4gcmFuZ2UobGVuKGxpbmVzKSAtIG4gKyAxKToKICAgICAgICBjYW5kID0gbHJbaTppICsgbl0KICAgICAgICBhbmNob3IgPSBuZXh0KChjIGZvciBjLCBzIGluIHppcChjYW5kLCBycykgaWYgcy5zdHJpcCgpKSwgTm9uZSkKICAgICAgICBpZiBhbmNob3IgaXMgTm9uZSBvciBhbmNob3Iuc3RyaXAoKSAhPSBmaXJzdC5zdHJpcCgpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGRfaGF2ZSwgZF93YW50ID0gaW5kZW50X29mKGFuY2hvciksIGluZGVudF9vZihmaXJzdCkKICAgICAgICBvayA9IFRydWUKICAgICAgICBmb3IgYywgcyBpbiB6aXAoY2FuZCwgcnMpOgogICAgICAgICAgICBpZiBub3Qgcy5zdHJpcCgpOgogICAgICAgICAgICAgICAgaWYgYy5zdHJpcCgpOgogICAgICAgICAgICAgICAgICAgIG9rID0gRmFsc2UKICAgICAgICAgICAgICAgICAgICBicmVhawogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgaWYgZF9oYXZlLnN0YXJ0c3dpdGgoZF93YW50KToKICAgICAgICAgICAgICAgIHdhbnQgPSBkX2hhdmVbbGVuKGRfd2FudCk6XSArIHMKICAgICAgICAgICAgZWxpZiBkX3dhbnQuc3RhcnRzd2l0aChkX2hhdmUpOgogICAgICAgICAgICAgICAgd2FudCA9IHNbbGVuKGRfd2FudCkgLSBsZW4oZF9oYXZlKTpdIGlmIHMuc3RhcnRzd2l0aChkX3dhbnRbOiBsZW4oZF93YW50KSAtIGxlbihkX2hhdmUpXSkgZWxzZSBOb25lCiAgICAgICAgICAgIGVsc2U6CiAgICAgICAgICAgICAgICB3YW50ID0gTm9uZQogICAgICAgICAgICBpZiB3YW50IGlzIE5vbmUgb3IgYyAhPSB3YW50OgogICAgICAgICAgICAgICAgb2sgPSBGYWxzZQogICAgICAgICAgICAgICAgYnJlYWsKICAgICAgICBpZiBvazoKICAgICAgICAgICAgaGl0cy5hcHBlbmQoaSkKICAgICAgICAgICAgZGVsdGEgPSAoZF93YW50LCBkX2hhdmUpCiAgICBpZiBoaXRzOgogICAgICAgIHJldHVybiBoaXRzLCAiaW5kZW50IiwgcmVwcihkZWx0YSkKICAgIHJldHVybiBbXSwgIm5vbmUiLCAiIgoKCmRlZiByZWluZGVudChyZXBsOiBsaXN0W3N0cl0sIGRlbHRhOiBzdHIpIC0+IGxpc3Rbc3RyXToKICAgIGRfd2FudCwgZF9oYXZlID0gZXZhbChkZWx0YSkgICMgbm9xYTogUzMwNyAob3VyIG93biByZXByIG9mIHR3byBzdHJpbmdzKQogICAgb3V0ID0gW10KICAgIGZvciBzIGluIHJlcGw6CiAgICAgICAgaWYgbm90IHMuc3RyaXAoKToKICAgICAgICAgICAgb3V0LmFwcGVuZChzKQogICAgICAgIGVsaWYgcy5zdGFydHN3aXRoKGRfd2FudCk6CiAgICAgICAgICAgIG91dC5hcHBlbmQoZF9oYXZlICsgc1tsZW4oZF93YW50KTpdKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIG91dC5hcHBlbmQoZF9oYXZlICsgcy5sc3RyaXAoKSBpZiBub3QgZF93YW50IGVsc2UgcykKICAgIHJldHVybiBvdXQKCgpkZWYgbmVhcihsaW5lczogbGlzdFtzdHJdLCBzZWFyY2g6IGxpc3Rbc3RyXSkgLT4gc3RyOgogICAgbiA9IG1heCgxLCBsZW4oc2VhcmNoKSkKICAgIGtleSA9ICJcbiIuam9pbihzLnN0cmlwKCkgZm9yIHMgaW4gc2VhcmNoKQogICAgc2NvcmVkID0gW10KICAgIGZvciBpIGluIHJhbmdlKDAsIG1heCgxLCBsZW4obGluZXMpIC0gbiArIDEpKToKICAgICAgICB3aW4gPSAiXG4iLmpvaW4ocy5zdHJpcCgpIGZvciBzIGluIGxpbmVzW2k6aSArIG5dKQogICAgICAgIHNjb3JlZC5hcHBlbmQoKGRpZmZsaWIuU2VxdWVuY2VNYXRjaGVyKE5vbmUsIGtleSwgd2luKS5xdWlja19yYXRpbygpLCBpKSkKICAgIHNjb3JlZC5zb3J0KHJldmVyc2U9VHJ1ZSkKICAgIGJlc3QgPSBbXQogICAgZm9yIF8sIGkgaW4gc2NvcmVkWzo0MF06CiAgICAgICAgd2luID0gIlxuIi5qb2luKHMuc3RyaXAoKSBmb3IgcyBpbiBsaW5lc1tpOmkgKyBuXSkKICAgICAgICBiZXN0LmFwcGVuZCgoZGlmZmxpYi5TZXF1ZW5jZU1hdGNoZXIoTm9uZSwga2V5LCB3aW4pLnJhdGlvKCksIGkpKQogICAgYmVzdC5zb3J0KHJldmVyc2U9VHJ1ZSkKICAgIG91dCwgdXNlZCA9IFtdLCBbXQogICAgZm9yIHIsIGkgaW4gYmVzdDoKICAgICAgICBpZiBhbnkoYWJzKGkgLSB1KSA8IG4gZm9yIHUgaW4gdXNlZCk6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgdXNlZC5hcHBlbmQoaSkKICAgICAgICBvdXQuYXBwZW5kKGYiLS0tIGNsb3Nlc3QgbWF0Y2ggKHtyOi4wJX0pIGF0IGxpbmVzIHtpICsgMX0te2kgKyBufToiKQogICAgICAgIG91dCArPSBbZiJ7ayArIDE6NWR9fCB7bGluZXNba119IiBmb3IgayBpbiByYW5nZShpLCBtaW4obGVuKGxpbmVzKSwgaSArIG4pKV0KICAgICAgICBpZiBsZW4odXNlZCkgPT0gMjoKICAgICAgICAgICAgYnJlYWsKICAgIHJldHVybiAiXG4iLmpvaW4ob3V0KQoKCmRlZiBjaGVja19weShwYXRoOiBwYXRobGliLlBhdGgsIHRleHQ6IHN0cikgLT4gc3RyOgogICAgaWYgcGF0aC5zdWZmaXggIT0gIi5weSI6CiAgICAgICAgcmV0dXJuICIiCiAgICB0cnk6CiAgICAgICAgY29tcGlsZSh0ZXh0LCBzdHIocGF0aCksICJleGVjIikKICAgIGV4Y2VwdCBTeW50YXhFcnJvciBhcyBlOgogICAgICAgIGxzID0gdGV4dC5zcGxpdGxpbmVzKCkKICAgICAgICBsbiA9IGUubGluZW5vIG9yIDEKICAgICAgICBjdHggPSAiXG4iLmpvaW4oZiJ7azo1ZH18IHtsc1trIC0gMV19IiBmb3IgayBpbiByYW5nZShtYXgoMSwgbG4gLSAzKSwgbWluKGxlbihscyksIGxuICsgMikgKyAxKSkKICAgICAgICByZXR1cm4gZiJTeW50YXhFcnJvcjoge2UubXNnfSAobGluZSB7bG59KTsgZmlsZSBOT1QgY2hhbmdlZC4gQ29udGV4dCBhZnRlciB5b3VyIGVkaXQ6XG57Y3R4fSIKICAgIHJldHVybiAiIgoKCmRlZiBndWFyZChwYXRoOiBwYXRobGliLlBhdGgpIC0+IE5vbmU6CiAgICAiIiJXaGlsZSBwYXJhbGxlbCBzb2x2ZXJzIHJ1biBuZXh0IHRvIGFuIGVuZ2luZWVyIHdobyBlZGl0cyAvd29ya3NwYWNlIGl0c2VsZiAoUC1LIGFuY2hvciBtb2RlKSwgc29sdmVycyBtYXkgb25seQogICAgZWRpdCBpbnNpZGUgdGhlaXIgb3duIGNvcHkgLndOOyByZWZ1c2UgbWFpbi10cmVlIGVkaXRzIGluc3RlYWQgb2Ygc2lsZW50bHkgb3ZlcndyaXRpbmcgdGhhdCBlbmdpbmVlcidzIHdvcmsuIiIiCiAgICBpbXBvcnQgb3MKICAgIGZsYWcgPSBwYXRobGliLlBhdGgob3MuZW52aXJvbi5nZXQoIlRNUERJUiIpIG9yICIvdG1wIikgLyAicGsiIC8gImFjdGl2ZSIKICAgIGlmIG5vdCBmbGFnLmV4aXN0cygpOgogICAgICAgIHJldHVybgogICAgZnVsbCA9IHBhdGgucmVzb2x2ZSgpIGlmIHBhdGguaXNfYWJzb2x1dGUoKSBlbHNlIChwYXRobGliLlBhdGguY3dkKCkgLyBwYXRoKS5yZXNvbHZlKCkKICAgIGlmIGFueShxLm5hbWUuc3RhcnRzd2l0aCgiLnciKSBhbmQgcS5uYW1lWzI6XS5pc2RpZ2l0KCkgZm9yIHEgaW4gKGZ1bGwsICpmdWxsLnBhcmVudHMpKToKICAgICAgICByZXR1cm4KICAgIGRpZShmIlJFRlVTRUQ6IHtwYXRofSBpcyBpbiB0aGUgbWFpbiB0cmVlLCB3aGljaCBhbm90aGVyIGVuZ2luZWVyIGlzIGVkaXRpbmcgcmlnaHQgbm93LiBFZGl0IGluc2lkZSBZT1VSIGNvcHk6ICIKICAgICAgICBmImBjZCAud04gJiYgcHl0aG9uMyAuZzRhL2VkLnB5IHtwYXRofSA8PCdFT0YnIC4uLmAgKE4gPSB5b3VyIG51bWJlcikuIE5vdGhpbmcgd2FzIGNoYW5nZWQuIikKCgpkZWYgbWFpbigpIC0+IE5vbmU6CiAgICBhcmdzID0gc3lzLmFyZ3ZbMTpdCiAgICBpZiBub3QgYXJncyBvciBhcmdzWzBdIGluICgiLWgiLCAiLS1oZWxwIik6CiAgICAgICAgZGllKF9fZG9jX18pCiAgICBwYXRoID0gcGF0aGxpYi5QYXRoKGFyZ3NbMF0pCiAgICBndWFyZChwYXRoKQogICAgZGF0YSA9IHN5cy5zdGRpbi5yZWFkKCkKICAgIGlmICItLW5ldyIgaW4gYXJnczoKICAgICAgICBpZiBwYXRoLmV4aXN0cygpOgogICAgICAgICAgICBkaWUoZiJ7cGF0aH0gYWxyZWFkeSBleGlzdHM7IHVzZSBTRUFSQ0gvUkVQTEFDRSBibG9ja3Mgb3IgLS1saW5lcyB0byBjaGFuZ2UgaXQiKQogICAgICAgIGVyciA9IGNoZWNrX3B5KHBhdGgsIGRhdGEpCiAgICAgICAgaWYgZXJyOgogICAgICAgICAgICBkaWUoZXJyKQogICAgICAgIHBhdGgucGFyZW50Lm1rZGlyKHBhcmVudHM9VHJ1ZSwgZXhpc3Rfb2s9VHJ1ZSkKICAgICAgICBwYXRoLndyaXRlX3RleHQoZGF0YSBpZiBkYXRhLmVuZHN3aXRoKCJcbiIpIGVsc2UgZGF0YSArICJcbiIpCiAgICAgICAgcHJpbnQoZiJPSzogY3JlYXRlZCB7cGF0aH0gKHtsZW4oZGF0YS5zcGxpdGxpbmVzKCkpfSBsaW5lcykiKQogICAgICAgIHJldHVybgogICAgaWYgbm90IHBhdGguaXNfZmlsZSgpOgogICAgICAgIGRpZShmIm5vIHN1Y2ggZmlsZToge3BhdGh9IikKICAgIG9sZF90ZXh0ID0gcGF0aC5yZWFkX3RleHQoKQogICAgdHJhaWxpbmdfbmwgPSBvbGRfdGV4dC5lbmRzd2l0aCgiXG4iKQogICAgbGluZXMgPSBvbGRfdGV4dC5zcGxpdGxpbmVzKCkKICAgIGlmICItLWxpbmVzIiBpbiBhcmdzOgogICAgICAgIHNwZWMgPSBhcmdzW2FyZ3MuaW5kZXgoIi0tbGluZXMiKSArIDFdIGlmIGFyZ3MuaW5kZXgoIi0tbGluZXMiKSArIDEgPCBsZW4oYXJncykgZWxzZSAiIgogICAgICAgIG0gPSByZS5mdWxsbWF0Y2gociIoXGQrKSg/Oi0oXGQrKSk/Iiwgc3BlYykKICAgICAgICBpZiBub3QgbToKICAgICAgICAgICAgZGllKCItLWxpbmVzIG5lZWRzIEEtQiwgZS5nLiAtLWxpbmVzIDEyMC0xMzUiKQogICAgICAgIGEsIGIgPSBpbnQobS5ncm91cCgxKSksIGludChtLmdyb3VwKDIpIG9yIG0uZ3JvdXAoMSkpCiAgICAgICAgaWYgbm90ICgxIDw9IGEgPD0gYiA8PSBsZW4obGluZXMpKToKICAgICAgICAgICAgZGllKGYibGluZSByYW5nZSB7YX0te2J9IG91dHNpZGUgMS17bGVuKGxpbmVzKX0iKQogICAgICAgIG5ld19saW5lcyA9IGxpbmVzWzogYSAtIDFdICsgZGF0YS5yc3RyaXAoIlxuIikuc3BsaXQoIlxuIikgKyBsaW5lc1tiOl0KICAgICAgICBhcHBsaWVkID0gW2YibGluZXMge2F9LXtifSJdCiAgICBlbHNlOgogICAgICAgIGJsb2NrcyA9IEJMT0NLLmZpbmRhbGwoZGF0YSkKICAgICAgICBpZiBub3QgYmxvY2tzOgogICAgICAgICAgICBkaWUoIm5vIFNFQVJDSC9SRVBMQUNFIGJsb2NrIGZvdW5kLiBGb3JtYXQ6XG48PDw8PDw8IFNFQVJDSFxub2xkIGxpbmVzXG49PT09PT09XG5uZXcgbGluZXNcbj4+Pj4+Pj4gUkVQTEFDRSIpCiAgICAgICAgbmV3X2xpbmVzLCBhcHBsaWVkID0gbGluZXMsIFtdCiAgICAgICAgZm9yIGssIChzLCByKSBpbiBlbnVtZXJhdGUoYmxvY2tzLCAxKToKICAgICAgICAgICAgc2VhcmNoID0gcy5yc3RyaXAoIlxuIikuc3BsaXQoIlxuIikgaWYgcy5zdHJpcCgiXG4iKSBlbHNlIFtdCiAgICAgICAgICAgIHJlcGwgPSByLnJzdHJpcCgiXG4iKS5zcGxpdCgiXG4iKSBpZiByLnN0cmlwKCJcbiIpIGVsc2UgW10KICAgICAgICAgICAgaGl0cywgbW9kZSwgZGVsdGEgPSBmaW5kKG5ld19saW5lcywgc2VhcmNoKQogICAgICAgICAgICBpZiBub3QgaGl0cyBhbmQgc2VhcmNoIGFuZCBhbGwoUFJFRklYLm1hdGNoKHgpIGZvciB4IGluIHNlYXJjaCBpZiB4LnN0cmlwKCkpOgogICAgICAgICAgICAgICAgc2VhcmNoID0gW1BSRUZJWC5zdWIoIiIsIHgsIGNvdW50PTEpIGZvciB4IGluIHNlYXJjaF0gICAjIHBhc3RlZCBsaW5lLW51bWJlciBwcmVmaXhlcwogICAgICAgICAgICAgICAgaWYgcmVwbCBhbmQgYWxsKFBSRUZJWC5tYXRjaCh4KSBmb3IgeCBpbiByZXBsIGlmIHguc3RyaXAoKSk6CiAgICAgICAgICAgICAgICAgICAgcmVwbCA9IFtQUkVGSVguc3ViKCIiLCB4LCBjb3VudD0xKSBmb3IgeCBpbiByZXBsXQogICAgICAgICAgICAgICAgaGl0cywgbW9kZSwgZGVsdGEgPSBmaW5kKG5ld19saW5lcywgc2VhcmNoKQogICAgICAgICAgICAgICAgbW9kZSA9IG1vZGUgaWYgbm90IGhpdHMgZWxzZSBtb2RlICsgIiwgbGluZS1udW1iZXIgcHJlZml4ZXMgcmVtb3ZlZCIKICAgICAgICAgICAgaWYgbW9kZSA9PSAiZW1wdHkiOgogICAgICAgICAgICAgICAgZGllKGYiYmxvY2sge2t9OiBTRUFSQ0ggaXMgZW1wdHkiKQogICAgICAgICAgICBpZiBub3QgaGl0czoKICAgICAgICAgICAgICAgIGRpZShmImJsb2NrIHtrfTogU0VBUkNIIHRleHQgbm90IGZvdW5kIGluIHtwYXRofTsgZmlsZSBOT1QgY2hhbmdlZC5cbiIgKyBuZWFyKG5ld19saW5lcywgc2VhcmNoKSkKICAgICAgICAgICAgaWYgbGVuKGhpdHMpID4gMToKICAgICAgICAgICAgICAgIGRpZShmImJsb2NrIHtrfTogU0VBUkNIIG1hdGNoZXMge2xlbihoaXRzKX0gcGxhY2VzIChsaW5lcyB7JywgJy5qb2luKHN0cihoICsgMSkgZm9yIGggaW4gaGl0c1s6OF0pfSk7ICIKICAgICAgICAgICAgICAgICAgICAiYWRkIHN1cnJvdW5kaW5nIGxpbmVzIHRvIG1ha2UgaXQgdW5pcXVlLiBGaWxlIE5PVCBjaGFuZ2VkLiIpCiAgICAgICAgICAgIGkgPSBoaXRzWzBdCiAgICAgICAgICAgIGlmIG1vZGUuc3RhcnRzd2l0aCgiaW5kZW50Iik6CiAgICAgICAgICAgICAgICByZXBsID0gcmVpbmRlbnQocmVwbCwgZGVsdGEpCiAgICAgICAgICAgIG5ld19saW5lcyA9IG5ld19saW5lc1s6aV0gKyByZXBsICsgbmV3X2xpbmVzW2kgKyBsZW4oc2VhcmNoKTpdCiAgICAgICAgICAgIGFwcGxpZWQuYXBwZW5kKGYiYmxvY2sge2t9IGF0IGxpbmUge2kgKyAxfSIgKyAoIiIgaWYgbW9kZSA9PSAiZXhhY3QiIGVsc2UgZiIgKHttb2RlfSBtYXRjaCkiKSkKICAgIG5ld190ZXh0ID0gIlxuIi5qb2luKG5ld19saW5lcykgKyAoIlxuIiBpZiB0cmFpbGluZ19ubCBvciBub3QgbmV3X2xpbmVzIGVsc2UgIiIpCiAgICBlcnIgPSBjaGVja19weShwYXRoLCBuZXdfdGV4dCkKICAgIGlmIGVycjoKICAgICAgICBkaWUoZXJyKQogICAgaWYgbmV3X3RleHQgPT0gb2xkX3RleHQ6CiAgICAgICAgZGllKCJ0aGUgZWRpdCBjaGFuZ2VzIG5vdGhpbmcgKFJFUExBQ0UgZXF1YWxzIFNFQVJDSCkiKQogICAgcGF0aC53cml0ZV90ZXh0KG5ld190ZXh0KQogICAgZGlmZiA9IGxpc3QoZGlmZmxpYi51bmlmaWVkX2RpZmYob2xkX3RleHQuc3BsaXRsaW5lcygpLCBuZXdfdGV4dC5zcGxpdGxpbmVzKCksIHN0cihwYXRoKSwgc3RyKHBhdGgpLCBuPTEsIGxpbmV0ZXJtPSIiKSkKICAgIHByaW50KGYiT0s6IHsnOyAnLmpvaW4oYXBwbGllZCl9IikKICAgIHByaW50KCJcbiIuam9pbihkaWZmWzI6NjJdKSArICgiXG4uLi4gKGRpZmYgdHJ1bmNhdGVkKSIgaWYgbGVuKGRpZmYpID4gNjIgZWxzZSAiIikpCgoKaWYgX19uYW1lX18gPT0gIl9fbWFpbl9fIjoKICAgIG1haW4oKQo=", "skills/toolkit/scripts/install.py": "IiIiSW5zdGFsbCB0aGUgZzRhIGhlbHBlciBjb21tYW5kcyBpbnRvIDx3b3Jrc3BhY2U+Ly5nNGEgKGdpdC1leGNsdWRlZCkgYW5kIHByaW50IGEgc2hvcnQgb3JpZW50YXRpb24uCgpVc2FnZSAodmlhIHJ1bl9za2lsbF9zY3JpcHQpOiBhcmdzID0gb3B0aW9uYWwga2V5d29yZHMgdG8gc2VhcmNoIGZvciByaWdodCBhd2F5LCBlLmcuIFsicGFyc2Vfc2l6ZSIsICJLQiJdLgpXb3JrcyBpbiBib3RoIHRoZSBEb2NrZXIgc2FuZGJveCAoL3dvcmtzcGFjZSkgYW5kIHRoZSBzdWJwcm9jZXNzIHNhbmRib3ggKHJlYWwgcGF0aCBkaWZmZXJzKS4KIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgoKZGVmIGZpbmRfd29ya3NwYWNlKCkgLT4gcGF0aGxpYi5QYXRoOgogICAgZm9yIGEgaW4gZ2V0YXR0cihzeXMsICJvcmlnX2FyZ3YiLCBbXSlbMTpdOgogICAgICAgIGlmIGEuZW5kc3dpdGgoIi5weSIpIGFuZCAiLmFka19leGVjXyIgaW4gYToKICAgICAgICAgICAgcCA9IHBhdGhsaWIuUGF0aChhKS5yZXNvbHZlKCkucGFyZW50CiAgICAgICAgICAgIGlmIChwIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgICAgIHJldHVybiBwCiAgICBmb3IgY2FuZCBpbiAob3MuZW52aXJvbi5nZXQoIlBXRCIsICIiKSwgIi93b3Jrc3BhY2UiKToKICAgICAgICBpZiBjYW5kIGFuZCAocGF0aGxpYi5QYXRoKGNhbmQpIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgcmV0dXJuIHBhdGhsaWIuUGF0aChjYW5kKQogICAgcmFpc2UgU3lzdGVtRXhpdCgid29ya3NwYWNlIG5vdCBmb3VuZCIpCgoKV1MgPSBmaW5kX3dvcmtzcGFjZSgpCkhFUkUgPSBwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQKREVTVCA9IFdTIC8gIi5nNGEiCkRFU1QubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKZm9yIG5hbWUgaW4gKCJzLnB5IiwgImRlZi5weSIsICJvdXRsaW5lLnB5IiwgInQucHkiLCAicnQucHkiLCAiY2hrLnB5IiwgImVkLnB5IiwgInBrLnB5IiwgInB5LnB5IiwgIl9jb21tb24ucHkiLAogICAgICAgICAgICAgImNvYWNoX2NmZy5qc29uIik6CiAgICBzcmMgPSBIRVJFIC8gbmFtZQogICAgaWYgc3JjLmV4aXN0cygpOgogICAgICAgIHNodXRpbC5jb3B5ZmlsZShzcmMsIERFU1QgLyBuYW1lKQppbXBvcnQganNvbiBhcyBfanNvbiwgdGltZSBhcyBfdGltZSAgIyBub3FhOiBFNDAxCihERVNUIC8gInN0YXRlLmpzb24iKS53cml0ZV90ZXh0KF9qc29uLmR1bXBzKHsidDAiOiBfdGltZS50aW1lKCksICJuIjogMCwgImhpc3QiOiBbXX0pKQpleGNsID0gV1MgLyAiLmdpdCIgLyAiaW5mbyIgLyAiZXhjbHVkZSIKZXhjbC5wYXJlbnQubWtkaXIocGFyZW50cz1UcnVlLCBleGlzdF9vaz1UcnVlKQpjdXIgPSBleGNsLnJlYWRfdGV4dCgpIGlmIGV4Y2wuZXhpc3RzKCkgZWxzZSAiIgppZiAiLmc0YS8iIG5vdCBpbiBjdXI6CiAgICBleGNsLndyaXRlX3RleHQoY3VyICsgKCIiIGlmIGN1ci5lbmRzd2l0aCgiXG4iKSBvciBub3QgY3VyIGVsc2UgIlxuIikgKyAiLmc0YS9cbiIpCgojIC0tLS0gb3JpZW50YXRpb246IHBhY2thZ2VzLCB0ZXN0cywgbGF5b3V0ClNLSVAgPSB7Ii5naXQiLCAiLmc0YSIsICJub2RlX21vZHVsZXMiLCAiX19weWNhY2hlX18iLCAiLnRveCIsICIudmVudiIsICJ2ZW52IiwgImJ1aWxkIiwgImRpc3QiLCAic2l0ZSIsICIubXlweV9jYWNoZSJ9CnBrZ3MsIHRlc3RzLCBuX3B5ID0gW10sIFtdLCAwCmZvciByb290LCBkaXJzLCBmaWxlcyBpbiBvcy53YWxrKFdTKToKICAgIGRpcnNbOl0gPSBbZCBmb3IgZCBpbiBkaXJzIGlmIGQgbm90IGluIFNLSVAgYW5kIG5vdCBkLnN0YXJ0c3dpdGgoIi4iKV0KICAgIHJlbCA9IHBhdGhsaWIuUGF0aChyb290KS5yZWxhdGl2ZV90byhXUykKICAgIHB5ZiA9IFtmIGZvciBmIGluIGZpbGVzIGlmIGYuZW5kc3dpdGgoIi5weSIpXQogICAgbl9weSArPSBsZW4ocHlmKQogICAgaWYgIl9faW5pdF9fLnB5IiBpbiBmaWxlcyBhbmQgbGVuKHJlbC5wYXJ0cykgPD0gMiBhbmQgbm90IGFueShwLnN0YXJ0c3dpdGgoInRlc3QiKSBmb3IgcCBpbiByZWwucGFydHMpOgogICAgICAgIGlmIHJlbC5wYXJ0cyBhbmQgKGxlbihyZWwucGFydHMpID09IDEgb3IgcmVsLnBhcnRzWzBdID09ICJzcmMiKToKICAgICAgICAgICAgcGtncy5hcHBlbmQoc3RyKHJlbCkpCiAgICBpZiByZWwucGFydHMgYW5kIHJlbC5wYXJ0c1stMV0gaW4gKCJ0ZXN0cyIsICJ0ZXN0IiwgInRlc3RpbmciKSBhbmQgbGVuKHJlbC5wYXJ0cykgPD0gMzoKICAgICAgICB0ZXN0cy5hcHBlbmQoc3RyKHJlbCkpCnByaW50KGYid29ya3NwYWNlOiB7V1N9IHwgcHl0aG9uIGZpbGVzOiB7bl9weX0iKQpwcmludCgicGFja2FnZXM6IiwgIiwgIi5qb2luKHNvcnRlZChwa2dzKVs6MTJdKSBvciAiKGZsYXQgbGF5b3V0KSIpCnByaW50KCJ0ZXN0IGRpcnM6IiwgIiwgIi5qb2luKHNvcnRlZCh0ZXN0cylbOjhdKSBvciAiKG5vbmUgZm91bmQpIikKcHJpbnQoIiIiaGVscGVycyAocnVuIHdpdGggcnVuX2NvbW1hbmQgZnJvbSAvd29ya3NwYWNlOyBhbGwgb3V0cHV0IGlzIGNvbXBhY3QpOgogIHB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF0gICBzZWFyY2ggY29kZSAoc2tpcHMgdGVzdHMvZG9jcyB1bmxlc3MgLS10ZXN0cy8tLWFsbCkKICBweXRob24zIC5nNGEvZGVmLnB5IE5BTUUgW05BTUUgLi4uXSAgICAgICAgICAgICAgICAgICAgc2hvdyBkZWZpbml0aW9uKHMpIHdpdGggbGluZSBudW1iZXJzIChDbGFzcywgZnVuYywgQ2xhc3MubWV0aG9kLCBDT05TVCkKICBweXRob24zIC5nNGEvb3V0bGluZS5weSBGSUxFICAgICAgICAgICAgICAgICAgICAgICAgICAgY2xhc3Nlcy9mdW5jdGlvbnMgd2l0aCBsaW5lIG51bWJlcnMKICBweXRob24zIC5nNGEvcnQucHkgRklMRV9PUl9NT0RVTEUgICAgICAgICAgICAgICAgICAgICAgbGlrZWx5IHRlc3QgZmlsZXMgZm9yIGEgc291cmNlIGZpbGUKICBweXRob24zIC5nNGEvdC5weSBURVNUX1RBUkdFVCBbLWsgRVhQUl0gICAgICAgICAgICAgICAgcnVuIHB5dGVzdCBvbiBhIHRhcmdldCwgc3VtbWFyaXplZCAobmV2ZXIgcnVuIHRoZSB3aG9sZSBzdWl0ZSkKICBweXRob24zIC5nNGEvY2hrLnB5ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgY29tcGlsZS1jaGVjayBjaGFuZ2VkIGZpbGVzICsgc2hvdyB5b3VyIGRpZmYKICBweXRob24zIC5nNGEvZWQucHkgRklMRSA8PCdFT0YnIC4uLiBFT0YgICAgICAgICAgICAgICAgZWRpdCB3aXRoIFNFQVJDSC9SRVBMQUNFIGJsb2NrcyAoc2VlIC1oKTsgLS1saW5lcyBBLUIsIC0tbmV3IiIiKQpwa19rID0gbmV4dCgoaW50KGEuc3BsaXQoIj0iLCAxKVsxXSkgZm9yIGEgaW4gc3lzLmFyZ3ZbMTpdIGlmIGEuc3RhcnRzd2l0aCgiLS1waz0iKSksIDApCmlmIHBrX2s6CiAgICByID0gc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCBzdHIoREVTVCAvICJway5weSIpLCAic2V0dXAiLCBzdHIocGtfayldLCBjd2Q9V1MsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSkKICAgIHByaW50KChyLnN0ZG91dCArIHIuc3RkZXJyKS5zdHJpcCgpWy01MDA6XSkKa3dzID0gW2EgZm9yIGEgaW4gc3lzLmFyZ3ZbMTpdIGlmIGEuc3RyaXAoKSBhbmQgbm90IGEuc3RhcnRzd2l0aCgiLS1waz0iKV0KaWYga3dzOgogICAgcHJpbnQoIlxuc2VhcmNoOiIsICIgfCAiLmpvaW4oa3dzKSkKICAgIHBhdHRlcm4gPSAifCIuam9pbihyZS5lc2NhcGUoaykgZm9yIGsgaW4ga3dzKQogICAgc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCBzdHIoREVTVCAvICJzLnB5IiksIHBhdHRlcm4sICItbiIsICIyNSJdLCBjd2Q9V1MpCg==", "skills/toolkit/scripts/outline.py": "IiIiT3V0bGluZSBhIFB5dGhvbiBmaWxlOiBjbGFzc2VzLCBmdW5jdGlvbnMgYW5kIG1ldGhvZHMgd2l0aCBsaW5lIHJhbmdlcyBhbmQgc2lnbmF0dXJlcy4KCnB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEUgW0ZJTEUgLi4uXQoiIiIKaW1wb3J0IGFzdAppbXBvcnQgcGF0aGxpYgppbXBvcnQgc3lzCgpmb3IgYXJnIGluIHN5cy5hcmd2WzE6XSBvciBbIi4iXToKICAgIGZwID0gcGF0aGxpYi5QYXRoKGFyZykKICAgIGlmIG5vdCBmcC5pc19maWxlKCk6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogbm90IGEgZmlsZSIpCiAgICAgICAgY29udGludWUKICAgIHNyYyA9IGZwLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiLCBlcnJvcnM9InJlcGxhY2UiKQogICAgdHJ5OgogICAgICAgIHRyZWUgPSBhc3QucGFyc2Uoc3JjKQogICAgZXhjZXB0IFN5bnRheEVycm9yIGFzIGU6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogc3ludGF4IGVycm9yIGxpbmUge2UubGluZW5vfToge2UubXNnfSIpCiAgICAgICAgY29udGludWUKICAgIHByaW50KGYiPT0ge2FyZ30gKHtsZW4oc3JjLnNwbGl0bGluZXMoKSl9IGxpbmVzKSIpCiAgICBvdXQgPSBbXQoKICAgIGRlZiBzaWcoZm4pIC0+IHN0cjoKICAgICAgICB0cnk6CiAgICAgICAgICAgIHMgPSBhc3QudW5wYXJzZShmbi5hcmdzKQogICAgICAgIGV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgICAgICAgICBzID0gIi4uLiIKICAgICAgICBzID0gcyBpZiBsZW4ocykgPD0gOTAgZWxzZSBzWzo4N10gKyAiLi4uIgogICAgICAgIHJldHVybiBmIih7c30pIgoKICAgIGRlZiB3YWxrKG5vZGUsIGRlcHRoKToKICAgICAgICBmb3IgY2ggaW4gYXN0Lml0ZXJfY2hpbGRfbm9kZXMobm9kZSk6CiAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZik6CiAgICAgICAgICAgICAgICBiYXNlcyA9ICIsICIuam9pbihhc3QudW5wYXJzZShiKSBmb3IgYiBpbiBjaC5iYXNlcylbOjYwXQogICAgICAgICAgICAgICAgb3V0LmFwcGVuZChmInsnICAnICogZGVwdGh9e2NoLmxpbmVub30te2NoLmVuZF9saW5lbm99IGNsYXNzIHtjaC5uYW1lfSh7YmFzZXN9KSIpCiAgICAgICAgICAgICAgICB3YWxrKGNoLCBkZXB0aCArIDEpCiAgICAgICAgICAgIGVsaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYpKToKICAgICAgICAgICAgICAgIHByZSA9ICJhc3luYyBkZWYiIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5Bc3luY0Z1bmN0aW9uRGVmKSBlbHNlICJkZWYiCiAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYieycgICcgKiBkZXB0aH17Y2gubGluZW5vfS17Y2guZW5kX2xpbmVub30ge3ByZX0ge2NoLm5hbWV9e3NpZyhjaCl9IikKICAgIHdhbGsodHJlZSwgMCkKICAgIGlmIGxlbihvdXQpID4gMjIwOgogICAgICAgIHByaW50KCJcbiIuam9pbihvdXRbOjIyMF0pICsgZiJcbi4uLiB7bGVuKG91dCkgLSAyMjB9IG1vcmUiKQogICAgZWxzZToKICAgICAgICBwcmludCgiXG4iLmpvaW4ob3V0KSBvciAiKG5vIGNsYXNzZXMgb3IgZnVuY3Rpb25zKSIpCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCnRyeToKICAgIGZyb20gX2NvbW1vbiBpbXBvcnQgY29hY2ggICMgbm9xYTogRTQwMgoKICAgIGNvYWNoKCkKZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxCiAgICBwYXNzCg==", "skills/toolkit/scripts/pk.py": "IiIiUGFyYWxsZWwtYXR0ZW1wdCAoUC1LKSBoZWxwZXJzLiBSdW4gZnJvbSAvd29ya3NwYWNlICh0aGUgbGVhZCkgb3IgZnJvbSBhIHNvbHZlciB3b3JrdHJlZSAvd29ya3NwYWNlLy53Ti4KCnB5dGhvbjMgLmc0YS9way5weSBzZXR1cCBLICAgICAgICAgIGNyZWF0ZSBLIGdpdCB3b3JrdHJlZXMgLncxLi53SyAoZ2l0LWV4Y2x1ZGVkKSB3aXRoIHRoZSB0b29sa2l0IGNvcGllZCBpbgpweXRob24zIC5nNGEvcGsucHkgY2xhaW0gTiAgICAgICAgICBzb2x2ZXIgTjogaWYgdGhlIG1haW4gdHJlZSBoYXMgbm8gZml4IHlldCwgYXBwbHkgd29ya3RyZWUgTidzIGRpZmYgdG8gaXQgKGF0b21pYykKcHl0aG9uMyAuZzRhL3BrLnB5IGV2YWwgICAgICAgICAgICAgbGVhZDogY3Jvc3MtZXZhbHVhdGUgYWxsIGNhbmRpZGF0ZXMgYW5kIHJlY29tbWVuZCBvbmUKcHl0aG9uMyAuZzRhL3BrLnB5IGFwcGx5IE58YXV0byAgICAgbGVhZDogbWFrZSB0aGUgbWFpbiB0cmVlIGNvbnRhaW4gZXhhY3RseSBjYW5kaWRhdGUgTidzIGNoYW5nZQpweXRob24zIC5nNGEvcGsucHkgc2hvdyBOICAgICAgICAgICBwcmludCBjYW5kaWRhdGUgTidzIGRpZmYKU29sdmVycyBzYXZlOiAvdG1wL3BrL3JlcHJvX04ucHkgKGV4aXQgMCA9IGV4cGVjdGVkIGJlaGF2aW9yKSwgL3RtcC9way90ZXN0c19OLnR4dCAocHl0ZXN0IHRhcmdldHMpLCAvdG1wL3BrL3N1bW1hcnlfTi50eHQKIiIiCmltcG9ydCBqc29uCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpQSyA9IHBhdGhsaWIuUGF0aChvcy5lbnZpcm9uLmdldCgiVE1QRElSIikgb3IgIi90bXAiKSAvICJwayIgICAjIHNhbWUgZGlyIHNoZWxsIGNvbW1hbmRzIHJlYWNoIGFzIC90bXAvcGsgKHNhbmRib3gtYXdhcmUpClRFU1RfUkVTVUxUUzogZGljdCA9IHt9CgoKZGVmIF9jZmcoKSAtPiBkaWN0OgogICAgdHJ5OgogICAgICAgIHJldHVybiBqc29uLmxvYWRzKChwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQgLyAiY29hY2hfY2ZnLmpzb24iKS5yZWFkX3RleHQoKSkKICAgIGV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgICAgIHJldHVybiB7fQoKCkNGRyA9IF9jZmcoKQpBTkNIT1IgPSBib29sKENGRy5nZXQoImFuY2hvciIpKSAgICAgICAgICAjIGNhbmRpZGF0ZSAxIGlzIHRoZSBtYWluIHRyZWUgaXRzZWxmIChhbmNob3Igc29sdmVyIGVkaXRzIC93b3Jrc3BhY2UpCkFOQ0hPUl9CT05VUyA9IGZsb2F0KENGRy5nZXQoImFuY2hvcl9ib251cyIsIDEuMCkpCgoKZGVmIG1haW5fcm9vdCgpIC0+IHBhdGhsaWIuUGF0aDoKICAgIHAgPSBwYXRobGliLlBhdGguY3dkKCkucmVzb2x2ZSgpCiAgICBmb3IgcSBpbiAocCwgKnAucGFyZW50cyk6CiAgICAgICAgZyA9IHEgLyAiLmdpdCIKICAgICAgICBpZiBnLmlzX2RpcigpOgogICAgICAgICAgICByZXR1cm4gcQogICAgICAgIGlmIGcuaXNfZmlsZSgpOiAgICMgaW5zaWRlIGEgd29ya3RyZWU6IHRoZSBtYWluIHRyZWUgaXMgaXRzIHBhcmVudCBkaXJlY3RvcnkKICAgICAgICAgICAgcmV0dXJuIHEucGFyZW50CiAgICByZXR1cm4gcAoKClJPT1QgPSBtYWluX3Jvb3QoKQoKCmRlZiBzaChjbWQsIGN3ZD1Ob25lLCBlbnY9Tm9uZSwgdGltZW91dD0xMjApOgogICAgdHJ5OgogICAgICAgIHIgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGN3ZD1jd2QsIGVudj1lbnYsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD10aW1lb3V0LAogICAgICAgICAgICAgICAgICAgICAgICAgICBzaGVsbD1pc2luc3RhbmNlKGNtZCwgc3RyKSkKICAgICAgICByZXR1cm4gci5yZXR1cm5jb2RlLCByLnN0ZG91dCArIHIuc3RkZXJyCiAgICBleGNlcHQgc3VicHJvY2Vzcy5UaW1lb3V0RXhwaXJlZDoKICAgICAgICByZXR1cm4gMTI0LCAiVElNRU9VVCIKCgpkZWYgd3QobikgLT4gcGF0aGxpYi5QYXRoOgogICAgcmV0dXJuIFJPT1QgaWYgKEFOQ0hPUiBhbmQgaW50KG4pID09IDEpIGVsc2UgUk9PVCAvIGYiLnd7bn0iCgoKZGVmIHdvcmt0cmVlcygpOgogICAgb3V0ID0gc29ydGVkKChpbnQocC5uYW1lWzI6XSksIHApIGZvciBwIGluIFJPT1QuZ2xvYigiLncqIikgaWYgcC5uYW1lWzI6XS5pc2RpZ2l0KCkgYW5kIChwIC8gIi5naXQiKS5leGlzdHMoKSkKICAgIGlmIEFOQ0hPUjoKICAgICAgICBvdXQgPSBzb3J0ZWQoW3ggZm9yIHggaW4gb3V0IGlmIHhbMF0gIT0gMV0gKyBbKDEsIFJPT1QpXSkKICAgIHJldHVybiBvdXQKCgpkZWYgY2FuZF9kaWZmKHBhdGg6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgc2goWyJnaXQiLCAiYWRkIiwgIi1OIiwgIi4iXSwgY3dkPXBhdGgpCiAgICByZXR1cm4gc2goWyJnaXQiLCAiZGlmZiIsICJIRUFEIiwgIi0tIiwgIi4iLCAiOihleGNsdWRlKS5nNGEiXSwgY3dkPXBhdGgpWzFdCgoKZGVmIGlzX3Rlc3Rpc2goZjogc3RyKSAtPiBib29sOgogICAgbiA9IHBhdGhsaWIuUHVyZVBvc2l4UGF0aChmKQogICAgcmV0dXJuIChuLm5hbWUuc3RhcnRzd2l0aCgidGVzdF8iKSBvciBuLm5hbWUuZW5kc3dpdGgoIl90ZXN0LnB5Iikgb3Igbi5uYW1lID09ICJjb25mdGVzdC5weSIKICAgICAgICAgICAgb3IgYW55KHggaW4gKCJ0ZXN0cyIsICJ0ZXN0IiwgInRlc3RpbmciKSBmb3IgeCBpbiBuLnBhcnRzWzotMV0pKQoKCmRlZiBzb3VyY2Vfb25seShkaWZmOiBzdHIpIC0+IHN0cjoKICAgICIiIkRyb3AgZmlsZSBzZWN0aW9ucyB0b3VjaGluZyB0ZXN0cy9jb25maWcgKHRoZSBncmFkZXIgZGlzY2FyZHMgdGhlbSBhbnl3YXkpLCBieXRlY29kZSBhbmQgYmluYXJ5IGZpbGVzLiIiIgogICAgc2VjdGlvbnMsIGN1ciA9IFtdLCBbXQogICAgZm9yIGxpbmUgaW4gZGlmZi5zcGxpdGxpbmVzKGtlZXBlbmRzPVRydWUpOgogICAgICAgIGlmIGxpbmUuc3RhcnRzd2l0aCgiZGlmZiAtLWdpdCAiKSBhbmQgY3VyOgogICAgICAgICAgICBzZWN0aW9ucy5hcHBlbmQoY3VyKQogICAgICAgICAgICBjdXIgPSBbXQogICAgICAgIGN1ci5hcHBlbmQobGluZSkKICAgIGlmIGN1cjoKICAgICAgICBzZWN0aW9ucy5hcHBlbmQoY3VyKQogICAgb3V0ID0gW10KICAgIGZvciBzZWMgaW4gc2VjdGlvbnM6CiAgICAgICAgbSA9IHJlLm1hdGNoKHIiXmRpZmYgLS1naXQgYS8oXFMrKSBiLyhcUyspIiwgc2VjWzBdKQogICAgICAgIGlmIG06CiAgICAgICAgICAgIGYgPSBtLmdyb3VwKDIpCiAgICAgICAgICAgIGlmIChpc190ZXN0aXNoKGYpIG9yIHBhdGhsaWIuUHVyZVBvc2l4UGF0aChmKS5uYW1lIGluICgicHl0ZXN0LmluaSIsICJweXByb2plY3QudG9tbCIsICJzZXR1cC5jZmciLCAidG94LmluaSIpCiAgICAgICAgICAgICAgICAgICAgb3IgIl9fcHljYWNoZV9fLyIgaW4gZiBvciBmLmVuZHN3aXRoKCgiLnB5YyIsICIucHlvIikpCiAgICAgICAgICAgICAgICAgICAgb3IgYW55KGxuLnN0YXJ0c3dpdGgoKCJHSVQgYmluYXJ5IHBhdGNoIiwgIkJpbmFyeSBmaWxlcyAiKSkgZm9yIGxuIGluIHNlYykpOgogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICBvdXQuZXh0ZW5kKHNlYykKICAgIHJldHVybiAiIi5qb2luKG91dCkKCgpkZWYgcHlfb2socGF0aDogcGF0aGxpYi5QYXRoKSAtPiBib29sOgogICAgIiIiU3ludGF4IGNoZWNrIHdpdGhvdXQgd3JpdGluZyBieXRlY29kZSBpbnRvIHRoZSByZXBvc2l0b3J5LiIiIgogICAgdHJ5OgogICAgICAgIGNvbXBpbGUocGF0aC5yZWFkX3RleHQoZW5jb2Rpbmc9InV0Zi04IiwgZXJyb3JzPSJyZXBsYWNlIiksIHN0cihwYXRoKSwgImV4ZWMiLCBkb250X2luaGVyaXQ9VHJ1ZSkKICAgICAgICByZXR1cm4gVHJ1ZQogICAgZXhjZXB0IFN5bnRheEVycm9yOgogICAgICAgIHJldHVybiBGYWxzZQogICAgZXhjZXB0IEV4Y2VwdGlvbjogICMgbm9xYTogQkxFMDAxICAobnVsbCBieXRlcywgb2RkIGVuY29kaW5nczogbm90IHRoaXMgY2hlY2sncyBidXNpbmVzcykKICAgICAgICByZXR1cm4gVHJ1ZQoKCmRlZiBlbnZfZm9yKHBhdGg6IHBhdGhsaWIuUGF0aCk6CiAgICBlbnYgPSBkaWN0KG9zLmVudmlyb24sIFBZVEhPTkRPTlRXUklURUJZVEVDT0RFPSIxIikKICAgIGV4dHJhID0gW3N0cihwKSBmb3IgcCBpbiAocGF0aCAvICJzcmMiLCBwYXRoKSBpZiBwLmlzX2RpcigpXQogICAgZW52WyJQWVRIT05QQVRIIl0gPSBvcy5wYXRoc2VwLmpvaW4oZXh0cmEgKyAoW2VudlsiUFlUSE9OUEFUSCJdXSBpZiBlbnYuZ2V0KCJQWVRIT05QQVRIIikgZWxzZSBbXSkpCiAgICByZXR1cm4gZW52CgoKZGVmIHJvb3RfZGlydHkoKSAtPiBib29sOgogICAgZCA9IHNoKFsiZ2l0IiwgImRpZmYiLCAiSEVBRCIsICItLXN0YXQiXSwgY3dkPVJPT1QpWzFdLnN0cmlwKCkKICAgIHUgPSBbeCBmb3IgeCBpbiBzaChbImdpdCIsICJzdGF0dXMiLCAiLS1wb3JjZWxhaW4iXSwgY3dkPVJPT1QpWzFdLnNwbGl0bGluZXMoKSBpZiB4LnN0YXJ0c3dpdGgoIj8/IildCiAgICByZXR1cm4gYm9vbChkIG9yIHUpCgoKZGVmIHJlc2V0X3Jvb3QoKSAtPiBOb25lOgogICAgc2goWyJnaXQiLCAiY2hlY2tvdXQiLCAiLS0iLCAiLiJdLCBjd2Q9Uk9PVCkKICAgIHNoKFsiZ2l0IiwgImNsZWFuIiwgIi1mZHEiXSwgY3dkPVJPT1QpICAgIyBleGNsdWRlZCBkaXJzICgud04sIC5nNGEpIHN1cnZpdmU6IG5vIC14CgoKZGVmIGdpdF9hcHBseShwOiBwYXRobGliLlBhdGgpOgogICAgY29kZSwgb3V0ID0gc2goWyJnaXQiLCAiYXBwbHkiLCAiLS13aGl0ZXNwYWNlPW5vd2FybiIsIHN0cihwKV0sIGN3ZD1ST09UKQogICAgaWYgY29kZSAhPSAwOgogICAgICAgIGNvZGUsIG91dCA9IHNoKFsiZ2l0IiwgImFwcGx5IiwgIi0tM3dheSIsICItLXdoaXRlc3BhY2U9bm93YXJuIiwgc3RyKHApXSwgY3dkPVJPT1QpCiAgICByZXR1cm4gY29kZSwgb3V0CgoKZGVmIHNuYXBzaG90KG46IGludCk6CiAgICBwID0gUEsgLyBmInNuYXBfe2ludChuKX0uZGlmZiIKICAgIHJldHVybiBwLnJlYWRfdGV4dCgpIGlmIHAuZXhpc3RzKCkgZWxzZSBOb25lCgoKZGVmIGFwcGx5X3RvX3Jvb3QobjogaW50KSAtPiBzdHI6CiAgICBpZiBBTkNIT1IgYW5kIGludChuKSA9PSAxOgogICAgICAgIHNuYXAgPSBzbmFwc2hvdCgxKQogICAgICAgIGlmIHNuYXAgaXMgbm90IE5vbmUgYW5kIHNvdXJjZV9vbmx5KGNhbmRfZGlmZihST09UKSkgIT0gc25hcDogICAjIHJlc3RvcmUgZXhhY3RseSB3aGF0IHRoZSBhbmNob3IgbWFkZQogICAgICAgICAgICByZXNldF9yb290KCkKICAgICAgICAgICAgUEsubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKICAgICAgICAgICAgKFBLIC8gImNhbmRfMS5kaWZmIikud3JpdGVfdGV4dChzbmFwKQogICAgICAgICAgICBpZiBzbmFwLnN0cmlwKCk6CiAgICAgICAgICAgICAgICBnaXRfYXBwbHkoUEsgLyAiY2FuZF8xLmRpZmYiKQogICAgICAgICAgICByZXR1cm4gImtlcHQgdGhlIG1haW4gdHJlZSdzIG93biBmaXggKGNhbmRpZGF0ZSAxLCByZXN0b3JlZCBmcm9tIGl0cyBzbmFwc2hvdCkiCiAgICAgICAgcmV0dXJuICJrZXB0IHRoZSBtYWluIHRyZWUncyBvd24gZml4IChjYW5kaWRhdGUgMSkiCiAgICBkaWZmID0gc25hcHNob3QobikKICAgIGlmIGRpZmYgaXMgTm9uZToKICAgICAgICBkaWZmID0gc291cmNlX29ubHkoY2FuZF9kaWZmKHd0KG4pKSkKICAgIGlmIG5vdCBkaWZmLnN0cmlwKCk6CiAgICAgICAgcmV0dXJuIGYiY2FuZGlkYXRlIHtufSBoYXMgbm8gc291cmNlIGNoYW5nZXMiCiAgICBQSy5ta2RpcihleGlzdF9vaz1UcnVlKQogICAgcHJldiA9IFBLIC8gInJvb3RfYmVmb3JlLmRpZmYiICAgIyB3aGF0IHRoZSBtYWluIHRyZWUgaG9sZHMgbm93IChyZXN0b3JlZCBpZiB0aGlzIGFwcGx5IGZhaWxzKQogICAgcHJldi53cml0ZV90ZXh0KHNvdXJjZV9vbmx5KGNhbmRfZGlmZihST09UKSkpCiAgICByZXNldF9yb290KCkKICAgIHAgPSBQSyAvIGYiY2FuZF97bn0uZGlmZiIKICAgIHAud3JpdGVfdGV4dChkaWZmKQogICAgY29kZSwgb3V0ID0gZ2l0X2FwcGx5KHApCiAgICBpZiBjb2RlICE9IDA6CiAgICAgICAgcmVzZXRfcm9vdCgpCiAgICAgICAgcmVzdG9yZWQgPSBwcmV2LnJlYWRfdGV4dCgpLnN0cmlwKCkgYW5kIGdpdF9hcHBseShwcmV2KVswXSA9PSAwCiAgICAgICAgcmV0dXJuIGYiRkFJTEVEIHRvIGFwcGx5IGNhbmRpZGF0ZSB7bn0iICsgKCIgKG1haW4gdHJlZSByZXN0b3JlZCB0byBpdHMgcHJldmlvdXMgZml4KSIgaWYgcmVzdG9yZWQgZWxzZSAiIikgKyBcCiAgICAgICAgICAgIGYiOiB7b3V0Wy0zMDA6XX0iCiAgICBzdGF0ID0gc2goWyJnaXQiLCAiZGlmZiIsICJIRUFEIiwgIi0tc3RhdCJdLCBjd2Q9Uk9PVClbMV0uc3RyaXAoKS5zcGxpdGxpbmVzKCkKICAgIHJldHVybiBmImFwcGxpZWQgY2FuZGlkYXRlIHtufSB0byBtYWluIHRyZWU6ICIgKyAoc3RhdFstMV0gaWYgc3RhdCBlbHNlICJubyBkaWZmIikKCgpkZWYgY21kX3NldHVwKGs6IGludCkgLT4gTm9uZToKICAgIFBLLm1rZGlyKGV4aXN0X29rPVRydWUpCiAgICBleGNsID0gUk9PVCAvICIuZ2l0IiAvICJpbmZvIiAvICJleGNsdWRlIgogICAgY3VyID0gZXhjbC5yZWFkX3RleHQoKSBpZiBleGNsLmV4aXN0cygpIGVsc2UgIiIKICAgIGFkZCA9IFtmIi53e2l9LyIgZm9yIGkgaW4gcmFuZ2UoMCwgayArIDEpIGlmIGYiLnd7aX0vIiBub3QgaW4gY3VyXSArIChbIi5nNGEvIl0gaWYgIi5nNGEvIiBub3QgaW4gY3VyIGVsc2UgW10pCiAgICBpZiBhZGQ6CiAgICAgICAgZXhjbC53cml0ZV90ZXh0KGN1ciArICgiIiBpZiBjdXIuZW5kc3dpdGgoIlxuIikgb3Igbm90IGN1ciBlbHNlICJcbiIpICsgIlxuIi5qb2luKGFkZCkgKyAiXG4iKQogICAgaWYgQU5DSE9SOgogICAgICAgIChQSyAvICJhY3RpdmUiKS53cml0ZV90ZXh0KCJzb2x2ZXJzIHJ1bm5pbmciKQogICAgZm9yIGkgaW4gcmFuZ2UoMCwgayArIDEpOiAgICMgLncwID0gcHJpc3RpbmUgYmFzZWxpbmUgdXNlZCBvbmx5IGJ5IGBldmFsYCB0byB2YWxpZGF0ZSByZXByb3MvdGVzdHMKICAgICAgICBpZiBBTkNIT1IgYW5kIGkgPT0gMToKICAgICAgICAgICAgY29udGludWUKICAgICAgICBpZiBub3QgKHd0KGkpIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgY29kZSwgb3V0ID0gc2goWyJnaXQiLCAid29ya3RyZWUiLCAiYWRkIiwgIi0tZGV0YWNoIiwgIi1mIiwgc3RyKHd0KGkpKSwgIkhFQUQiXSwgY3dkPVJPT1QsIHRpbWVvdXQ9MzAwKQogICAgICAgICAgICBpZiBjb2RlICE9IDA6CiAgICAgICAgICAgICAgICBwcmludChmIndvcmt0cmVlIC53e2l9IGZhaWxlZDoge291dFstMzAwOl19IikKICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgaWYgKFJPT1QgLyAiLmc0YSIpLmlzX2RpcigpOgogICAgICAgICAgICBzaHV0aWwuY29weXRyZWUoUk9PVCAvICIuZzRhIiwgd3QoaSkgLyAiLmc0YSIsIGRpcnNfZXhpc3Rfb2s9VHJ1ZSkKICAgIHByaW50KGYicmVhZHk6IHsnLCAnLmpvaW4oZicud3tpfScgZm9yIGksIHAgaW4gd29ya3RyZWVzKCkgaWYgaSA+IDAgYW5kIHAgIT0gUk9PVCl9IHwgc2hhcmVkIG5vdGVzIGRpciAvdG1wL3BrIikKCgpkZWYgY21kX2NsYWltKG46IGludCkgLT4gTm9uZToKICAgIFBLLm1rZGlyKGV4aXN0X29rPVRydWUpCiAgICBpZiBBTkNIT1I6ICAgIyB0aGUgbWFpbiB0cmVlIGJlbG9uZ3MgdG8gdGhlIGFuY2hvciBlbmdpbmVlcjogbmV2ZXIgcmVzZXQgaXQgZnJvbSBhIGNvcHkgd2hpbGUgc29sdmVycyBydW4KICAgICAgICBwcmludCgibm90aGluZyB0byBjbGFpbTogdGhlIGxlYWQgY29tcGFyZXMgZXZlcnkgY29weSBhdCB0aGUgZW5kLiBSZXBseSB3aXRoIHlvdXIgb25lLWxpbmUgc3VtbWFyeS4iKQogICAgICAgIHJldHVybgogICAgZCA9IHNvdXJjZV9vbmx5KGNhbmRfZGlmZih3dChuKSkpCiAgICBpZiBub3QgZC5zdHJpcCgpOgogICAgICAgIHByaW50KGYiY2FuZGlkYXRlIHtufTogbm8gc291cmNlIGNoYW5nZXMgdG8gY2xhaW0iKQogICAgICAgIHJldHVybgogICAgZmlsZXMgPSBzb3J0ZWQoc2V0KHJlLmZpbmRhbGwociJeXCtcK1wrIGIvKFxTKykiLCBkLCByZS5NKSkpCiAgICBpZiBub3QgYWxsKHB5X29rKHd0KG4pIC8gZikgZm9yIGYgaW4gZmlsZXMgaWYgZi5lbmRzd2l0aCgiLnB5IikgYW5kICh3dChuKSAvIGYpLmV4aXN0cygpKToKICAgICAgICBwcmludChmImNhbmRpZGF0ZSB7bn0gaGFzIGEgc3ludGF4IGVycm9yOiBmaXggaXQsIHRoZW4gY2xhaW0gYWdhaW4iKQogICAgICAgIHJldHVybgogICAgaWYgbm90IHNlbWFudGljX2NoYW5nZShuLCBmaWxlcyk6ICAgIyBvbmx5IHJlYWwgY29kZSBjaGFuZ2VzIG1heSBiZWNvbWUgdGhlIG1haW4gdHJlZSdzIGZhbGxiYWNrCiAgICAgICAgcHJpbnQoZiJjYW5kaWRhdGUge259IGNoYW5nZXMgbm8gY29kZSAoY29tbWVudHMvd2hpdGVzcGFjZSBvbmx5KTsgaXQgc3RheXMgaW4gLnd7bn0gZm9yIHRoZSBsZWFkIHRvIGNvbXBhcmUiKQogICAgICAgIHJldHVybgogICAgdHJ5OgogICAgICAgIG9zLm1rZGlyKFBLIC8gImNsYWltZWQiKQogICAgZXhjZXB0IEZpbGVFeGlzdHNFcnJvcjoKICAgICAgICB3aG8gPSAoUEsgLyAiY2xhaW1lZF9ieSIpLnJlYWRfdGV4dCgpLnN0cmlwKCkgaWYgKFBLIC8gImNsYWltZWRfYnkiKS5leGlzdHMoKSBlbHNlICI/IgogICAgICAgIHByaW50KGYibWFpbiB0cmVlIGFscmVhZHkgaG9sZHMgY2FuZGlkYXRlIHt3aG99OyB5b3VyIGNhbmRpZGF0ZSBzdGF5cyBpbiAud3tufSBmb3IgdGhlIGxlYWQgdG8gY29tcGFyZSIpCiAgICAgICAgcmV0dXJuCiAgICAoUEsgLyAiY2xhaW1lZF9ieSIpLndyaXRlX3RleHQoc3RyKG4pKQogICAgcHJpbnQoYXBwbHlfdG9fcm9vdChuKSkKCgpkZWYgcnVuX3JlcHJvKHNjcmlwdDogcGF0aGxpYi5QYXRoLCBwYXRoOiBwYXRobGliLlBhdGgsIHRpbWVvdXQ6IGZsb2F0ID0gMzApIC0+IGJvb2w6CiAgICBpbXBvcnQgdGVtcGZpbGUKICAgIHdpdGggdGVtcGZpbGUuVGVtcG9yYXJ5RGlyZWN0b3J5KHByZWZpeD0icGtydW5fIikgYXMgc2NyYXRjaDoKICAgICAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCBzdHIoc2NyaXB0KV0sIGN3ZD1zY3JhdGNoLCBlbnY9ZW52X2ZvcihwYXRoKSwgdGltZW91dD10aW1lb3V0KQogICAgcmV0dXJuIGNvZGUgPT0gMAoKCmRlZiBjaGFuZ2VkX2xpbmVzKGRpZmY6IHN0cikgLT4gc2V0OgogICAgIiIiV2hpdGVzcGFjZS1pbnNlbnNpdGl2ZSAoZmlsZSwgc2lnbiwgbGluZSkgc2V0IG9mIGEgZGlmZidzIGNoYW5nZWQgbGluZXMuIiIiCiAgICBvdXQsIGN1ciA9IHNldCgpLCAiIgogICAgZm9yIGxuIGluIGRpZmYuc3BsaXRsaW5lcygpOgogICAgICAgIGlmIGxuLnN0YXJ0c3dpdGgoIisrKyAiKToKICAgICAgICAgICAgY3VyID0gbG5bNjpdIGlmIGxuLnN0YXJ0c3dpdGgoIisrKyBiLyIpIGVsc2UgbG5bNDpdCiAgICAgICAgZWxpZiBsbls6MV0gaW4gIistIiBhbmQgbG5bOjNdIG5vdCBpbiAoIisrKyIsICItLS0iKToKICAgICAgICAgICAgcyA9IHJlLnN1YihyIlxzKyIsICIiLCBsblsxOl0pCiAgICAgICAgICAgIGlmIHM6CiAgICAgICAgICAgICAgICBvdXQuYWRkKChjdXIsIGxuWzBdLCBzKSkKICAgIHJldHVybiBvdXQKCgpkZWYgc2ltaWxhcml0eShhOiBzZXQsIGI6IHNldCkgLT4gZmxvYXQ6CiAgICAiIiJKYWNjYXJkIG92ZXJsYXAgb2YgdHdvIGNhbmRpZGF0ZXMnIGNoYW5nZWQgbGluZXMgKDEuMCA9IHNhbWUgY2hhbmdlKS4iIiIKICAgIHJldHVybiBsZW4oYSAmIGIpIC8gbGVuKGEgfCBiKSBpZiAoYSBvciBiKSBlbHNlIDAuMAoKCmRlZiBzZW1hbnRpY19jaGFuZ2UobjogaW50LCBmaWxlczogbGlzdCkgLT4gYm9vbDoKICAgICIiIkZhbHNlIHdoZW4gZXZlcnkgY2hhbmdlZCBQeXRob24gZmlsZSBwYXJzZXMgdG8gdGhlIHNhbWUgQVNUIGFzIHRoZSBvcmlnaW5hbCAoY29tbWVudC93aGl0ZXNwYWNlLW9ubHkgZWRpdCkuIiIiCiAgICBpbXBvcnQgYXN0CiAgICBiYXNlID0gd3QoMCkKICAgIGlmIG5vdCAoYmFzZSAvICIuZ2l0IikuZXhpc3RzKCk6CiAgICAgICAgcmV0dXJuIFRydWUKICAgIGZvciBmIGluIGZpbGVzOgogICAgICAgIGEsIGIgPSBiYXNlIC8gZiwgd3QobikgLyBmCiAgICAgICAgaWYgbm90IGYuZW5kc3dpdGgoIi5weSIpIG9yIG5vdCBhLmV4aXN0cygpIG9yIG5vdCBiLmV4aXN0cygpOgogICAgICAgICAgICByZXR1cm4gVHJ1ZQogICAgICAgIHRyeToKICAgICAgICAgICAgaWYgYXN0LmR1bXAoYXN0LnBhcnNlKGEucmVhZF90ZXh0KGVycm9ycz0icmVwbGFjZSIpKSkgIT0gYXN0LmR1bXAoYXN0LnBhcnNlKGIucmVhZF90ZXh0KGVycm9ycz0icmVwbGFjZSIpKSk6CiAgICAgICAgICAgICAgICByZXR1cm4gVHJ1ZQogICAgICAgIGV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgICAgICAgICByZXR1cm4gVHJ1ZQogICAgcmV0dXJuIEZhbHNlCgoKZGVmIHJlbGF0ZWRfdGVzdHMoYmFzZTogcGF0aGxpYi5QYXRoLCBmaWxlczogbGlzdCwgbGltaXQ6IGludCA9IDIpIC0+IGxpc3Q6CiAgICAiIiJUb3AgcmVsYXRlZCBleGlzdGluZyB0ZXN0IGZpbGUgcGVyIGNoYW5nZWQgc291cmNlIGZpbGUgKHRvb2xraXQgcnQucHkgaGV1cmlzdGljKSwgcnVuIGluIHRoZSBwcmlzdGluZSBjb3B5LiIiIgogICAgc3JjcyA9IFtmIGZvciBmIGluIGZpbGVzIGlmIGYuZW5kc3dpdGgoIi5weSIpIGFuZCBub3QgaXNfdGVzdGlzaChmKV0KICAgIGlmIG5vdCBzcmNzIG9yIG5vdCAoYmFzZSAvICIuZzRhIiAvICJydC5weSIpLmV4aXN0cygpOgogICAgICAgIHJldHVybiBbXQogICAgXywgb3V0ID0gc2goW3N5cy5leGVjdXRhYmxlLCBzdHIoYmFzZSAvICIuZzRhIiAvICJydC5weSIpLCAqc3Jjc1s6NF1dLCBjd2Q9YmFzZSwgdGltZW91dD0yMCkKICAgIHBpY2tzLCB0YWtlID0gW10sIEZhbHNlCiAgICBmb3IgbG4gaW4gb3V0LnNwbGl0bGluZXMoKToKICAgICAgICBpZiBsbi5zdGFydHN3aXRoKCI9PSB0ZXN0cyBmb3IiKToKICAgICAgICAgICAgdGFrZSA9IFRydWUKICAgICAgICAgICAgY29udGludWUKICAgICAgICBtID0gcmUubWF0Y2gociJeXHMrKFxTK1wucHkpXHMrXFsoW15cXV0qKVxdIiwgbG4pCiAgICAgICAgbm0gPSBwYXRobGliLlB1cmVQb3NpeFBhdGgobS5ncm91cCgxKSkubmFtZSBpZiBtIGVsc2UgIiIKICAgICAgICBpZiB0YWtlIGFuZCBtIGFuZCAobm0uc3RhcnRzd2l0aCgidGVzdF8iKSBvciBubS5lbmRzd2l0aCgiX3Rlc3QucHkiKSkgYW5kIFwKICAgICAgICAgICAgICAgICgiaW1wb3J0cyIgaW4gbS5ncm91cCgyKSBvciAibmFtZSIgaW4gbS5ncm91cCgyKSk6ICAgIyB0ZXN0IG1vZHVsZXMgb25seSAobm90IHRlc3RzL2RhdGEvIGlucHV0cykKICAgICAgICAgICAgaWYgbS5ncm91cCgxKSBub3QgaW4gcGlja3M6CiAgICAgICAgICAgICAgICBwaWNrcy5hcHBlbmQobS5ncm91cCgxKSkKICAgICAgICAgICAgdGFrZSA9IEZhbHNlICAgIyB0b3AtMSBwZXIgc291cmNlIGZpbGUKICAgIHJldHVybiBwaWNrc1s6bGltaXRdCgoKZGVmIGNtZF9ldmFsKCkgLT4gTm9uZToKICAgIGltcG9ydCBjb2xsZWN0aW9ucwogICAgaW1wb3J0IHRpbWUKICAgIHRfc3RhcnQgPSB0aW1lLnRpbWUoKQogICAgYnVkZ2V0ID0gZmxvYXQob3MuZW52aXJvbi5nZXQoIkc0QV9QS19FVkFMX1MiLCAiODAiKSkgICAjIHN0YXkgd2VsbCBpbnNpZGUgdGhlIHRvb2wtY2FsbCB0aW1lb3V0CgogICAgZGVmIGxlZnQoKSAtPiBmbG9hdDoKICAgICAgICByZXR1cm4gYnVkZ2V0IC0gKHRpbWUudGltZSgpIC0gdF9zdGFydCkKICAgIGNhbmRzID0ge30KICAgIFBLLm1rZGlyKGV4aXN0X29rPVRydWUpCiAgICBmb3Igb2xkIGluIFBLLmdsb2IoInNuYXBfKi5kaWZmIik6CiAgICAgICAgb2xkLnVubGluaygpCiAgICBmb3IgbiwgcCBpbiB3b3JrdHJlZXMoKToKICAgICAgICBpZiBuID09IDA6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgZCA9IHNvdXJjZV9vbmx5KGNhbmRfZGlmZihwKSkKICAgICAgICAoUEsgLyBmInNuYXBfe259LmRpZmYiKS53cml0ZV90ZXh0KGQpICAgIyB3aGF0IGFwcGx5IHVzZXMsIHdoYXRldmVyIHRoZSBjaGVja3MgYmVsb3cgZG8gdG8gdGhlIHRyZWVzCiAgICAgICAgaWYgZC5zdHJpcCgpOgogICAgICAgICAgICBjYW5kc1tuXSA9IGQKICAgIGlmIG5vdCBjYW5kczoKICAgICAgICBwcmludCgiTk8gRklYOiBuZWl0aGVyIHRoZSBtYWluIHRyZWUgbm9yIGFueSBzb2x2ZXIgY29weSBoYXMgYSBzb3VyY2UgY2hhbmdlLiBEbyBOT1QgY2FsbCBzdWJtaXRfcGF0Y2ggeWV0OiAiCiAgICAgICAgICAgICAgImZpeCB0aGUgaXNzdWUgeW91cnNlbGYgbm93IGluIHRoZSBtYWluIHRyZWUgKGZpbmQgdGhlIGNvZGUgd2l0aCBgZ2l0IGdyZXAgLW4gTkFNRSAtLSAnKi5weSdgLCByZWFkIGl0LCAiCiAgICAgICAgICAgICAgImNoYW5nZSBpdCB3aXRoIGVkaXRfZmlsZSksIHRoZW4gY2FsbCBzdWJtaXRfcGF0Y2guIikKICAgICAgICByZXR1cm4KICAgIHJlcHJvcyA9IHtuOiBQSyAvIGYicmVwcm9fe259LnB5IiBmb3IgbiBpbiByYW5nZSgxLCAxMCkgaWYgKFBLIC8gZiJyZXByb197bn0ucHkiKS5leGlzdHMoKX0KICAgIHRlc3RzID0ge30KICAgIGZvciBuIGluIGNhbmRzOgogICAgICAgIGYgPSBQSyAvIGYidGVzdHNfe259LnR4dCIKICAgICAgICBpZiBmLmV4aXN0cygpOgogICAgICAgICAgICB0ZXN0c1tuXSA9IFt0IGZvciB0IGluIGYucmVhZF90ZXh0KCkuc3BsaXQoKSBpZiB0LnN0cmlwKCldWzozXQogICAgbGluZXMgPSB7bjogY2hhbmdlZF9saW5lcyhkKSBmb3IgbiwgZCBpbiBjYW5kcy5pdGVtcygpfQogICAgYmFzZSA9IHd0KDApIGlmICh3dCgwKSAvICIuZ2l0IikuZXhpc3RzKCkgZWxzZSBOb25lCiAgICBpZiBiYXNlIGlzIG5vdCBOb25lOiAgICMgYSByZXBybyBvbmx5IGNvdW50cyBpZiBpdCBGQUlMUyBvbiB0aGUgb3JpZ2luYWwgY29kZQogICAgICAgIGludmFsaWQgPSBbbSBmb3IgbSwgc2MgaW4gcmVwcm9zLml0ZW1zKCkgaWYgcnVuX3JlcHJvKHNjLCBiYXNlLCB0aW1lb3V0PW1heCgzLjAsIG1pbigyMC4wLCBsZWZ0KCkgLSA1MCkpKV0KICAgICAgICBmb3IgbSBpbiBpbnZhbGlkOgogICAgICAgICAgICByZXByb3MucG9wKG0pCiAgICBlbHNlOgogICAgICAgIGludmFsaWQgPSBbXQogICAgIyBhdCBtb3N0IDMgdGVzdCB0YXJnZXRzICh0aGUgb25lcyBtb3N0IHNvbHZlcnMgY2hvc2UpLCBzbyB0aGUgd2hvbGUgZXZhbCBmaXRzIGl0cyB0aW1lIGJ1ZGdldAogICAgdm90ZXMgPSBjb2xsZWN0aW9ucy5Db3VudGVyKHQgZm9yIHRzIGluIHRlc3RzLnZhbHVlcygpIGZvciB0IGluIGRpY3QuZnJvbWtleXModHMpKQogICAgdGVzdF90YXJnZXRzID0gW3QgZm9yIHQsIF8gaW4gdm90ZXMubW9zdF9jb21tb24oMyldCiAgICBhdXRvID0gW10KICAgIGlmIGJhc2UgaXMgbm90IE5vbmUgYW5kIGxlbih0ZXN0X3RhcmdldHMpIDwgMjogICAjIG5vIHJlbGlhbmNlIG9uIHNvbHZlcnM6IHRoZSByZWxhdGVkIHRlc3RzIG9mIHRoZSBjaGFuZ2VkIGZpbGVzCiAgICAgICAgY2hhbmdlZCA9IHNvcnRlZCh7ZiBmb3IgZCBpbiBjYW5kcy52YWx1ZXMoKSBmb3IgZiBpbiByZS5maW5kYWxsKHIiXlwrXCtcKyBiLyhcUyspIiwgZCwgcmUuTSl9KQogICAgICAgIGF1dG8gPSBbeCBmb3IgeCBpbiByZWxhdGVkX3Rlc3RzKGJhc2UsIGNoYW5nZWQpIGlmIHggbm90IGluIHRlc3RfdGFyZ2V0c10KICAgICAgICB0ZXN0X3RhcmdldHMgKz0gYXV0b1s6IDIgLSBsZW4odGVzdF90YXJnZXRzKV0KICAgIGJhc2VfcmVkLCBza2lwcGVkID0gW10sIFtdCiAgICBpZiBiYXNlIGlzIG5vdCBOb25lIGFuZCB0ZXN0X3RhcmdldHM6ICAgIyBrZWVwIG9ubHkgdGFyZ2V0cyB0aGF0IHBhc3Mgb24gdGhlIG9yaWdpbmFsIGNvZGUgKHJlZ3Jlc3Npb24gZ3VhcmQpCiAgICAgICAga2VlcCA9IFtdCiAgICAgICAgZm9yIHQgaW4gdGVzdF90YXJnZXRzOgogICAgICAgICAgICBpZiBsZWZ0KCkgPCAzNToKICAgICAgICAgICAgICAgIHNraXBwZWQuYXBwZW5kKHQpCiAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicHl0ZXN0IiwgdCwgIi1xIiwgIi14IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiXSwgY3dkPWJhc2UsCiAgICAgICAgICAgICAgICAgICAgICAgICBlbnY9ZW52X2ZvcihiYXNlKSwgdGltZW91dD1taW4oNDUuMCwgbGVmdCgpIC0gMzApKQogICAgICAgICAgICAoa2VlcCBpZiBjb2RlID09IDAgZWxzZSBiYXNlX3JlZCkuYXBwZW5kKHQpCiAgICAgICAgdGVzdF90YXJnZXRzID0ga2VlcAogICAgZ2xvYmFsIFRFU1RfUkVTVUxUUwogICAgVEVTVF9SRVNVTFRTID0ge30KICAgIGlmIHRlc3RfdGFyZ2V0cyBhbmQgbGVmdCgpID4gMjA6ICAgIyBydW4gZXZlcnkgY2FuZGlkYXRlJ3Mgd29ya3RyZWUgYWdhaW5zdCB0aGUgY2hvc2VuIHRlc3RzLCBpbiBwYXJhbGxlbAogICAgICAgIGZyb20gY29uY3VycmVudC5mdXR1cmVzIGltcG9ydCBUaHJlYWRQb29sRXhlY3V0b3IKICAgICAgICB0X2xpbSA9IG1pbig0NS4wLCBsZWZ0KCkgLSAxNSkKCiAgICAgICAgZGVmIF90KG4pOgogICAgICAgICAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicHl0ZXN0IiwgKnRlc3RfdGFyZ2V0cywgIi1xIiwgIi14IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiXSwKICAgICAgICAgICAgICAgICAgICAgICAgIGN3ZD13dChuKSwgZW52PWVudl9mb3Iod3QobikpLCB0aW1lb3V0PXRfbGltKQogICAgICAgICAgICByZXR1cm4gbiwgKGNvZGUgPT0gMCBpZiBjb2RlICE9IDEyNCBlbHNlIE5vbmUpCiAgICAgICAgd2l0aCBUaHJlYWRQb29sRXhlY3V0b3IobWF4X3dvcmtlcnM9bGVuKGNhbmRzKSkgYXMgZXg6CiAgICAgICAgICAgIFRFU1RfUkVTVUxUUyA9IGRpY3QoZXgubWFwKF90LCBsaXN0KGNhbmRzKSkpCiAgICByb3dzID0gW10KICAgIGZvciBuLCBkIGluIGNhbmRzLml0ZW1zKCk6CiAgICAgICAgZmlsZXMgPSBzb3J0ZWQoc2V0KHJlLmZpbmRhbGwociJeXCtcK1wrIGIvKFxTKykiLCBkLCByZS5NKSkpCiAgICAgICAgYWRkZWQgPSBzdW0oMSBmb3IgbG4gaW4gZC5zcGxpdGxpbmVzKCkgaWYgbG4uc3RhcnRzd2l0aCgiKyIpIGFuZCBub3QgbG4uc3RhcnRzd2l0aCgiKysrIikpCiAgICAgICAgcmVtb3ZlZCA9IHN1bSgxIGZvciBsbiBpbiBkLnNwbGl0bGluZXMoKSBpZiBsbi5zdGFydHN3aXRoKCItIikgYW5kIG5vdCBsbi5zdGFydHN3aXRoKCItLS0iKSkKICAgICAgICBzeW50YXhfb2sgPSBhbGwocHlfb2sod3QobikgLyBmKSBmb3IgZiBpbiBmaWxlcyBpZiBmLmVuZHN3aXRoKCIucHkiKSBhbmQgKHd0KG4pIC8gZikuZXhpc3RzKCkpCiAgICAgICAgcmVwcm9fcGFzcyA9IHttOiBydW5fcmVwcm8ocywgd3QobiksIHRpbWVvdXQ9bWF4KDIuMCwgbWluKDE1LjAsIGxlZnQoKSAvIG1heCgxLCBsZW4ocmVwcm9zKSAqIGxlbihjYW5kcykpKSkpCiAgICAgICAgICAgICAgICAgICAgICBmb3IgbSwgcyBpbiByZXByb3MuaXRlbXMoKX0KICAgICAgICB0cGFzcyA9IFRFU1RfUkVTVUxUUy5nZXQobikKICAgICAgICAjIGNvbnNlbnN1czogaG93IG11Y2ggb2YgdGhpcyBjaGFuZ2UgdGhlIG90aGVyIGNhbmRpZGF0ZXMgYWxzbyBtYWRlIChpbmRlcGVuZGVudCBhdHRlbXB0cyB0aGF0IGFncmVlIGFyZQogICAgICAgICMgbW9yZSBvZnRlbiByaWdodDsgZXhhY3QgZHVwbGljYXRlcyBjb3VudCAxLjAgZWFjaCkKICAgICAgICBhZ3JlZSA9IHJvdW5kKHN1bShzaW1pbGFyaXR5KGxpbmVzW25dLCBsaW5lc1ttXSkgZm9yIG0gaW4gY2FuZHMgaWYgbSAhPSBuKSwgMikKICAgICAgICBzdW1tID0gKFBLIC8gZiJzdW1tYXJ5X3tufS50eHQiKS5yZWFkX3RleHQoKS5zdHJpcCgpWzoyMDBdIGlmIChQSyAvIGYic3VtbWFyeV97bn0udHh0IikuZXhpc3RzKCkgZWxzZSAiIgogICAgICAgIHNlbWFudGljID0gc2VtYW50aWNfY2hhbmdlKG4sIGZpbGVzKQogICAgICAgIHNjb3JlID0gKDMgKiBzdW0ocmVwcm9fcGFzcy52YWx1ZXMoKSkgKyAoNCBpZiB0cGFzcyBlbHNlIDApICsgMiAqIGFncmVlICsgKDIgaWYgc3ludGF4X29rIGVsc2UgLTEwKQogICAgICAgICAgICAgICAgICsgKDAgaWYgc2VtYW50aWMgZWxzZSAtNikgLSAwLjAxICogKGFkZGVkICsgcmVtb3ZlZCkKICAgICAgICAgICAgICAgICArIChBTkNIT1JfQk9OVVMgaWYgKEFOQ0hPUiBhbmQgbiA9PSAxKSBlbHNlIDApKSAgICMgdGhlIGFuY2hvciBpcyByZXBsYWNlZCBvbmx5IG9uIGV2aWRlbmNlCiAgICAgICAgcm93cy5hcHBlbmQoZGljdChuPW4sIGZpbGVzPWZpbGVzLCBzaXplPWYiK3thZGRlZH0vLXtyZW1vdmVkfSIsIHN5bnRheF9vaz1zeW50YXhfb2ssIGNvZGVfY2hhbmdlPXNlbWFudGljLAogICAgICAgICAgICAgICAgICAgICAgICAgcmVwcm89e2YicnttfSI6IGludCh2KSBmb3IgbSwgdiBpbiByZXByb19wYXNzLml0ZW1zKCl9LCB0ZXN0cz10cGFzcywgYWdyZWU9YWdyZWUsCiAgICAgICAgICAgICAgICAgICAgICAgICBzY29yZT1yb3VuZChzY29yZSwgMiksIHN1bW1hcnk9c3VtbSkpCiAgICByb3dzLnNvcnQoa2V5PWxhbWJkYSByOiAtclsic2NvcmUiXSkKICAgIGNsYWltZWQgPSAiMSIgaWYgQU5DSE9SIGVsc2UgKChQSyAvICJjbGFpbWVkX2J5IikucmVhZF90ZXh0KCkuc3RyaXAoKSBpZiAoUEsgLyAiY2xhaW1lZF9ieSIpLmV4aXN0cygpIGVsc2UgIm5vbmUiKQogICAgcHJpbnQoZiJtYWluIHRyZWUgaG9sZHMgY2FuZGlkYXRlOiB7Y2xhaW1lZH17JyAoYW5jaG9yKScgaWYgQU5DSE9SIGVsc2UgJyd9IHwgdmFsaWQgcmVwcm9zIChmYWlsIG9uIG9yaWdpbmFsIGNvZGUpOiB7c29ydGVkKHJlcHJvcykgb3IgJ25vbmUnfSIKICAgICAgICAgIGYie2YnIHwgaWdub3JlZCByZXByb3MgdGhhdCBhbHJlYWR5IHBhc3Mgb24gb3JpZ2luYWw6IHtpbnZhbGlkfScgaWYgaW52YWxpZCBlbHNlICcnfSB8ICIKICAgICAgICAgIGYicmVncmVzc2lvbiB0ZXN0cyAoZ3JlZW4gb24gb3JpZ2luYWwpOiB7dGVzdF90YXJnZXRzIG9yICdub25lJ317JyAoYXV0bzogJyArICcsICcuam9pbihhdXRvKSArICcpJyBpZiBhdXRvIGVsc2UgJyd9IgogICAgICAgICAgZiJ7ZicgfCBpZ25vcmVkIHRhcmdldHMgYWxyZWFkeSBmYWlsaW5nIG9uIG9yaWdpbmFsOiB7YmFzZV9yZWR9JyBpZiBiYXNlX3JlZCBlbHNlICcnfSIKICAgICAgICAgIGYie2YnIHwgc2tpcHBlZCAodGltZSk6IHtza2lwcGVkfScgaWYgc2tpcHBlZCBlbHNlICcnfSB8IGV2YWwge3RpbWUudGltZSgpIC0gdF9zdGFydDouMGZ9cyIpCiAgICBmb3IgciBpbiByb3dzOgogICAgICAgIHByaW50KGpzb24uZHVtcHMocikpCiAgICBwcmludChmIlJFQ09NTUVOREVEOiBjYW5kaWRhdGUge3Jvd3NbMF1bJ24nXX0gKHJ1bjogcHl0aG9uMyAuZzRhL3BrLnB5IGFwcGx5IHtyb3dzWzBdWyduJ119IgogICAgICAgICAgZiJ7JycgaWYgc3RyKHJvd3NbMF1bJ24nXSkgIT0gY2xhaW1lZCBlbHNlICc7IGFscmVhZHkgaW4gbWFpbiB0cmVlJ30pIikKICAgIChQSyAvICJyZWNvbW1lbmRlZCIpLndyaXRlX3RleHQoc3RyKHJvd3NbMF1bIm4iXSkpCgoKZGVmIG1haW4oKSAtPiBOb25lOgogICAgaWYgbGVuKHN5cy5hcmd2KSA8IDI6CiAgICAgICAgcHJpbnQoX19kb2NfXykKICAgICAgICByZXR1cm4KICAgIGMgPSBzeXMuYXJndlsxXQogICAgaWYgYyBpbiAoImV2YWwiLCAiYXBwbHkiKTogICAjIHRoZSBsZWFkJ3MgcGhhc2U6IHNvbHZlcnMgYXJlIGRvbmUsIG1haW4tdHJlZSBlZGl0cyBhcmUgYWxsb3dlZCBhZ2FpbgogICAgICAgIHRyeToKICAgICAgICAgICAgKFBLIC8gImFjdGl2ZSIpLnVubGluaygpCiAgICAgICAgZXhjZXB0IE9TRXJyb3I6CiAgICAgICAgICAgIHBhc3MKICAgIGlmIGMgPT0gInNldHVwIjoKICAgICAgICBjbWRfc2V0dXAoaW50KHN5cy5hcmd2WzJdKSBpZiBsZW4oc3lzLmFyZ3YpID4gMiBlbHNlIDMpCiAgICBlbGlmIGMgPT0gImNsYWltIjoKICAgICAgICBjbWRfY2xhaW0oaW50KHN5cy5hcmd2WzJdKSkKICAgIGVsaWYgYyA9PSAiZXZhbCI6CiAgICAgICAgY21kX2V2YWwoKQogICAgZWxpZiBjID09ICJhcHBseSI6CiAgICAgICAgbiA9IHN5cy5hcmd2WzJdCiAgICAgICAgaWYgbiA9PSAiYXV0byI6CiAgICAgICAgICAgIG4gPSAoUEsgLyAicmVjb21tZW5kZWQiKS5yZWFkX3RleHQoKS5zdHJpcCgpIGlmIChQSyAvICJyZWNvbW1lbmRlZCIpLmV4aXN0cygpIGVsc2UgIiIKICAgICAgICAgICAgaWYgbm90IG46CiAgICAgICAgICAgICAgICBjbWRfZXZhbCgpCiAgICAgICAgICAgICAgICBuID0gKFBLIC8gInJlY29tbWVuZGVkIikucmVhZF90ZXh0KCkuc3RyaXAoKSBpZiAoUEsgLyAicmVjb21tZW5kZWQiKS5leGlzdHMoKSBlbHNlICIiCiAgICAgICAgcHJpbnQoYXBwbHlfdG9fcm9vdChpbnQobikpIGlmIG4gZWxzZSAibm90aGluZyB0byBhcHBseSAoc2VlIE5PIEZJWCBhYm92ZSkiKQogICAgZWxpZiBjID09ICJzaG93IjoKICAgICAgICBkID0gc291cmNlX29ubHkoY2FuZF9kaWZmKHd0KGludChzeXMuYXJndlsyXSkpKSkKICAgICAgICBsaW5lcyA9IGQuc3BsaXRsaW5lcygpCiAgICAgICAgcHJpbnQoIlxuIi5qb2luKGxpbmVzWzoxNTBdKSArIChmIlxuLi4uIHtsZW4obGluZXMpIC0gMTUwfSBtb3JlIGxpbmVzIiBpZiBsZW4obGluZXMpID4gMTUwIGVsc2UgIiIpKQogICAgZWxzZToKICAgICAgICBwcmludChfX2RvY19fKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBtYWluKCkK", "skills/toolkit/scripts/py.py": "IiIiUnVuIGEgUHl0aG9uIHNjcmlwdCBhZ2FpbnN0IHRoZSByZXBvc2l0b3J5IGNvcHkgeW91IGFyZSBpbiAod29ya3RyZWUtYXdhcmUgaW1wb3J0cykuCgpweXRob24zIC5nNGEvcHkucHkgU0NSSVBUIFtBUkdTIC4uLl0KSW5zaWRlIC93b3Jrc3BhY2UvLndOIHRoaXMgbWFrZXMgYGltcG9ydCBwa2dgIGxvYWQgdGhhdCBjb3B5IChub3QgdGhlIG1haW4gdHJlZSkuIEV4aXQgY29kZSBpcyB0aGUgc2NyaXB0J3MuCiIiIgppbXBvcnQgb3MKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwoKY3dkID0gb3MucGF0aC5yZWFscGF0aChvcy5nZXRjd2QoKSkKcm9vdCA9IGN3ZAp3aGlsZSByb290ICE9ICIvIiBhbmQgbm90IG9zLnBhdGguZXhpc3RzKG9zLnBhdGguam9pbihyb290LCAiLmdpdCIpKToKICAgIHJvb3QgPSBvcy5wYXRoLmRpcm5hbWUocm9vdCkKaWYgcm9vdCA9PSAiLyI6CiAgICByb290ID0gY3dkCnBhdGhzID0gW3AgZm9yIHAgaW4gKG9zLnBhdGguam9pbihyb290LCAic3JjIiksIHJvb3QpIGlmIG9zLnBhdGguaXNkaXIocCldCmVudiA9IGRpY3Qob3MuZW52aXJvbiwgUFlUSE9OUEFUSD1vcy5wYXRoc2VwLmpvaW4ocGF0aHMgKyAoW29zLmVudmlyb25bIlBZVEhPTlBBVEgiXV0gaWYgb3MuZW52aXJvbi5nZXQoIlBZVEhPTlBBVEgiKSBlbHNlIFtdKSksCiAgICAgICAgICAgUFlUSE9ORE9OVFdSSVRFQllURUNPREU9IjEiKQp0cnk6CiAgICByID0gc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCAqc3lzLmFyZ3ZbMTpdXSwgZW52PWVudiwgdGltZW91dD0xMjApCiAgICBjb2RlID0gci5yZXR1cm5jb2RlCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkOgogICAgcHJpbnQoIlRJTUVPVVQgYWZ0ZXIgMTIwcyIpCiAgICBjb2RlID0gMTI0CnByaW50KGYiW2V4aXQgY29kZSB7Y29kZX1dIikKdHJ5OiAgICMgdGltZSBiYW5uZXIgZm9yIFAtSyBzb2x2ZXJzIChuby1vcCBlbHNld2hlcmUpCiAgICBzeXMucGF0aC5pbnNlcnQoMCwgb3MucGF0aC5kaXJuYW1lKG9zLnBhdGguYWJzcGF0aChfX2ZpbGVfXykpKQogICAgZnJvbSBfY29tbW9uIGltcG9ydCBjbGFpbV9iYW5uZXIKICAgIGNsYWltX2Jhbm5lcigpCmV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgcGFzcwpzeXMuZXhpdChjb2RlKQo=", "skills/toolkit/scripts/rt.py": "IiIiRmluZCB0ZXN0IGZpbGVzIG1vc3QgbGlrZWx5IHRvIGV4ZXJjaXNlIGEgc291cmNlIGZpbGUgb3IgbW9kdWxlLgoKcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFX09SX0RPVFRFRF9NT0RVTEUgWy4uLl0KIiIiCmltcG9ydCBwYXRobGliCmltcG9ydCByZQppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyLCBpc190ZXN0X3BhdGgsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCnJvb3QgPSByZXBvX3Jvb3QoKQp0ZXN0cyA9IFtmcCBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPVRydWUsIGluY2x1ZGVfZG9jcz1GYWxzZSkKICAgICAgICAgaWYgaXNfdGVzdF9wYXRoKHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKSkgYW5kIGZwLm5hbWUgIT0gImNvbmZ0ZXN0LnB5Il0KZm9yIHRhcmdldCBpbiBzeXMuYXJndlsxOl06CiAgICBwID0gcGF0aGxpYi5QYXRoKHRhcmdldCkKICAgIGlmIHAuc3VmZml4ID09ICIucHkiOgogICAgICAgIHBhcnRzID0gbGlzdChwLndpdGhfc3VmZml4KCIiKS5wYXJ0cykKICAgICAgICBpZiBwYXJ0cyBhbmQgcGFydHNbMF0gPT0gInNyYyI6CiAgICAgICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICAgICAgaWYgcGFydHMgYW5kIHBhcnRzWy0xXSA9PSAiX19pbml0X18iOgogICAgICAgICAgICBwYXJ0cyA9IHBhcnRzWzotMV0KICAgICAgICBtb2QgPSAiLiIuam9pbihwYXJ0cykKICAgIGVsc2U6CiAgICAgICAgbW9kID0gdGFyZ2V0CiAgICBzdGVtID0gbW9kLnNwbGl0KCIuIilbLTFdIGlmIG1vZCBlbHNlIHAuc3RlbQogICAgcGtnID0gbW9kLnJzcGxpdCgiLiIsIDEpWzBdIGlmICIuIiBpbiBtb2QgZWxzZSAiIgogICAgcGF0cyA9IFtyZS5jb21waWxlKHJmIl5ccyooZnJvbVxzK3tyZS5lc2NhcGUobW9kKX1ccytpbXBvcnR8aW1wb3J0XHMre3JlLmVzY2FwZShtb2QpfVxiKSIsIHJlLk0pXQogICAgaWYgcGtnOgogICAgICAgIHBhdHMuYXBwZW5kKHJlLmNvbXBpbGUocmYiXlxzKmZyb21ccyt7cmUuZXNjYXBlKHBrZyl9XHMraW1wb3J0XHMrW15cbl0qXGJ7cmUuZXNjYXBlKHN0ZW0pfVxiIiwgcmUuTSkpCiAgICBzY29yZWQgPSBbXQogICAgZm9yIGZwIGluIHRlc3RzOgogICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgcywgd2h5ID0gMCwgW10KICAgICAgICBuYW1lID0gZnAuc3RlbS5sb3dlcigpCiAgICAgICAgaWYgc3RlbSBhbmQgc3RlbS5sb3dlcigpIGluIG5hbWU6CiAgICAgICAgICAgIHMgKz0gMwogICAgICAgICAgICB3aHkuYXBwZW5kKCJuYW1lIikKICAgICAgICBzcmMgPSByZWFkKGZwKQogICAgICAgIGlmIGFueShweC5zZWFyY2goc3JjKSBmb3IgcHggaW4gcGF0cyk6CiAgICAgICAgICAgIHMgKz0gNAogICAgICAgICAgICB3aHkuYXBwZW5kKCJpbXBvcnRzIikKICAgICAgICBlbGlmIHN0ZW0gYW5kIGxlbihzdGVtKSA+IDMgYW5kIHJlLnNlYXJjaChyZiJcYntyZS5lc2NhcGUoc3RlbSl9XGIiLCBzcmMpOgogICAgICAgICAgICBzICs9IDEKICAgICAgICAgICAgd2h5LmFwcGVuZCgibWVudGlvbnMiKQogICAgICAgIGlmIHM6CiAgICAgICAgICAgIHNjb3JlZC5hcHBlbmQoKHMsIHIsICIsIi5qb2luKHdoeSkpKQogICAgc2NvcmVkLnNvcnQoa2V5PWxhbWJkYSB4OiAoLXhbMF0sIHhbMV0pKQogICAgcHJpbnQoZiI9PSB0ZXN0cyBmb3Ige3RhcmdldH0gKG1vZHVsZSB7bW9kIG9yICc/J30pOiIpCiAgICBmb3Igcywgciwgd2h5IGluIHNjb3JlZFs6OF06CiAgICAgICAgcHJpbnQoZiIgIHtyfSAgW3t3aHl9XSIpCiAgICBpZiBub3Qgc2NvcmVkOgogICAgICAgIHByaW50KCIgIG5vbmUgZm91bmQ7IHRyeTogcHl0aG9uMyAuZzRhL3MucHkgU1RFTSAtLXRlc3RzIikKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/s.py": "IiIiU2VhcmNoIGNvZGUgd2l0aCBhIFB5dGhvbiByZWdleC4gRGVmYXVsdDogc291cmNlIC5weSBmaWxlcywgc2tpcHBpbmcgdGVzdHMvZG9jcy4KCnB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF0gWy1pXSBbLW4gTUFYXSBbLUMgQ09OVEVYVF0KIiIiCmltcG9ydCBhcmdwYXJzZQppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciwgVEVYVF9FWFQsIENPREVfRVhULCBjbGlwLCBpdGVyX2ZpbGVzLCByZWFkLCByZWwsIHJlcG9fcm9vdCAgIyBub3FhOiBFNDAyCgphcCA9IGFyZ3BhcnNlLkFyZ3VtZW50UGFyc2VyKCkKYXAuYWRkX2FyZ3VtZW50KCJwYXR0ZXJuIikKYXAuYWRkX2FyZ3VtZW50KCJwYXRocyIsIG5hcmdzPSIqIikKYXAuYWRkX2FyZ3VtZW50KCItLXRlc3RzIiwgYWN0aW9uPSJzdG9yZV90cnVlIiwgaGVscD0iaW5jbHVkZSB0ZXN0IGZpbGVzIikKYXAuYWRkX2FyZ3VtZW50KCItLWFsbCIsIGFjdGlvbj0ic3RvcmVfdHJ1ZSIsIGhlbHA9ImluY2x1ZGUgdGVzdHMsIGRvY3MgYW5kIG5vbi1QeXRob24gdGV4dCBmaWxlcyIpCmFwLmFkZF9hcmd1bWVudCgiLWkiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi1uIiwgdHlwZT1pbnQsIGRlZmF1bHQ9NDApCmFwLmFkZF9hcmd1bWVudCgiLUMiLCB0eXBlPWludCwgZGVmYXVsdD0wKQphID0gYXAucGFyc2VfYXJncygpCnRyeToKICAgIHJ4ID0gcmUuY29tcGlsZShhLnBhdHRlcm4sIHJlLkkgaWYgYS5pIGVsc2UgMCkKZXhjZXB0IHJlLmVycm9yOgogICAgcnggPSByZS5jb21waWxlKHJlLmVzY2FwZShhLnBhdHRlcm4pLCByZS5JIGlmIGEuaSBlbHNlIDApCnJvb3QgPSByZXBvX3Jvb3QoKQpoaXRzLCBmaWxlc19oaXQsIHNob3duID0gMCwge30sIDAKb3V0ID0gW10KZm9yIGZwIGluIGl0ZXJfZmlsZXMocm9vdCwgYS5wYXRocyBvciBOb25lLCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMgb3IgYS5hbGwsIGluY2x1ZGVfZG9jcz1hLmFsbCwKICAgICAgICAgICAgICAgICAgICAgZXh0cz1URVhUX0VYVCBpZiBhLmFsbCBlbHNlIENPREVfRVhUKToKICAgIGxpbmVzID0gcmVhZChmcCkuc3BsaXRsaW5lcygpCiAgICBmb3IgaSwgbGluZSBpbiBlbnVtZXJhdGUobGluZXMpOgogICAgICAgIGlmIHJ4LnNlYXJjaChsaW5lKToKICAgICAgICAgICAgaGl0cyArPSAxCiAgICAgICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgICAgIGZpbGVzX2hpdFtyXSA9IGZpbGVzX2hpdC5nZXQociwgMCkgKyAxCiAgICAgICAgICAgIGlmIHNob3duIDwgYS5uOgogICAgICAgICAgICAgICAgc2hvd24gKz0gMQogICAgICAgICAgICAgICAgaWYgYS5DOgogICAgICAgICAgICAgICAgICAgIGxvLCBoaSA9IG1heCgwLCBpIC0gYS5DKSwgbWluKGxlbihsaW5lcyksIGkgKyBhLkMgKyAxKQogICAgICAgICAgICAgICAgICAgIG91dC5hcHBlbmQoZiJ7cn06e2kgKyAxfToiKQogICAgICAgICAgICAgICAgICAgIG91dCArPSBbZiIgIHtqICsgMTo+NX17Jz4nIGlmIGogPT0gaSBlbHNlICcgJ30ge2NsaXAobGluZXNbal0sIDE2MCl9IiBmb3IgaiBpbiByYW5nZShsbywgaGkpXQogICAgICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYie3J9OntpICsgMX06IHtjbGlwKGxpbmUuc3RyaXAoKSwgMTgwKX0iKQpwcmludCgiXG4iLmpvaW4ob3V0KSBpZiBvdXQgZWxzZSBmIm5vIG1hdGNoZXMgZm9yIHthLnBhdHRlcm4hcn0iICsgKCIiIGlmIChhLnRlc3RzIG9yIGEuYWxsKSBlbHNlICIgKHRlc3RzL2RvY3Mgc2tpcHBlZDsgdHJ5IC0tYWxsKSIpKQppZiBoaXRzID4gc2hvd246CiAgICB0b3AgPSBzb3J0ZWQoZmlsZXNfaGl0Lml0ZW1zKCksIGtleT1sYW1iZGEga3Y6IC1rdlsxXSlbOjEwXQogICAgcHJpbnQoZiIuLi4ge2hpdHMgLSBzaG93bn0gbW9yZSBoaXRzICh7aGl0c30gdG90YWwgaW4ge2xlbihmaWxlc19oaXQpfSBmaWxlcykuIFRvcCBmaWxlczogIiArCiAgICAgICAgICAiLCAiLmpvaW4oZiJ7Zn0oe2N9KSIgZm9yIGYsIGMgaW4gdG9wKSkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/t.py": "IiIiUnVuIHB5dGVzdCBvbiBhIHRhcmdldCBhbmQgcHJpbnQgYSBjb21wYWN0IHN1bW1hcnkgKGZhaWx1cmVzIHdpdGggc2hvcnQgdHJhY2ViYWNrcykuCgpweXRob24zIC5nNGEvdC5weSBUQVJHRVQgW1RBUkdFVCAuLi5dIFstayBFWFBSXSBbLS10aW1lb3V0IFNFQ10gWy0tYWxsLWZhaWx1cmVzXQpOZXZlciBydW4gdGhlIHdob2xlIHN1aXRlOiBhbHdheXMgcGFzcyBhIHRlc3QgZmlsZSwgZGlyZWN0b3J5LCBvciBub2RlIGlkLgoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhdGV4aXQKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IG9zCmltcG9ydCByZQppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyICAjIG5vcWE6IEU0MDIKYXRleGl0LnJlZ2lzdGVyKGNsYWltX2Jhbm5lcikKYXAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcigpCmFwLmFkZF9hcmd1bWVudCgidGFyZ2V0cyIsIG5hcmdzPSIrIikKYXAuYWRkX2FyZ3VtZW50KCItayIsIGRlZmF1bHQ9Tm9uZSkKYXAuYWRkX2FyZ3VtZW50KCItLXRpbWVvdXQiLCB0eXBlPWludCwgZGVmYXVsdD0xNTApCmFwLmFkZF9hcmd1bWVudCgiLS1hbGwtZmFpbHVyZXMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphID0gYXAucGFyc2VfYXJncygpCmNtZCA9IFtzeXMuZXhlY3V0YWJsZSwgIi1tIiwgInB5dGVzdCIsICphLnRhcmdldHMsICItcSIsICItLXRiPXNob3J0IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiLCAiLS1tYXhmYWlsPTEwIiwKICAgICAgICItcmZFIiwgIi0tY29sb3I9bm8iXQppZiBhLms6CiAgICBjbWQgKz0gWyItayIsIGEua10KZW52ID0gZGljdChvcy5lbnZpcm9uLCBQWVRIT05ET05UV1JJVEVCWVRFQ09ERT0iMSIpCiMgSW5zaWRlIGEgc29sdmVyIHdvcmt0cmVlICgvd29ya3NwYWNlLy53TikgbWFrZSB0aGF0IGNvcHkgb2YgdGhlIHBhY2thZ2Ugd2luIG92ZXIgdGhlIGVkaXRhYmxlIGluc3RhbGwgb2YgdGhlIHJvb3QuCmN3ZCA9IG9zLnBhdGgucmVhbHBhdGgob3MuZ2V0Y3dkKCkpCnJvb3QgPSBjd2QKd2hpbGUgcm9vdCAhPSAiLyIgYW5kIG5vdCBvcy5wYXRoLmV4aXN0cyhvcy5wYXRoLmpvaW4ocm9vdCwgIi5naXQiKSk6CiAgICByb290ID0gb3MucGF0aC5kaXJuYW1lKHJvb3QpCmlmIG9zLnBhdGguaXNmaWxlKG9zLnBhdGguam9pbihyb290LCAiLmdpdCIpKTogICAjIGEgZ2l0IHdvcmt0cmVlIGhhcyBhIC5naXQgKmZpbGUqCiAgICBleHRyYSA9IFtwIGZvciBwIGluIChvcy5wYXRoLmpvaW4ocm9vdCwgInNyYyIpLCByb290KSBpZiBvcy5wYXRoLmlzZGlyKHApXQogICAgZW52WyJQWVRIT05QQVRIIl0gPSBvcy5wYXRoc2VwLmpvaW4oZXh0cmEgKyAoW2VudlsiUFlUSE9OUEFUSCJdXSBpZiBlbnYuZ2V0KCJQWVRIT05QQVRIIikgZWxzZSBbXSkpCnRyeToKICAgIHAgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD1hLnRpbWVvdXQsIGVudj1lbnYpCiAgICBvdXQsIGNvZGUgPSBwLnN0ZG91dCArICgiXG4iICsgcC5zdGRlcnIgaWYgcC5zdGRlcnIuc3RyaXAoKSBlbHNlICIiKSwgcC5yZXR1cm5jb2RlCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkIGFzIGU6CiAgICBvdXQgPSAoZS5zdGRvdXQgb3IgYiIiKS5kZWNvZGUoZXJyb3JzPSJyZXBsYWNlIikgaWYgaXNpbnN0YW5jZShlLnN0ZG91dCwgYnl0ZXMpIGVsc2UgKGUuc3Rkb3V0IG9yICIiKQogICAgcHJpbnQoZiJUSU1FT1VUIGFmdGVyIHthLnRpbWVvdXR9cyAobmFycm93IHRoZSB0YXJnZXQgd2l0aCAtayBvciBhIG5vZGUgaWQpLiBQYXJ0aWFsIG91dHB1dCB0YWlsOiIpCiAgICBwcmludCgiXG4iLmpvaW4ob3V0LnNwbGl0bGluZXMoKVstMjU6XSkpCiAgICBzeXMuZXhpdCgxMjQpCmxpbmVzID0gb3V0LnNwbGl0bGluZXMoKQpzdW1tYXJ5ID0gW2xuIGZvciBsbiBpbiBsaW5lcyBpZiByZS5zZWFyY2gociJcYihwYXNzZWR8ZmFpbGVkfGVycm9yfGVycm9yc3xubyB0ZXN0cyByYW58c2tpcHBlZClcYiIsIGxuKQogICAgICAgICAgIGFuZCBsbi5zdHJpcCgpLnN0YXJ0c3dpdGgoKCI9IiwgIkZBSUxFRCIsICJFUlJPUiIpKSBpcyBGYWxzZV0KdGFpbCA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgcmUubWF0Y2gociJePSsgLioocGFzc2VkfGZhaWxlZHxlcnJvcnxubyB0ZXN0cyByYW4pLiogPSskIiwgbG4pXQpmYWlscyA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgbG4uc3RhcnRzd2l0aCgoIkZBSUxFRCAiLCAiRVJST1IgIikpXQpwcmludChmImV4aXQ9e2NvZGV9IHwgIiArICh0YWlsWy0xXS5zdHJpcCgiPSAiKSBpZiB0YWlsIGVsc2UgKHN1bW1hcnlbLTFdIGlmIHN1bW1hcnkgZWxzZSAibm8gc3VtbWFyeSBsaW5lIikpKQppZiBjb2RlIGluICgwLCA1KToKICAgIGlmIGNvZGUgPT0gNToKICAgICAgICBwcmludCgibm8gdGVzdHMgY29sbGVjdGVkOiBjaGVjayB0aGUgdGFyZ2V0IHBhdGggLyAtayBleHByZXNzaW9uIikKICAgIHN5cy5leGl0KGNvZGUpCmZvciBmIGluIGZhaWxzWzoxNV06CiAgICBwcmludChmWzoyMjBdKQojIHNob3J0IHRyYWNlYmFja3M6IHRoZSAnX19fIHRlc3RfbmFtZSBfX18nIHNlY3Rpb25zLCBjYXBwZWQKYmxvY2tzLCBjdXIgPSBbXSwgW10KZm9yIGxuIGluIGxpbmVzOgogICAgaWYgcmUubWF0Y2gociJeX3szLH0gLisgX3szLH0kIiwgbG4pOgogICAgICAgIGlmIGN1cjoKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgY3VyID0gW2xuXQogICAgZWxpZiBjdXI6CiAgICAgICAgaWYgcmUubWF0Y2gociJeKD0rIHNob3J0IHRlc3Qgc3VtbWFyeXw9KyB3YXJuaW5ncyBzdW1tYXJ5KSIsIGxuKToKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgICAgIGN1ciA9IFtdCiAgICAgICAgZWxzZToKICAgICAgICAgICAgY3VyLmFwcGVuZChsbikKaWYgY3VyOgogICAgYmxvY2tzLmFwcGVuZChjdXIpCmxpbWl0ID0gNiBpZiBhLmFsbF9mYWlsdXJlcyBlbHNlIDIKZm9yIGIgaW4gYmxvY2tzWzpsaW1pdF06CiAgICBib2R5ID0gW3ggZm9yIHggaW4gYiBpZiB4LnN0cmlwKCldCiAgICBpZiBsZW4oYm9keSkgPiAyODoKICAgICAgICBib2R5ID0gYm9keVs6Nl0gKyBbIiAgICAuLi4iXSArIGJvZHlbLTIxOl0KICAgIHByaW50KCJcbiIuam9pbih4WzoyMDBdIGZvciB4IGluIGJvZHkpKQppZiBsZW4oYmxvY2tzKSA+IGxpbWl0OgogICAgcHJpbnQoZiIuLi4ge2xlbihibG9ja3MpIC0gbGltaXR9IG1vcmUgZmFpbHVyZSBibG9ja3MgKHVzZSAtLWFsbC1mYWlsdXJlcyBvciAtaykiKQppZiBub3QgYmxvY2tzIGFuZCBjb2RlIG5vdCBpbiAoMCwgNSk6CiAgICBwcmludCgiXG4iLmpvaW4obGluZXNbLTMwOl0pKQpzeXMuZXhpdChjb2RlKQo=", "sub_agents/main.yaml": "bmFtZTogbGVhZAptb2RlbDogZ2VtbWEtNC1lNGItaXQtcWF0LXc0YTE2LWN0Cmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL2xlYWQubWQKZGlzYWxsb3dfdHJhbnNmZXJfdG9fcGFyZW50OiB0cnVlCmRpc2FsbG93X3RyYW5zZmVyX3RvX3BlZXJzOiB0cnVlCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSB3cml0ZV9maWxlCiAgLSBnZXRfc3RhdHVzCiAgLSBzdWJtaXRfcGF0Y2gKICAtIGFnZW50X3Rvb2w6CiAgICAgIGNvbmZpZ19wYXRoOiBzb2x2ZXJzLnlhbWwKICAgICAgc2tpcF9zdW1tYXJpemF0aW9uOiBmYWxzZQpnZW5lcmF0ZV9jb250ZW50X2NvbmZpZzogIWluY2x1ZGUgLi4vY29uZmlncy9sZWFkX3NhbXBsaW5nLnlhbWwK", "sub_agents/setup.yaml": "bmFtZTogc2V0dXAKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdAppbnN0cnVjdGlvbjogIWluY2x1ZGUgLi4vcHJvbXB0cy9zZXR1cC5tZApkaXNhbGxvd190cmFuc2Zlcl90b19wYXJlbnQ6IHRydWUKZGlzYWxsb3dfdHJhbnNmZXJfdG9fcGVlcnM6IHRydWUKc2tpbGxzOgogIC0gc2tpbGxzL3Rvb2xraXQKZ2VuZXJhdGVfY29udGVudF9jb25maWc6ICFpbmNsdWRlIC4uL2NvbmZpZ3Mvc2V0dXBfc2FtcGxpbmcueWFtbAo=", "sub_agents/solver_1.yaml": "bmFtZTogc29sdmVyXzEKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdApkZXNjcmlwdGlvbjogSW5kZXBlbmRlbnQgc29sdmVyIGF0dGVtcHQgMSBpbiB0aGUgbWFpbiB0cmVlIC93b3Jrc3BhY2UuCmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL3NvbHZlcl8xLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSBnZXRfc3RhdHVzCmdlbmVyYXRlX2NvbnRlbnRfY29uZmlnOiAhaW5jbHVkZSAuLi9jb25maWdzL3NvbHZlcl8xX3NhbXBsaW5nLnlhbWwK", "sub_agents/solver_2.yaml": "bmFtZTogc29sdmVyXzIKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdApkZXNjcmlwdGlvbjogSW5kZXBlbmRlbnQgc29sdmVyIGF0dGVtcHQgMiBpbiB3b3JrdHJlZSAudzIuCmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL3NvbHZlcl8yLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZ2V0X3N0YXR1cwpnZW5lcmF0ZV9jb250ZW50X2NvbmZpZzogIWluY2x1ZGUgLi4vY29uZmlncy9zb2x2ZXJfMl9zYW1wbGluZy55YW1sCg==", "sub_agents/solver_3.yaml": "bmFtZTogc29sdmVyXzMKbW9kZWw6IGdlbW1hLTQtZTRiLWl0LXFhdC13NGExNi1jdApkZXNjcmlwdGlvbjogSW5kZXBlbmRlbnQgc29sdmVyIGF0dGVtcHQgMyBpbiB3b3JrdHJlZSAudzMuCmluc3RydWN0aW9uOiAhaW5jbHVkZSAuLi9wcm9tcHRzL3NvbHZlcl8zLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZ2V0X3N0YXR1cwpnZW5lcmF0ZV9jb250ZW50X2NvbmZpZzogIWluY2x1ZGUgLi4vY29uZmlncy9zb2x2ZXJfM19zYW1wbGluZy55YW1sCg==", "sub_agents/solvers.yaml": "YWdlbnRfY2xhc3M6IFBhcmFsbGVsQWdlbnQKbmFtZTogc29sdmVycwpkZXNjcmlwdGlvbjogIlJ1bnMgMyBpbmRlcGVuZGVudCBhdHRlbXB0cyBpbiBwYXJhbGxlbDogZW5naW5lZXIgMSBpbiB0aGUgbWFpbiB0cmVlLCBlbmdpbmVlcnMgMiBhbmQgMyBpbiB0aGVpciBvd24gY29waWVzIG9mIHRoZSByZXBvc2l0b3J5LiBDYWxsIGl0IG9uY2Ugd2l0aCByZXF1ZXN0PSdTb2x2ZSB0aGUgaXNzdWUuJzsgaXQgcmV0dXJucyB3aGVuIGFsbCBzb2x2ZXJzIGZpbmlzaC4iCnN1Yl9hZ2VudHM6CiAgLSBjb25maWdfcGF0aDogc29sdmVyXzEueWFtbAogIC0gY29uZmlnX3BhdGg6IHNvbHZlcl8yLnlhbWwKICAtIGNvbmZpZ19wYXRoOiBzb2x2ZXJfMy55YW1sCg=="}}')
MOCK_SOURCE = '#!/usr/bin/env python3\n"""OpenAI-compatible mock model server for CPU tests of agent mechanics (no GPU).\n\nPolicies (choose with --policy):\n  gold     : find the task from the prompt, apply its gold patch via run_command, then submit_patch, then stop.\n  script   : replay a JSON list of steps from --script (each step: {"tool": name, "args": {...}} or {"text": "..."}),\n             one step per model call per conversation (keyed by the first user message).\nUsage: python3 tools/mock_llm.py --port 8011 --policy gold --tasks /kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl\n"""\n\nfrom __future__ import annotations\n\nimport argparse\nimport hashlib\nimport itertools\nimport json\nimport os\nimport re\nimport threading\nimport time\nfrom http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\nLOCK = threading.Lock()\nCOUNTER = itertools.count(1)\nSTATE: dict = {}\nLOG: list = []\n\n\ndef first_user_text(messages: list) -> str:\n    for m in messages:\n        if m.get("role") == "user":\n            c = m.get("content")\n            if isinstance(c, list):\n                return " ".join(p.get("text", "") for p in c if isinstance(p, dict))\n            return c or ""\n    return ""\n\n\ndef n_assistant_turns(messages: list) -> int:\n    return sum(1 for m in messages if m.get("role") == "assistant")\n\n\ndef tool_call(name: str, args: dict) -> dict:\n    return {"id": f"call_{next(COUNTER)}", "type": "function",\n            "function": {"name": name, "arguments": json.dumps(args)}}\n\n\ndef all_text(messages: list) -> str:\n    out = []\n    for m in messages:\n        c = m.get("content")\n        if isinstance(c, list):\n            out += [p.get("text", "") for p in c if isinstance(p, dict)]\n        elif isinstance(c, str):\n            out.append(c)\n    return "\\n".join(out)\n\n\ndef role_of(messages: list) -> tuple[str, str]:\n    sys_txt = " ".join(m.get("content") or "" for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str))\n    m = re.search(r"You are (?:solver|engineer) (\\d+)", sys_txt)\n    if m:\n        return "solver", m.group(1)\n    if "Two other engineers attempt the same issue" in sys_txt:   # P-K anchor (works in the main tree)\n        return "solver", "1"\n    if "You are the lead engineer" in sys_txt:\n        return "lead", ""\n    if "You prepare the workspace" in sys_txt:\n        return "setup", ""\n    if "You are the planner" in sys_txt:\n        return "planner", ""\n    if "You are the reviewer" in sys_txt:\n        return "reviewer", ""\n    return "single", ""\n\n\ndef subst(obj, k: str):\n    if isinstance(obj, str):\n        return obj.replace("{K}", k)\n    if isinstance(obj, list):\n        return [subst(x, k) for x in obj]\n    if isinstance(obj, dict):\n        return {a: subst(b, k) for a, b in obj.items()}\n    return obj\n\n\nclass Policy:\n    def __init__(self, args):\n        self.args = args\n        self.tasks = []\n        if args.tasks:\n            self.tasks = [json.loads(x) for x in open(args.tasks)]\n        self.script = json.load(open(args.script)) if args.script else []\n\n    def gold(self, messages: list) -> dict:\n        prompt = first_user_text(messages)\n        task = next((t for t in self.tasks if t["problem_statement"].strip()[:200] in prompt), None)\n        k = n_assistant_turns(messages)\n        if task is None:\n            return {"content": "I could not identify the task."}\n        if k == 0:\n            cmd = ("cd /workspace && git apply --whitespace=nowarn <<\'G4A_EOF\'\\n" + task["patch"] +\n                   ("" if task["patch"].endswith("\\n") else "\\n") + "G4A_EOF\\ngit status --short | head -20")\n            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}\n        if k == 1:\n            return {"tool_calls": [tool_call("submit_patch", {})]}\n        return {"content": "Patch submitted."}\n\n    def scripted(self, messages: list) -> dict:\n        k = n_assistant_turns(messages)\n        if k < len(self.script):\n            step = self.script[k]\n            if "tool" in step:\n                return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}\n            if "tools" in step:\n                return {"tool_calls": [tool_call(t["tool"], t.get("args", {})) for t in step["tools"]]}\n            return {"content": step.get("text", "")}\n        return {"content": "Done."}\n\n    def scriptgold(self, messages: list) -> dict:\n        k = n_assistant_turns(messages)\n        if k < len(self.script):\n            return self.scripted(messages)\n        shifted = [m for m in messages if m.get("role") != "assistant"] + [{"role": "assistant"}] * (k - len(self.script))\n        return self.gold(shifted)\n\n    def find_task(self, messages: list):\n        txt = all_text(messages)\n        return next((t for t in self.tasks if t["problem_statement"].strip()[:200] in txt), None)\n\n    def roles(self, messages: list) -> dict:\n        role, k = role_of(messages)\n        steps = (self.script.get(role + k) or self.script.get(role, [])) if isinstance(self.script, dict) else []\n        i = n_assistant_turns(messages)\n        if i >= len(steps):\n            return {"content": "Done."}\n        step = subst(steps[i], k)\n        if "gold_in" in step:\n            task = self.find_task(messages)\n            if task is None:\n                return {"content": "no task"}\n            d = step["gold_in"]\n            cmd = (f"cd /workspace/{d} && git apply --whitespace=nowarn <<\'G4A_EOF\'\\n" + task["patch"] +\n                   ("" if task["patch"].endswith("\\n") else "\\n") + "G4A_EOF\\ngit status --short | head -5")\n            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}\n        if "tool" in step:\n            return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}\n        return {"content": step.get("text", "")}\n\n    def respond(self, body: dict) -> dict:\n        messages = body.get("messages", [])\n        pol = self.args.policy\n        if pol == "roles":\n            time.sleep(float(getattr(self.args, "delay", 0) or 0))\n            role, k = role_of(messages)\n            if os.environ.get("G4A_MOCK_DUMP") and n_assistant_turns(messages) == 0 and role in ("single", "lead"):\n                with open(os.environ["G4A_MOCK_DUMP"], "a") as f:\n                    f.write(json.dumps({"role": role, "messages": messages, "tools": [t.get("function", {}).get("name") for t in body.get("tools", [])]}) + "\\n")\n            t0 = time.time()\n            out = self.roles(messages)\n            msg = {"role": "assistant", "content": out.get("content")}\n            if out.get("tool_calls"):\n                msg["tool_calls"] = out["tool_calls"]\n            with LOCK:\n                LOG.append({"t": round(time.time(), 2), "role": role + k, "turn": n_assistant_turns(messages),\n                            "reply": (out.get("tool_calls") or [{}])[0].get("function", {}).get("name") or out.get("content")})\n            return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": "mock",\n                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if out.get("tool_calls") else "stop"}],\n                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}\n        out = self.gold(messages) if pol == "gold" else (self.scriptgold(messages) if pol == "scriptgold" else self.scripted(messages))\n        msg = {"role": "assistant", "content": out.get("content")}\n        finish = "stop"\n        if out.get("tool_calls"):\n            msg["tool_calls"] = out["tool_calls"]\n            finish = "tool_calls"\n        with LOCK:\n            LOG.append({"n_messages": len(messages), "reply": msg,\n                        "conv": hashlib.sha1(first_user_text(messages).encode()).hexdigest()[:8]})\n        return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": body.get("model", "mock"),\n                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],\n                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}\n\n\ndef make_handler(policy: Policy):\n    class H(BaseHTTPRequestHandler):\n        def log_message(self, *a):  # quiet\n            pass\n\n        def _send(self, code: int, obj: dict) -> None:\n            data = json.dumps(obj).encode()\n            self.send_response(code)\n            self.send_header("Content-Type", "application/json")\n            self.send_header("Content-Length", str(len(data)))\n            self.end_headers()\n            self.wfile.write(data)\n\n        def do_GET(self):\n            if self.path.rstrip("/").endswith("/models"):\n                self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})\n            elif self.path.rstrip("/").endswith("/log"):\n                self._send(200, {"log": LOG})\n            else:\n                self._send(404, {"error": "not found"})\n\n        def do_POST(self):\n            n = int(self.headers.get("Content-Length", 0))\n            body = json.loads(self.rfile.read(n) or b"{}")\n            if self.path.rstrip("/").endswith("/chat/completions"):\n                self._send(200, policy.respond(body))\n            else:\n                self._send(404, {"error": "not found"})\n\n    return H\n\n\ndef serve(port: int, policy: str = "gold", tasks: str | None = None, script: str | None = None,\n          delay: float = 0.0) -> ThreadingHTTPServer:\n    args = argparse.Namespace(policy=policy, tasks=tasks, script=script, delay=delay)\n    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Policy(args)))\n    threading.Thread(target=srv.serve_forever, daemon=True).start()\n    return srv\n\n\nif __name__ == "__main__":\n    ap = argparse.ArgumentParser()\n    ap.add_argument("--port", type=int, default=8011)\n    ap.add_argument("--policy", default="gold", choices=["gold", "script", "scriptgold", "roles"])\n    ap.add_argument("--tasks", default=None)\n    ap.add_argument("--script", default=None)\n    a = ap.parse_args()\n    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(Policy(a))).serve_forever()\n'

if __name__ == '__main__':
    main(RUN_CONFIG, BUNDLES)
