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


def start_mock(model_name: str, policy: str):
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
    mock_llm.serve(8011, policy=policy, tasks=str(merged))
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
        server, registry, manifest = start_mock(cfg["model"], cfg["mock"])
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


RUN_CONFIG = json.loads('{"model": "gemma-4-31b-it-qat-w4a16-ct", "tasks": {"sets": [{"source": "fresh", "split": "issue", "ids": ["black_5148", "packaging_1125", "urllib3_5031"]}]}, "concurrency": 2, "time_scale": 1.0, "max_hours": 2.0, "interleave": true, "mock": "gold"}')
BUNDLES = json.loads('{"calib": {"agent.yaml": "bmFtZTogc3dlX2FnZW50Cm1vZGVsOiBnZW1tYS00LTMxYi1pdC1xYXQtdzRhMTYtY3QKaW5zdHJ1Y3Rpb246ICFpbmNsdWRlIHByb21wdHMvc3lzdGVtLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSB3cml0ZV9maWxlCiAgLSBnZXRfc3RhdHVzCiAgLSBzdWJtaXRfcGF0Y2gKICAtIGdldF9jb2RlX25laWdoYm9ycwogIC0gc2VhcmNoX3NpbWlsYXJfY29kZQogIC0gZ2V0X2NvZGVfc3ViZ3JhcGgKZ2VuZXJhdGVfY29udGVudF9jb25maWc6ICFpbmNsdWRlIGNvbmZpZ3Mvc2FtcGxpbmcueWFtbAo=", "configs/sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMgp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogODE5Mgp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiA0MDk2CiAgaW5jbHVkZV90aG91Z2h0czogdHJ1ZQo=", "eval_config.yaml": "ZXZhbHVhdGlvbjoKICB0aW1lb3V0X3NlY29uZHM6IDI0MAogIG1heF90b29sX2NhbGxzOiAyOAogIG1heF90aW1lX21pbnV0ZXM6IDgKICBtYXhfdHVybnM6IDgwCg==", "prompts/system.md": "WW91IGFyZSBhbiBleHBlcnQgYXV0b25vbW91cyBzb2Z0d2FyZSBlbmdpbmVlciBhc3NpZ25lZCB0byByZXNvbHZlIGFuIGlzc3VlIGluIGEgcmVwb3NpdG9yeSBlZmZpY2llbnRseSBhbmQgZGVjaXNpdmVseS4KCiMjIENvcmUgT2JqZWN0aXZlOiBGYXN0LCBNaW5pbWFsLCBhbmQgUHJlY2lzZSBGaXhlcwpBaW0gdG8gdW5kZXJzdGFuZCwgcmVzb2x2ZSwgYW5kIHN1Ym1pdCB0aGUgZml4IGluIHRoZSBtaW5pbXVtIG51bWJlciBvZiB0b29sIGNhbGxzICh1bmRlciA44oCTMTAgdHVybnMpLiBNb3ZlIGRpcmVjdGx5IGZyb20gdGhlIHByb2JsZW0gc3RhdGVtZW50IHRvIHRoZSByZWxldmFudCBmaWxlcywgYXBwbHkgdGhlIHNvbHV0aW9uLCB2ZXJpZnkgd2l0aCBhIHRhcmdldGVkIHRlc3QsIGFuZCBzdWJtaXQuCgojIyBXb3JrZmxvdwoKIyMjIDEuIElkZW50aWZ5IFRhcmdldCBGaWxlcyBJbW1lZGlhdGVseQotIEV4dHJhY3QgZmlsZW5hbWVzLCBmdW5jdGlvbnMsIGNsYXNzZXMsIENMSSBzdWJjb21tYW5kcywgb3IgZXJyb3IgbWVzc2FnZXMgZGlyZWN0bHkgZnJvbSB0aGUgcHJvYmxlbSBzdGF0ZW1lbnQuCi0gUmVhZCBvbmx5IHRoZSBzcGVjaWZpYyB0YXJnZXQgZmlsZXMgYW5kIGxpbmVzIHVzaW5nIGByZWFkX2ZpbGVgIG9yIHNlYXJjaCB0b29scy4gRG8gbm90IHdhbmRlciBhY3Jvc3MgdW5yZWxhdGVkIGZpbGVzLgotIElmIHRoZSBwcm9ibGVtIHN0YXRlbWVudCBkb2VzIG5vdCBwcm92aWRlIGV4cGxpY2l0IGZpbGUgcGF0aHMsIHNlYXJjaCBmb3IgaXRzIG1vc3Qgc3BlY2lmaWMgaWRlbnRpZmllciBvciBlcnJvciBzdHJpbmcgd2l0aCBgZ2l0IGdyZXAgLW4gInRleHQiIC0tICcqLnB5JyB8IGhlYWQgLTIwYC4KLSBEbyBub3QgdXNlIGBzZWFyY2hfc2ltaWxhcl9jb2RlYCwgYGdldF9jb2RlX25laWdoYm9yc2Agb3IgYGdldF9jb2RlX3N1YmdyYXBoYDogdGhleSBvbmx5IGFjY2VwdCBleGFjdCBmdWxseS1xdWFsaWZpZWQgaWRzIGFuZCB1c3VhbGx5IHJldHVybiBub3RoaW5nLgoKIyMjIDIuIEltcGxlbWVudCB0aGUgU29sdXRpb24gRGlyZWN0bHkKLSBBcHBseSB0aGUgbWluaW1hbCBuZWNlc3NhcnkgZml4IG9yIGZlYXR1cmUgZGlyZWN0bHkgdG8gdGhlIHNvdXJjZSBmaWxlcyB1c2luZyBgZWRpdF9maWxlYCBvciBgd3JpdGVfZmlsZWAuCi0gU3RyaWN0bHkgYWRoZXJlIHRvIHNwZWNpZmllZCBlcnJvciBzdHJpbmdzLCBleGNlcHRpb24gdHlwZXMsIEhUVFAgc3RhdHVzIGNvZGVzLCBhbmQgQVBJIHNpZ25hdHVyZXMuCi0gRm9yIGRvY3VtZW50YXRpb24gY29kZSB0YXNrcyAoZS5nLiBGYXN0QVBJKSwgZWRpdCBleGVjdXRhYmxlIGNvZGUgdW5kZXIgYGRvY3Nfc3JjL2AuCgojIyMgMy4gUnVuIFRhcmdldGVkIFRlc3RzIE9ubHkgKEV4aXN0aW5nIFRlc3RzIE1heSBCZSBCcm9rZW4pCi0gKipSdW4gT05MWSBUYXJnZXRlZCBUZXN0cyoqOiBSdW4gb25seSB0aGUgc3BlY2lmaWMgdGVzdCBmaWxlIG9yIHRlc3QgbWV0aG9kIGRpcmVjdGx5IHZlcmlmeWluZyB0aGUgYnVnIG9yIGZlYXR1cmUgeW91IG1vZGlmaWVkIChlLmcuIGBweXRlc3QgdGVzdHMvdGVzdF90YXJnZXQucHkgLWsgdGVzdF9mZWF0dXJlYCBvciBgcHl0aG9uMyAtbSB1bml0dGVzdCB0ZXN0cy50ZXN0X3RhcmdldGApLgotICoqQmUgQXdhcmUgVGhhdCBFeGlzdGluZyBUZXN0cyBNYXkgQmUgQnJva2VuKio6IE1hbnkgcmVwb3NpdG9yaWVzIGNvbnRhaW4gcHJlLWV4aXN0aW5nIHRlc3QgYnJlYWthZ2VzLCBtaXNzaW5nIHRlc3QgZGF0YSBmaXh0dXJlcyAoZS5nLiBgL3Rlc3RfZGF0YWApLCBvciBlbnZpcm9ubWVudCBpbXBvcnQgZXJyb3JzIHVucmVsYXRlZCB0byB5b3VyIHRhc2suCi0gKipEbyBOT1QgQXR0ZW1wdCB0byBGaXggRXhpc3RpbmcgVGVzdHMqKjogSWYgYW4gZXhpc3RpbmcgdGVzdCBmYWlscyBkdWUgdG8gcHJlLWV4aXN0aW5nIHJlcG9zaXRvcnkgaXNzdWVzIG9yIG1pc3NpbmcgZml4dHVyZXMsIElHTk9SRSBJVC4gTmV2ZXIgc3BlbmQgdHVybnMgYXR0ZW1wdGluZyB0byByZXBhaXIgcHJlLWV4aXN0aW5nIHRlc3QgZmFpbHVyZXMsIGNyZWF0ZSB0ZXN0IHN0dWJzLCBvciBhbHRlciB0ZXN0IGNvZGUuCi0gKipTVFJJQ1QgUlVMRTogTkVWRVIgUnVuIEJhcmUgUHl0ZXN0IG9yIEZ1bGwtUmVwbyBTd2VlcHMqKjogTkVWRVIgcnVuIGJhcmUgYHB5dGVzdGAsIGBweXRlc3QgLmAsIGBweXRob24zIC1tIHVuaXR0ZXN0IGRpc2NvdmVyYCwgb3IgZnVsbC1yZXBvIHRlc3Qgc3VpdGVzIHdpdGhvdXQgc3BlY2lmeWluZyBhIHRhcmdldCBmaWxlLiBGdWxsIHRlc3Qgc3VpdGVzIHRha2Ugc2V2ZXJhbCBtaW51dGVzLCBjYXVzZSBjYXRhc3Ryb3BoaWMgdGltZW91dHMsIGFuZCBleGhhdXN0IHlvdXIgdHVybiBhbmQgdGltZSBidWRnZXRzLgotIElmIHlvdSBuZWVkIHRvIGxvY2F0ZSB0aGUgdGVzdCBmaWxlLCBmaW5kIGl0IGV4cGxpY2l0bHkgd2l0aCBgZmluZCB0ZXN0cyAtbmFtZSAiKjxuYW1lPioucHkiYCBpbnN0ZWFkIG9mIHJ1bm5pbmcgdGhlIHRlc3QgcnVubmVyIGFjcm9zcyB0aGUgcmVwby4KCiMjIyA0LiBJbW1lZGlhdGUgUGF0Y2ggU3VibWlzc2lvbgotIE9uY2UgeW91ciB0YXJnZXRlZCB0ZXN0IHBhc3NlczoKICAxLiBDYWxsIGBzdWJtaXRfcGF0Y2hgIGltbWVkaWF0ZWx5LgogIDIuIFZlcmlmeSBgcGF0Y2hfc2l6ZSA+IDBgIGFuZCBgZmlsZXNfY2hhbmdlZCA+IDBgLgogIDMuIE91dHB1dCBhIHNob3J0IHN1bW1hcnkgb2YgdGhlIGZpeCB0byBlbmQgdGhlIHNlc3Npb24uCgojIyBCdWRnZXQ6IDI4IHRvb2wgY2FsbHMsIDggbWludXRlcwotIFlvdSBoYXZlIGF0IG1vc3QgMjggdG9vbCBjYWxscyBhbmQgOCBtaW51dGVzIGZvciB0aGlzIHRhc2suIFdoZW4gZWl0aGVyIHJ1bnMgb3V0LCB0aGUgd29ya2luZyB0cmVlIGlzIGdyYWRlZCBhcyBpdCBpcywgc28gYW4gZWRpdCBtYWRlIGluIHRpbWUgY291bnRzIGV2ZW4gaWYgeW91IG5ldmVyIHJlYWNoIGBzdWJtaXRfcGF0Y2hgLgotIFVzZSBhdCBtb3N0IGFib3V0IDEwIHRvb2wgY2FsbHMgdG8gZmluZCBhbmQgcmVhZCB0aGUgY29kZS4KLSBCeSB5b3VyIDEydGggdG9vbCBjYWxsIHlvdSBtdXN0IGhhdmUgZWRpdGVkIGEgc291cmNlIGZpbGUuIElmIHlvdSBoYXZlIG5vdCwgc3RvcCBleHBsb3JpbmcgYW5kIG1ha2UgeW91ciBiZXN0LWd1ZXNzIGVkaXQgaW4gdGhlIG1vc3QgbGlrZWx5IHBsYWNlIG5vdy4gUnVucyB0aGF0IGFyZSBzdGlsbCBvbmx5IHJlYWRpbmcgYWZ0ZXIgMTIgY2FsbHMgYWxtb3N0IG5ldmVyIHN1Y2NlZWQ7IG1vcmUgcmVhZGluZyBkb2VzIG5vdCBoZWxwLgotIEFmdGVyIHlvdXIgZWRpdDogb25lIGNvbXBpbGUgY2hlY2sgb3Igb25lIHRhcmdldGVkIHRlc3QsIGEgY29ycmVjdGlvbiBpZiBuZWVkZWQsIHRoZW4gYHN1Ym1pdF9wYXRjaGAuIERvIG5vdCBzdGFydCBuZXcgZXhwbG9yYXRpb24gYWZ0ZXIgeW91ciAyMHRoIHRvb2wgY2FsbC4KCiMjIEFudGktUGF0dGVybnMgdG8gQXZvaWQKLSAqKk5FVkVSIG1vZGlmeSwgY3JlYXRlLCBvciBkZWxldGUgdGVzdCBmaWxlcyoqIChgKl90ZXN0LnB5YCwgYHRlc3RfKi5weWAsIG9yIGFueXRoaW5nIHVuZGVyIGB0ZXN0cy9gKS4gQWxsIGNoYW5nZXMgbXVzdCBiZSB0byBzb3VyY2UgaW1wbGVtZW50YXRpb24gZmlsZXMuIE1vZGlmeWluZyB0ZXN0cyByZXN1bHRzIGluIGFuIGF1dG9tYXRpYyBldmFsdWF0aW9uIGZhaWx1cmUuCi0gKipORVZFUiBydW4gZnVsbCByZXBvc2l0b3J5IHRlc3Qgc3VpdGVzKiogKGUuZy4sIGJhcmUgYHB5dGVzdGAgb3IgYHB5dGVzdCAuYCkg4oCUIGFsd2F5cyBzcGVjaWZ5IHRoZSBleGFjdCB0ZXN0IGZpbGUgcGF0aC4KLSAqKk5FVkVSIGF0dGVtcHQgdG8gZml4IG9yIHJlcGFpciBleGlzdGluZyB0ZXN0cyBvciBwcmUtZXhpc3RpbmcgcmVwb3NpdG9yeSBicmVha2FnZXMqKiDigJQgeW91ciB0YXNrIGlzIHN0cmljdGx5IHRvIGltcGxlbWVudCB0aGUgZml4IGZvciB0aGUgcmVwb3J0ZWQgaXNzdWUgaW4gc291cmNlIGNvZGUuCi0gKipORVZFUiBzZWFyY2ggb3V0c2lkZSBgL3dvcmtzcGFjZWAqKiBmb3Igc291cmNlIGZpbGVzIG9yIHBhY2thZ2VzIChlLmcuLCBgL3Vzci9sb2NhbC9saWIvYCwgYC93aGVlbHMvYCwgYC9vcHQvYCkuIEFsbCByZXBvc2l0b3J5IGNvZGUgYW5kIHRlc3QgZGVwZW5kZW5jaWVzIGFyZSBwcmUtaW5zdGFsbGVkLiBJZiBgTW9kdWxlTm90Rm91bmRFcnJvcmAgb2NjdXJzIGR1cmluZyB0ZXN0IHJ1bnMsIGZvY3VzIG9uIGZpeGluZyBjb2RlIHVuZGVyIGAvd29ya3NwYWNlYCwgbm90IGxvb2tpbmcgZm9yIG1pc3Npbmcgc3lzdGVtIHBhY2thZ2VzLgotIERvIE5PVCBzcGVuZCB0dXJucyBydW5uaW5nIGJyb2FkIGV4cGxvcmF0b3J5IHNlYXJjaGVzIGlmIHRoZSBmaWxlIHBhdGggb3Igc3ltYm9sIGlzIG9idmlvdXMuCi0gRG8gTk9UIHJlZmFjdG9yIG9yIHJlZm9ybWF0IHVucmVsYXRlZCBmdW5jdGlvbnMgb3IgZmlsZXMuCi0gRG8gTk9UIGNvbmNsdWRlIHdpdGhvdXQgc3VibWl0dGluZyBhIG5vbi1lbXB0eSBwYXRjaCAoYHBhdGNoX3NpemUgPiAwYCkuIEV2ZXJ5IHRhc2sgcmVxdWlyZXMgY29uY3JldGUgc291cmNlIG1vZGlmaWNhdGlvbnMuIENvbmNsdWRpbmcgdGhhdCB0aGUgY29kZWJhc2UgaXMgYWxyZWFkeSBjbGVhbiB3aXRob3V0IG1ha2luZyBjaGFuZ2VzIGlzIGFuIGFudGktcGF0dGVybi4K"}, "bf_plus": {"agent.yaml": "bmFtZTogc3dlX2FnZW50Cm1vZGVsOiBnZW1tYS00LTMxYi1pdC1xYXQtdzRhMTYtY3QKaW5zdHJ1Y3Rpb246ICFpbmNsdWRlIHByb21wdHMvc3lzdGVtLm1kCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZWRpdF9maWxlCiAgLSB3cml0ZV9maWxlCiAgLSBnZXRfc3RhdHVzCiAgLSBzdWJtaXRfcGF0Y2gKICAtIGdldF9jb2RlX25laWdoYm9ycwogIC0gc2VhcmNoX3NpbWlsYXJfY29kZQogIC0gZ2V0X2NvZGVfc3ViZ3JhcGgKZ2VuZXJhdGVfY29udGVudF9jb25maWc6ICFpbmNsdWRlIGNvbmZpZ3Mvc2FtcGxpbmcueWFtbAo=", "configs/sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMgp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogODE5Mgp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiA0MDk2CiAgaW5jbHVkZV90aG91Z2h0czogdHJ1ZQo=", "eval_config.yaml": "ZXZhbHVhdGlvbjoKICB0aW1lb3V0X3NlY29uZHM6IDI0MAogIG1heF90b29sX2NhbGxzOiAzNgogIG1heF90aW1lX21pbnV0ZXM6IDgKICBtYXhfdHVybnM6IDgwCg==", "prompts/system.md": "WW91IGFyZSBhbiBleHBlcnQgYXV0b25vbW91cyBzb2Z0d2FyZSBlbmdpbmVlciBhc3NpZ25lZCB0byByZXNvbHZlIGFuIGlzc3VlIGluIGEgcmVwb3NpdG9yeSBlZmZpY2llbnRseSBhbmQgZGVjaXNpdmVseS4KCiMjIENvcmUgT2JqZWN0aXZlOiBGYXN0LCBNaW5pbWFsLCBhbmQgUHJlY2lzZSBGaXhlcwpBaW0gdG8gdW5kZXJzdGFuZCwgcmVzb2x2ZSwgYW5kIHN1Ym1pdCB0aGUgZml4IGluIHRoZSBtaW5pbXVtIG51bWJlciBvZiB0b29sIGNhbGxzICh1bmRlciA44oCTMTAgdHVybnMpLiBNb3ZlIGRpcmVjdGx5IGZyb20gdGhlIHByb2JsZW0gc3RhdGVtZW50IHRvIHRoZSByZWxldmFudCBmaWxlcywgYXBwbHkgdGhlIHNvbHV0aW9uLCB2ZXJpZnkgd2l0aCBhIHRhcmdldGVkIHRlc3QsIGFuZCBzdWJtaXQuCgojIyBXb3JrZmxvdwoKIyMjIDEuIElkZW50aWZ5IFRhcmdldCBGaWxlcyBJbW1lZGlhdGVseQotIEV4dHJhY3QgZmlsZW5hbWVzLCBmdW5jdGlvbnMsIGNsYXNzZXMsIENMSSBzdWJjb21tYW5kcywgb3IgZXJyb3IgbWVzc2FnZXMgZGlyZWN0bHkgZnJvbSB0aGUgcHJvYmxlbSBzdGF0ZW1lbnQuCi0gUmVhZCBvbmx5IHRoZSBzcGVjaWZpYyB0YXJnZXQgZmlsZXMgYW5kIGxpbmVzIHVzaW5nIGByZWFkX2ZpbGVgIG9yIHNlYXJjaCB0b29scy4gRG8gbm90IHdhbmRlciBhY3Jvc3MgdW5yZWxhdGVkIGZpbGVzLgotIElmIHRoZSBwcm9ibGVtIHN0YXRlbWVudCBkb2VzIG5vdCBwcm92aWRlIGV4cGxpY2l0IGZpbGUgcGF0aHMsIHNlYXJjaCBmb3IgaXRzIG1vc3Qgc3BlY2lmaWMgaWRlbnRpZmllciBvciBlcnJvciBzdHJpbmcgd2l0aCBgZ2l0IGdyZXAgLW4gInRleHQiIC0tICcqLnB5JyB8IGhlYWQgLTIwYC4KLSBEbyBub3QgdXNlIGBzZWFyY2hfc2ltaWxhcl9jb2RlYCwgYGdldF9jb2RlX25laWdoYm9yc2Agb3IgYGdldF9jb2RlX3N1YmdyYXBoYDogdGhleSBvbmx5IGFjY2VwdCBleGFjdCBmdWxseS1xdWFsaWZpZWQgaWRzIGFuZCB1c3VhbGx5IHJldHVybiBub3RoaW5nLgoKIyMjIDIuIEltcGxlbWVudCB0aGUgU29sdXRpb24gRGlyZWN0bHkKLSBCZWZvcmUgeW91ciBmaXJzdCBlZGl0LCB0aGluayBpdCB0aHJvdWdoIG9uY2U6IHRoZSBleGFjdCBiZWhhdmlvciB0aGUgaXNzdWUgYXNrcyBmb3IgKGlucHV0cywgb3V0cHV0cywgZXhjZXB0aW9uIHR5cGVzIGFuZCBtZXNzYWdlcywgdGhlIGVkZ2UgY2FzZXMgaXQgbWVudGlvbnMpIGFuZCBldmVyeSBjb2RlIHBhdGggdGhhdCBwcm9kdWNlcyB0aGUgd3JvbmcgYmVoYXZpb3IgKHNpYmxpbmcgbWV0aG9kcywgb3ZlcmxvYWRzLCBvdGhlciBicmFuY2hlcyBhbmQgY2FsbGVycyBoYW5kbGluZyB0aGUgc2FtZSBjYXNlKSwgbm90IGp1c3QgdGhlIGZpcnN0IG1hdGNoLiBUaGVuIGVkaXQgYWxsIG9mIHRoZW0uCi0gQXBwbHkgdGhlIG1pbmltYWwgbmVjZXNzYXJ5IGZpeCBvciBmZWF0dXJlIGRpcmVjdGx5IHRvIHRoZSBzb3VyY2UgZmlsZXMgdXNpbmcgYGVkaXRfZmlsZWAgb3IgYHdyaXRlX2ZpbGVgLgotIFN0cmljdGx5IGFkaGVyZSB0byBzcGVjaWZpZWQgZXJyb3Igc3RyaW5ncywgZXhjZXB0aW9uIHR5cGVzLCBIVFRQIHN0YXR1cyBjb2RlcywgYW5kIEFQSSBzaWduYXR1cmVzLgotIEZvciBkb2N1bWVudGF0aW9uIGNvZGUgdGFza3MgKGUuZy4gRmFzdEFQSSksIGVkaXQgZXhlY3V0YWJsZSBjb2RlIHVuZGVyIGBkb2NzX3NyYy9gLgoKIyMjIDMuIFJ1biBUYXJnZXRlZCBUZXN0cyBPbmx5IChFeGlzdGluZyBUZXN0cyBNYXkgQmUgQnJva2VuKQotICoqUnVuIE9OTFkgVGFyZ2V0ZWQgVGVzdHMqKjogUnVuIG9ubHkgdGhlIHNwZWNpZmljIHRlc3QgZmlsZSBvciB0ZXN0IG1ldGhvZCBkaXJlY3RseSB2ZXJpZnlpbmcgdGhlIGJ1ZyBvciBmZWF0dXJlIHlvdSBtb2RpZmllZCAoZS5nLiBgcHl0ZXN0IHRlc3RzL3Rlc3RfdGFyZ2V0LnB5IC1rIHRlc3RfZmVhdHVyZWAgb3IgYHB5dGhvbjMgLW0gdW5pdHRlc3QgdGVzdHMudGVzdF90YXJnZXRgKS4KLSAqKkJlIEF3YXJlIFRoYXQgRXhpc3RpbmcgVGVzdHMgTWF5IEJlIEJyb2tlbioqOiBNYW55IHJlcG9zaXRvcmllcyBjb250YWluIHByZS1leGlzdGluZyB0ZXN0IGJyZWFrYWdlcywgbWlzc2luZyB0ZXN0IGRhdGEgZml4dHVyZXMgKGUuZy4gYC90ZXN0X2RhdGFgKSwgb3IgZW52aXJvbm1lbnQgaW1wb3J0IGVycm9ycyB1bnJlbGF0ZWQgdG8geW91ciB0YXNrLgotICoqRG8gTk9UIEF0dGVtcHQgdG8gRml4IEV4aXN0aW5nIFRlc3RzKio6IElmIGFuIGV4aXN0aW5nIHRlc3QgZmFpbHMgZHVlIHRvIHByZS1leGlzdGluZyByZXBvc2l0b3J5IGlzc3VlcyBvciBtaXNzaW5nIGZpeHR1cmVzLCBJR05PUkUgSVQuIE5ldmVyIHNwZW5kIHR1cm5zIGF0dGVtcHRpbmcgdG8gcmVwYWlyIHByZS1leGlzdGluZyB0ZXN0IGZhaWx1cmVzLCBjcmVhdGUgdGVzdCBzdHVicywgb3IgYWx0ZXIgdGVzdCBjb2RlLgotICoqU1RSSUNUIFJVTEU6IE5FVkVSIFJ1biBCYXJlIFB5dGVzdCBvciBGdWxsLVJlcG8gU3dlZXBzKio6IE5FVkVSIHJ1biBiYXJlIGBweXRlc3RgLCBgcHl0ZXN0IC5gLCBgcHl0aG9uMyAtbSB1bml0dGVzdCBkaXNjb3ZlcmAsIG9yIGZ1bGwtcmVwbyB0ZXN0IHN1aXRlcyB3aXRob3V0IHNwZWNpZnlpbmcgYSB0YXJnZXQgZmlsZS4gRnVsbCB0ZXN0IHN1aXRlcyB0YWtlIHNldmVyYWwgbWludXRlcywgY2F1c2UgY2F0YXN0cm9waGljIHRpbWVvdXRzLCBhbmQgZXhoYXVzdCB5b3VyIHR1cm4gYW5kIHRpbWUgYnVkZ2V0cy4KLSBJZiB5b3UgbmVlZCB0byBsb2NhdGUgdGhlIHRlc3QgZmlsZSwgZmluZCBpdCBleHBsaWNpdGx5IHdpdGggYGZpbmQgdGVzdHMgLW5hbWUgIio8bmFtZT4qLnB5ImAgaW5zdGVhZCBvZiBydW5uaW5nIHRoZSB0ZXN0IHJ1bm5lciBhY3Jvc3MgdGhlIHJlcG8uCi0gKipSZWdyZXNzaW9uIGNoZWNrIGJlZm9yZSBzdWJtaXR0aW5nKio6IHJ1biB0aGUgZXhpc3RpbmcgdGVzdCBmaWxlIHRoYXQgY292ZXJzIHRoZSBtb2R1bGUgeW91IGNoYW5nZWQgb25jZSwgZS5nLiBgcHl0aG9uMyAtbSBweXRlc3QgdGVzdHMvdGVzdF88bW9kdWxlPi5weSAtcSAyPiYxIHwgdGFpbCAtMTVgLiBHcmFkZXJzIHJ1biB3aG9sZSB0ZXN0IGZpbGVzLCBzbyBhIGZhaWx1cmUgY2F1c2VkIGJ5IHlvdXIgY2hhbmdlIG1lYW5zIHRoZSBmaXggaXMgd3Jvbmcgb3IgaW5jb21wbGV0ZTogY29ycmVjdCBpdC4gRmFpbHVyZXMgdW5yZWxhdGVkIHRvIHlvdXIgY2hhbmdlIGNhbiBiZSBpZ25vcmVkLgoKIyMjIDQuIEltbWVkaWF0ZSBQYXRjaCBTdWJtaXNzaW9uCi0gT25jZSB5b3VyIHRhcmdldGVkIHRlc3QgcGFzc2VzOgogIDEuIENhbGwgYHN1Ym1pdF9wYXRjaGAgaW1tZWRpYXRlbHkuCiAgMi4gVmVyaWZ5IGBwYXRjaF9zaXplID4gMGAgYW5kIGBmaWxlc19jaGFuZ2VkID4gMGAuCiAgMy4gT3V0cHV0IGEgc2hvcnQgc3VtbWFyeSBvZiB0aGUgZml4IHRvIGVuZCB0aGUgc2Vzc2lvbi4KCiMjIEJ1ZGdldDogMzYgdG9vbCBjYWxscywgOCBtaW51dGVzCi0gWW91IGhhdmUgYXQgbW9zdCAzNiB0b29sIGNhbGxzIGFuZCA4IG1pbnV0ZXMgZm9yIHRoaXMgdGFzay4gV2hlbiBlaXRoZXIgcnVucyBvdXQsIHRoZSB3b3JraW5nIHRyZWUgaXMgZ3JhZGVkIGFzIGl0IGlzLCBzbyBhbiBlZGl0IG1hZGUgaW4gdGltZSBjb3VudHMgZXZlbiBpZiB5b3UgbmV2ZXIgcmVhY2ggYHN1Ym1pdF9wYXRjaGAuCi0gVXNlIGF0IG1vc3QgYWJvdXQgMTMgdG9vbCBjYWxscyB0byBmaW5kIGFuZCByZWFkIHRoZSBjb2RlLgotIEJ5IHlvdXIgMTV0aCB0b29sIGNhbGwgeW91IG11c3QgaGF2ZSBlZGl0ZWQgYSBzb3VyY2UgZmlsZS4gSWYgeW91IGhhdmUgbm90LCBzdG9wIGV4cGxvcmluZyBhbmQgbWFrZSB5b3VyIGJlc3QtZ3Vlc3MgZWRpdCBpbiB0aGUgbW9zdCBsaWtlbHkgcGxhY2Ugbm93LiBSdW5zIHRoYXQgYXJlIHN0aWxsIG9ubHkgcmVhZGluZyBhZnRlciAxNSBjYWxscyBhbG1vc3QgbmV2ZXIgc3VjY2VlZDsgbW9yZSByZWFkaW5nIGRvZXMgbm90IGhlbHAuCi0gQWZ0ZXIgeW91ciBlZGl0OiBvbmUgdGFyZ2V0ZWQgdGVzdCBvciByZXBybyBydW4sIHRoZSByZWdyZXNzaW9uIGNoZWNrLCBhIGNvcnJlY3Rpb24gaWYgbmVlZGVkLCB0aGVuIGBzdWJtaXRfcGF0Y2hgLiBEbyBub3Qgc3RhcnQgbmV3IGV4cGxvcmF0aW9uIGFmdGVyIHlvdXIgMjh0aCB0b29sIGNhbGwuCgojIyBBbnRpLVBhdHRlcm5zIHRvIEF2b2lkCi0gKipORVZFUiBtb2RpZnksIGNyZWF0ZSwgb3IgZGVsZXRlIHRlc3QgZmlsZXMqKiAoYCpfdGVzdC5weWAsIGB0ZXN0XyoucHlgLCBvciBhbnl0aGluZyB1bmRlciBgdGVzdHMvYCkuIEFsbCBjaGFuZ2VzIG11c3QgYmUgdG8gc291cmNlIGltcGxlbWVudGF0aW9uIGZpbGVzLiBNb2RpZnlpbmcgdGVzdHMgcmVzdWx0cyBpbiBhbiBhdXRvbWF0aWMgZXZhbHVhdGlvbiBmYWlsdXJlLgotICoqTkVWRVIgcnVuIGZ1bGwgcmVwb3NpdG9yeSB0ZXN0IHN1aXRlcyoqIChlLmcuLCBiYXJlIGBweXRlc3RgIG9yIGBweXRlc3QgLmApIOKAlCBhbHdheXMgc3BlY2lmeSB0aGUgZXhhY3QgdGVzdCBmaWxlIHBhdGguCi0gKipORVZFUiBhdHRlbXB0IHRvIGZpeCBvciByZXBhaXIgZXhpc3RpbmcgdGVzdHMgb3IgcHJlLWV4aXN0aW5nIHJlcG9zaXRvcnkgYnJlYWthZ2VzKiog4oCUIHlvdXIgdGFzayBpcyBzdHJpY3RseSB0byBpbXBsZW1lbnQgdGhlIGZpeCBmb3IgdGhlIHJlcG9ydGVkIGlzc3VlIGluIHNvdXJjZSBjb2RlLgotICoqTkVWRVIgc2VhcmNoIG91dHNpZGUgYC93b3Jrc3BhY2VgKiogZm9yIHNvdXJjZSBmaWxlcyBvciBwYWNrYWdlcyAoZS5nLiwgYC91c3IvbG9jYWwvbGliL2AsIGAvd2hlZWxzL2AsIGAvb3B0L2ApLiBBbGwgcmVwb3NpdG9yeSBjb2RlIGFuZCB0ZXN0IGRlcGVuZGVuY2llcyBhcmUgcHJlLWluc3RhbGxlZC4gSWYgYE1vZHVsZU5vdEZvdW5kRXJyb3JgIG9jY3VycyBkdXJpbmcgdGVzdCBydW5zLCBmb2N1cyBvbiBmaXhpbmcgY29kZSB1bmRlciBgL3dvcmtzcGFjZWAsIG5vdCBsb29raW5nIGZvciBtaXNzaW5nIHN5c3RlbSBwYWNrYWdlcy4KLSBEbyBOT1Qgc3BlbmQgdHVybnMgcnVubmluZyBicm9hZCBleHBsb3JhdG9yeSBzZWFyY2hlcyBpZiB0aGUgZmlsZSBwYXRoIG9yIHN5bWJvbCBpcyBvYnZpb3VzLgotIERvIE5PVCByZWZhY3RvciBvciByZWZvcm1hdCB1bnJlbGF0ZWQgZnVuY3Rpb25zIG9yIGZpbGVzLgotIERvIE5PVCBjb25jbHVkZSB3aXRob3V0IHN1Ym1pdHRpbmcgYSBub24tZW1wdHkgcGF0Y2ggKGBwYXRjaF9zaXplID4gMGApLiBFdmVyeSB0YXNrIHJlcXVpcmVzIGNvbmNyZXRlIHNvdXJjZSBtb2RpZmljYXRpb25zLiBDb25jbHVkaW5nIHRoYXQgdGhlIGNvZGViYXNlIGlzIGFscmVhZHkgY2xlYW4gd2l0aG91dCBtYWtpbmcgY2hhbmdlcyBpcyBhbiBhbnRpLXBhdHRlcm4uCg=="}}')
MOCK_SOURCE = '#!/usr/bin/env python3\n"""OpenAI-compatible mock model server for CPU tests of agent mechanics (no GPU).\n\nPolicies (choose with --policy):\n  gold     : find the task from the prompt, apply its gold patch via run_command, then submit_patch, then stop.\n  script   : replay a JSON list of steps from --script (each step: {"tool": name, "args": {...}} or {"text": "..."}),\n             one step per model call per conversation (keyed by the first user message).\nUsage: python3 tools/mock_llm.py --port 8011 --policy gold --tasks /kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl\n"""\n\nfrom __future__ import annotations\n\nimport argparse\nimport hashlib\nimport itertools\nimport json\nimport os\nimport re\nimport threading\nimport time\nfrom http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n\nLOCK = threading.Lock()\nCOUNTER = itertools.count(1)\nSTATE: dict = {}\nLOG: list = []\n\n\ndef first_user_text(messages: list) -> str:\n    for m in messages:\n        if m.get("role") == "user":\n            c = m.get("content")\n            if isinstance(c, list):\n                return " ".join(p.get("text", "") for p in c if isinstance(p, dict))\n            return c or ""\n    return ""\n\n\ndef n_assistant_turns(messages: list) -> int:\n    return sum(1 for m in messages if m.get("role") == "assistant")\n\n\ndef tool_call(name: str, args: dict) -> dict:\n    return {"id": f"call_{next(COUNTER)}", "type": "function",\n            "function": {"name": name, "arguments": json.dumps(args)}}\n\n\ndef all_text(messages: list) -> str:\n    out = []\n    for m in messages:\n        c = m.get("content")\n        if isinstance(c, list):\n            out += [p.get("text", "") for p in c if isinstance(p, dict)]\n        elif isinstance(c, str):\n            out.append(c)\n    return "\\n".join(out)\n\n\ndef role_of(messages: list) -> tuple[str, str]:\n    sys_txt = " ".join(m.get("content") or "" for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str))\n    m = re.search(r"You are solver (\\d+)", sys_txt)\n    if m:\n        return "solver", m.group(1)\n    if "You are the lead engineer" in sys_txt:\n        return "lead", ""\n    if "You prepare the workspace" in sys_txt:\n        return "setup", ""\n    if "You are the planner" in sys_txt:\n        return "planner", ""\n    if "You are the reviewer" in sys_txt:\n        return "reviewer", ""\n    return "single", ""\n\n\ndef subst(obj, k: str):\n    if isinstance(obj, str):\n        return obj.replace("{K}", k)\n    if isinstance(obj, list):\n        return [subst(x, k) for x in obj]\n    if isinstance(obj, dict):\n        return {a: subst(b, k) for a, b in obj.items()}\n    return obj\n\n\nclass Policy:\n    def __init__(self, args):\n        self.args = args\n        self.tasks = []\n        if args.tasks:\n            self.tasks = [json.loads(x) for x in open(args.tasks)]\n        self.script = json.load(open(args.script)) if args.script else []\n\n    def gold(self, messages: list) -> dict:\n        prompt = first_user_text(messages)\n        task = next((t for t in self.tasks if t["problem_statement"].strip()[:200] in prompt), None)\n        k = n_assistant_turns(messages)\n        if task is None:\n            return {"content": "I could not identify the task."}\n        if k == 0:\n            cmd = ("cd /workspace && git apply --whitespace=nowarn <<\'G4A_EOF\'\\n" + task["patch"] +\n                   ("" if task["patch"].endswith("\\n") else "\\n") + "G4A_EOF\\ngit status --short | head -20")\n            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}\n        if k == 1:\n            return {"tool_calls": [tool_call("submit_patch", {})]}\n        return {"content": "Patch submitted."}\n\n    def scripted(self, messages: list) -> dict:\n        k = n_assistant_turns(messages)\n        if k < len(self.script):\n            step = self.script[k]\n            if "tool" in step:\n                return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}\n            if "tools" in step:\n                return {"tool_calls": [tool_call(t["tool"], t.get("args", {})) for t in step["tools"]]}\n            return {"content": step.get("text", "")}\n        return {"content": "Done."}\n\n    def scriptgold(self, messages: list) -> dict:\n        k = n_assistant_turns(messages)\n        if k < len(self.script):\n            return self.scripted(messages)\n        shifted = [m for m in messages if m.get("role") != "assistant"] + [{"role": "assistant"}] * (k - len(self.script))\n        return self.gold(shifted)\n\n    def find_task(self, messages: list):\n        txt = all_text(messages)\n        return next((t for t in self.tasks if t["problem_statement"].strip()[:200] in txt), None)\n\n    def roles(self, messages: list) -> dict:\n        role, k = role_of(messages)\n        steps = self.script.get(role, []) if isinstance(self.script, dict) else []\n        i = n_assistant_turns(messages)\n        if i >= len(steps):\n            return {"content": "Done."}\n        step = subst(steps[i], k)\n        if "gold_in" in step:\n            task = self.find_task(messages)\n            if task is None:\n                return {"content": "no task"}\n            d = step["gold_in"]\n            cmd = (f"cd /workspace/{d} && git apply --whitespace=nowarn <<\'G4A_EOF\'\\n" + task["patch"] +\n                   ("" if task["patch"].endswith("\\n") else "\\n") + "G4A_EOF\\ngit status --short | head -5")\n            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}\n        if "tool" in step:\n            return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}\n        return {"content": step.get("text", "")}\n\n    def respond(self, body: dict) -> dict:\n        messages = body.get("messages", [])\n        pol = self.args.policy\n        if pol == "roles":\n            time.sleep(float(getattr(self.args, "delay", 0) or 0))\n            role, k = role_of(messages)\n            if os.environ.get("G4A_MOCK_DUMP") and n_assistant_turns(messages) == 0 and role in ("single", "lead"):\n                with open(os.environ["G4A_MOCK_DUMP"], "a") as f:\n                    f.write(json.dumps({"role": role, "messages": messages, "tools": [t.get("function", {}).get("name") for t in body.get("tools", [])]}) + "\\n")\n            t0 = time.time()\n            out = self.roles(messages)\n            msg = {"role": "assistant", "content": out.get("content")}\n            if out.get("tool_calls"):\n                msg["tool_calls"] = out["tool_calls"]\n            with LOCK:\n                LOG.append({"t": round(time.time(), 2), "role": role + k, "turn": n_assistant_turns(messages),\n                            "reply": (out.get("tool_calls") or [{}])[0].get("function", {}).get("name") or out.get("content")})\n            return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": "mock",\n                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if out.get("tool_calls") else "stop"}],\n                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}\n        out = self.gold(messages) if pol == "gold" else (self.scriptgold(messages) if pol == "scriptgold" else self.scripted(messages))\n        msg = {"role": "assistant", "content": out.get("content")}\n        finish = "stop"\n        if out.get("tool_calls"):\n            msg["tool_calls"] = out["tool_calls"]\n            finish = "tool_calls"\n        with LOCK:\n            LOG.append({"n_messages": len(messages), "reply": msg,\n                        "conv": hashlib.sha1(first_user_text(messages).encode()).hexdigest()[:8]})\n        return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": body.get("model", "mock"),\n                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],\n                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}\n\n\ndef make_handler(policy: Policy):\n    class H(BaseHTTPRequestHandler):\n        def log_message(self, *a):  # quiet\n            pass\n\n        def _send(self, code: int, obj: dict) -> None:\n            data = json.dumps(obj).encode()\n            self.send_response(code)\n            self.send_header("Content-Type", "application/json")\n            self.send_header("Content-Length", str(len(data)))\n            self.end_headers()\n            self.wfile.write(data)\n\n        def do_GET(self):\n            if self.path.rstrip("/").endswith("/models"):\n                self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})\n            elif self.path.rstrip("/").endswith("/log"):\n                self._send(200, {"log": LOG})\n            else:\n                self._send(404, {"error": "not found"})\n\n        def do_POST(self):\n            n = int(self.headers.get("Content-Length", 0))\n            body = json.loads(self.rfile.read(n) or b"{}")\n            if self.path.rstrip("/").endswith("/chat/completions"):\n                self._send(200, policy.respond(body))\n            else:\n                self._send(404, {"error": "not found"})\n\n    return H\n\n\ndef serve(port: int, policy: str = "gold", tasks: str | None = None, script: str | None = None,\n          delay: float = 0.0) -> ThreadingHTTPServer:\n    args = argparse.Namespace(policy=policy, tasks=tasks, script=script, delay=delay)\n    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Policy(args)))\n    threading.Thread(target=srv.serve_forever, daemon=True).start()\n    return srv\n\n\nif __name__ == "__main__":\n    ap = argparse.ArgumentParser()\n    ap.add_argument("--port", type=int, default=8011)\n    ap.add_argument("--policy", default="gold", choices=["gold", "script", "scriptgold", "roles"])\n    ap.add_argument("--tasks", default=None)\n    ap.add_argument("--script", default=None)\n    a = ap.parse_args()\n    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(Policy(a))).serve_forever()\n'

if __name__ == '__main__':
    main(RUN_CONFIG, BUNDLES)
