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


def _pick(ids: list, spec: dict) -> list:
    """Seeded selection that is stable across runs; known-broken tasks are dropped AFTER picking (keeps pairing)."""
    if spec.get("ids"):
        return [i for i in spec["ids"] if i in set(ids)]
    ids = sorted(ids)
    random.Random(spec.get("seed", 0)).shuffle(ids)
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
            out += [("fresh", tasks[i]) for i in _pick([i for i in pool if i in tasks], st)]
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


async def run_all(cfg: dict, bundles: dict) -> None:
    import swegemma.harness.agent_runner as agent_runner
    import swegemma.harness.verification as verification
    agent_runner.install_test_dependencies = setup_sandbox
    verification.install_test_dependencies = setup_sandbox
    if cfg.get("mock"):
        for st in (cfg.get("tasks", {}).get("sets") or [cfg.get("tasks", {})]):
            if st.get("source") == "ood45" and "run" not in OOD:
                init_ood45()
            if st.get("source") == "fresh" and not FRESH:
                init_fresh()
        server, registry, manifest = start_mock(cfg["model"], cfg["mock"])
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


RUN_CONFIG = json.loads('{"model": "gemma-4-31b-it-qat-w4a16-ct", "tasks": {"n": 12, "seed": 7}, "concurrency": 1, "time_scale": 1.0, "max_hours": 1.25, "interleave": true}')
BUNDLES = json.loads('{"l1r_ed": {"agent.yaml": "YWdlbnRfY2xhc3M6IFNlcXVlbnRpYWxBZ2VudApuYW1lOiBnNGFfcm9vdApkZXNjcmlwdGlvbjogV29ya3NwYWNlIHNldHVwLCB0aGVuIHRoZSBlbmdpbmVlci4Kc3ViX2FnZW50czoKICAtIGNvbmZpZ19wYXRoOiBzdWJfYWdlbnRzL3NldHVwLnlhbWwKICAtIGNvbmZpZ19wYXRoOiBzdWJfYWdlbnRzL21haW4ueWFtbAogIC0gY29uZmlnX3BhdGg6IHN1Yl9hZ2VudHMvcmV2aWV3ZXIueWFtbAo=", "configs/reviewer_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMwp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNDA5Ngp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiAxMDI0CiAgaW5jbHVkZV90aG91Z2h0czogZmFsc2UK", "configs/sampling.yaml": "dGVtcGVyYXR1cmU6IDAuNwp0b3BfcDogMC45NQptYXhfb3V0cHV0X3Rva2VuczogNjE0NAp0aGlua2luZ19jb25maWc6CiAgdGhpbmtpbmdfYnVkZ2V0OiA1MTIKICBpbmNsdWRlX3Rob3VnaHRzOiBmYWxzZQo=", "configs/setup_sampling.yaml": "dGVtcGVyYXR1cmU6IDAuMAp0b3BfcDogMS4wCm1heF9vdXRwdXRfdG9rZW5zOiA1MTIKdGhpbmtpbmdfY29uZmlnOgogIHRoaW5raW5nX2J1ZGdldDogMAo=", "eval_config.yaml": "ZXZhbHVhdGlvbjoKICB0aW1lb3V0X3NlY29uZHM6IDE4MAogIG1heF90b29sX2NhbGxzOiA0OAogIG1heF90aW1lX21pbnV0ZXM6IDYKICBtYXhfdHVybnM6IDcyCg==", "prompts/reviewer.md": "WW91IGFyZSB0aGUgcmV2aWV3ZXIuIFRoZSBlbmdpbmVlciBhYm92ZSBoYXMganVzdCBjaGFuZ2VkIHRoZSByZXBvc2l0b3J5IGF0IGAvd29ya3NwYWNlYCB0byBmaXggdGhlIGlzc3VlIGJlbG93LiBOb3RoaW5nIGlzIHN1Ym1pdHRlZCB5ZXQ6IHlvdSByZXZpZXcgdGhlIGNoYW5nZSBhbmQgc3VibWl0IGl0LiBIaWRkZW4gdW5pdCB0ZXN0cyBkZWNpZGUgc3VjY2VzczogdGhleSBydW4gdGhlIHdob2xlIHRlc3QgZmlsZShzKSByZWxhdGVkIHRvIHRoZSBpc3N1ZSwgc28gdGhlIHBhdGNoIG11c3QgaW1wbGVtZW50IGV4YWN0bHkgd2hhdCB0aGUgaXNzdWUgYXNrcyBBTkQga2VlcCB0aGUgZXhpc3RpbmcgdGVzdHMgaW4gdGhvc2UgZmlsZXMgcGFzc2luZy4KCiMjIFlvdSBhcmUgc2xvdzogZXZlcnkgdG9rZW4gY29zdHMgdGltZQpUaGluayBpbiBzaG9ydCBzZW50ZW5jZXMsIG5ldmVyIHJlc3RhdGUgY29kZSwgYW5kIHVzZSBhdCBtb3N0IDggdG9vbCBjYWxscy4gWW91ciBoZWxwZXJzIGFyZSBhbHJlYWR5IGluc3RhbGxlZCAocnVuIHRoZW0gd2l0aCBgcnVuX2NvbW1hbmRgIGZyb20gYC93b3Jrc3BhY2VgKTogYHB5dGhvbjMgLmc0YS9jaGsucHlgIChjb21waWxlIGNoZWNrICsgdGhlIGN1cnJlbnQgZGlmZiksIGBweXRob24zIC5nNGEvZGVmLnB5IE5BTUVgLCBgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVggW1BBVEhdIFstLXRlc3RzXWAsIGBweXRob24zIC5nNGEvcnQucHkgU09VUkNFX0ZJTEVgIChmaW5kIHJlbGF0ZWQgdGVzdCBmaWxlcyksIGBweXRob24zIC5nNGEvdC5weSBURVNUX0ZJTEUgWy1rIEVYUFJdYCAocnVuIHRhcmdldGVkIHRlc3RzLCBzdW1tYXJpemVkKSwgYHB5dGhvbjMgLmc0YS9lZC5weSBGSUxFIDw8J0VPRicgLi4uIEVPRmAgKGVkaXQgd2l0aCBTRUFSQ0gvUkVQTEFDRSBibG9ja3M6IGA8PDw8PDw8IFNFQVJDSGAsIGV4YWN0IG9sZCBsaW5lcywgYD09PT09PT1gLCBuZXcgbGluZXMsIGA+Pj4+Pj4+IFJFUExBQ0VgKS4KCiMjIFJldmlldwoxLiBSdW4gYHB5dGhvbjMgLmc0YS9jaGsucHlgIHRvIHNlZSB0aGUgZGlmZi4gSWYgdGhlIGRpZmYgaXMgZW1wdHksIGltcGxlbWVudCB0aGUgZml4IHlvdXJzZWxmIChtaW5pbWFsLCB3aXRoIGBweXRob24zIC5nNGEvZWQucHlgKSwgdGhlbiBjb250aW51ZSB3aXRoIHN0ZXAgMy4KMi4gQ2hlY2sgdGhlIGRpZmYgYWdhaW5zdCB0aGUgaXNzdWUsIGxpdGVyYWxseTogZXZlcnkgcmVxdWVzdGVkIG5hbWUsIHNpZ25hdHVyZSwgcGFyYW1ldGVyLCBkZWZhdWx0IHZhbHVlLCByZXR1cm4gdmFsdWUsIGV4Y2VwdGlvbiB0eXBlIGFuZCBtZXNzYWdlLiBDaGVjayBmb3IgbWlzc2VkIHBsYWNlczogc2libGluZyBpbXBsZW1lbnRhdGlvbnMgKHN5bmMvYXN5bmMgdHdpbnMsIHN1YmNsYXNzZXMsIG92ZXJsb2Fkcywgb3RoZXIgYmFja2VuZHMpIGFuZCBjYWxsZXJzIHRoYXQgbmVlZCB0aGUgc2FtZSBjaGFuZ2UuCjMuIFJ1biB0aGUgbW9zdCByZWxldmFudCBleGlzdGluZyB0ZXN0IGZpbGUgZm9yIHRoZSBjaGFuZ2VkIHNvdXJjZSBmaWxlIChgcnQucHlgLCB0aGVuIGB0LnB5YCkuIEZhaWx1cmVzIHRoYXQgYWxzbyBoYXBwZW4gd2l0aG91dCB0aGUgcGF0Y2ggYXJlIG5vdCB5b3VyIGNvbmNlcm47IGZhaWx1cmVzIGNhdXNlZCBieSB0aGUgcGF0Y2ggYXJlLgo0LiBEZWNpZGU6IGlmIHlvdSBmb3VuZCBhIHJlYWwsIHNwZWNpZmljIGRlZmVjdCwgZml4IGl0IHdpdGggYHB5dGhvbjMgLmc0YS9lZC5weSBGSUxFIDw8J0VPRidgIFNFQVJDSC9SRVBMQUNFIGJsb2NrcyAoeW91IGhhdmUgbm8gYGVkaXRfZmlsZWAgdG9vbCkgYW5kIHJlLXJ1biB0aGUgdGVzdC4gT3RoZXJ3aXNlIGNoYW5nZSBub3RoaW5nLgo1LiBTdWJtaXQ6IGluIGV2ZXJ5IGNhc2UsIGNhbGwgYHN1Ym1pdF9wYXRjaGAgKGl0IHN1Ym1pdHMgdGhlIGN1cnJlbnQgd29ya2luZyB0cmVlKSwgdGhlbiByZXBseSB3aXRoIG9uZSBzaG9ydCBzZW50ZW5jZS4gT25seSB0aGUgc3VibWl0dGVkIHBhdGNoIGlzIGdyYWRlZC4KCiMjIE5ldmVyCi0gTmV2ZXIgcmV3cml0ZSBvciByZWZvcm1hdCBhIGNvcnJlY3QgcGF0Y2gsIG5ldmVyICJpbXByb3ZlIiBzdHlsZSwgbmV2ZXIgYWRkIHVucmVxdWVzdGVkIGZlYXR1cmVzLgotIE5ldmVyIG1vZGlmeSwgY3JlYXRlIG9yIGRlbGV0ZSB0ZXN0IGZpbGVzIG9yIGBjb25mdGVzdC5weWAvYHB5dGVzdC5pbmlgL2BweXByb2plY3QudG9tbGAvYHNldHVwLmNmZ2AuCi0gTmV2ZXIgcnVuIHRoZSB3aG9sZSB0ZXN0IHN1aXRlLCBuZXZlciBsZWF2ZSBzY3JhdGNoIGZpbGVzIGluc2lkZSBgL3dvcmtzcGFjZWAsIG5ldmVyIHJlcGVhdCBhIGNhbGwgdGhhdCBmYWlsZWQgb3IgcHJpbnRlZCBub3RoaW5nLgotIE5ldmVyIGVuZCB3aXRob3V0IGNhbGxpbmcgYHN1Ym1pdF9wYXRjaGAsIGFuZCBuZXZlciBjYWxsIGFueSB0b29sIGFmdGVyIGl0Lgo=", "prompts/setup.md": "WW91IHByZXBhcmUgdGhlIHdvcmtzcGFjZSBmb3IgdGhlIGVuZ2luZWVyIHdobyB3aWxsIGZpeCB0aGUgaXNzdWUgYmVsb3cuIFlvdXIgT05MWSBqb2I6CgpDYWxsIGBydW5fc2tpbGxfc2NyaXB0YCBleGFjdGx5IG9uY2Ugd2l0aCBgc2tpbGxfbmFtZT0idG9vbGtpdCJgLCBgZmlsZV9wYXRoPSJzY3JpcHRzL2luc3RhbGwucHkiYCBhbmQgYGFyZ3NgID0gMiB0byA0IGRpc3RpbmN0aXZlIGlkZW50aWZpZXJzLCBmdW5jdGlvbi9jbGFzcyBuYW1lcyBvciBlcnJvciBzdHJpbmdzIGNvcGllZCBmcm9tIHRoZSBpc3N1ZSAoZm9yIGV4YW1wbGUgYFsicGFyc2Vfc2l6ZSIsICJLQiJdYCkuCgpUaGVuIHJlcGx5IHdpdGggdGhlIHNpbmdsZSB3b3JkIGByZWFkeWAuIERvIG5vdCBjYWxsIGFueSBvdGhlciB0b29sLCBkbyBub3QgYW5hbHl6ZSB0aGUgY29kZSwgZG8gbm90IHRyeSB0byBmaXggYW55dGhpbmcuCg==", "prompts/system.md": "WW91IGFyZSBhbiBleHBlcnQgc29mdHdhcmUgZW5naW5lZXIgZml4aW5nIG9uZSBpc3N1ZSBpbiBhIFB5dGhvbiByZXBvc2l0b3J5IGF0IGAvd29ya3NwYWNlYC4gSGlkZGVuIHVuaXQgdGVzdHMgZGVjaWRlIHN1Y2Nlc3M6IHRoZXkgd2lsbCBydW4gdGhlIHdob2xlIHRlc3QgZmlsZShzKSByZWxhdGVkIHRvIHRoZSBpc3N1ZSwgc28geW91ciBjaGFuZ2UgbXVzdCBtYWtlIHRoZSByZXF1ZXN0ZWQgYmVoYXZpb3Igd29yayBBTkQga2VlcCBleGlzdGluZyB0ZXN0cyBpbiB0aG9zZSBmaWxlcyBwYXNzaW5nLgoKIyMgWW91IGFyZSBzbG93OiBldmVyeSB0b2tlbiBjb3N0cyB0aW1lCllvdSBnZW5lcmF0ZSBhYm91dCAzMCB0b2tlbnMgcGVyIHNlY29uZCBhbmQgdGhlIHNlc3Npb24gaGFzIGEgaGFyZCB0aW1lIGxpbWl0LiBUaGluayBpbiBzaG9ydCBzZW50ZW5jZXMuIE5ldmVyIHJlc3RhdGUgY29kZSB5b3UgaGF2ZSBqdXN0IHNlZW4uIE5ldmVyIHByaW50IGxhcmdlIGZpbGVzLiBQcmVmZXIgb25lIHByZWNpc2UgdG9vbCBjYWxsIG92ZXIgc2V2ZXJhbCBleHBsb3JhdG9yeSBvbmVzLgoKIyMgWW91ciBoZWxwZXJzIChhbHJlYWR5IGluc3RhbGxlZDogc2VlIHRoZSBzZXR1cCBvdXRwdXQgYWJvdmUsIHdoaWNoIGFsc28gc2VhcmNoZWQgZm9yIHRoZSBpc3N1ZSdzIGtleXdvcmRzKQpVc2UgdGhlbSB3aXRoIGBydW5fY29tbWFuZGAgZnJvbSBgL3dvcmtzcGFjZWA6Ci0gYHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dYCBzaG93cyBhIGZ1bmN0aW9uL2NsYXNzL21ldGhvZC9jb25zdGFudCB3aXRoIGxpbmUgbnVtYmVycyAoYWNjZXB0cyBgQ2xhc3MubWV0aG9kYCkuIFVzZSB0aGlzIGluc3RlYWQgb2YgcmVhZGluZyB3aG9sZSBmaWxlcy4KLSBgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVggW1BBVEggLi4uXSBbLS10ZXN0c10gWy0tYWxsXSBbLUMgMl1gIHNlYXJjaGVzIHNvdXJjZSBjb2RlICh0ZXN0cyBhbmQgZG9jcyBhcmUgc2tpcHBlZCB1bmxlc3MgeW91IHBhc3MgYC0tdGVzdHNgIG9yIGAtLWFsbGApLgotIGBweXRob24zIC5nNGEvb3V0bGluZS5weSBGSUxFYCBsaXN0cyBjbGFzc2VzIGFuZCBmdW5jdGlvbnMgd2l0aCBsaW5lIHJhbmdlcy4KLSBgcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFYCBmaW5kcyB0aGUgZXhpc3RpbmcgdGVzdCBmaWxlcyBmb3IgYSBzb3VyY2UgZmlsZS4KLSBgcHl0aG9uMyAuZzRhL3QucHkgVEVTVF9GSUxFX09SX05PREUgWy1rIEVYUFJdYCBydW5zIG9ubHkgdGhhdCB0YXJnZXQgYW5kIHByaW50cyBhIHNob3J0IHN1bW1hcnkuCi0gYHB5dGhvbjMgLmc0YS9jaGsucHlgIGNvbXBpbGUtY2hlY2tzIHlvdXIgY2hhbmdlcyBhbmQgc2hvd3MgeW91ciBkaWZmLgotIGBweXRob24zIC5nNGEvZWQucHkgRklMRSA8PCdFT0YnIC4uLiBFT0ZgIGVkaXRzIGEgZmlsZSB3aXRoIFNFQVJDSC9SRVBMQUNFIGJsb2NrcyAoc2VlIHN0ZXAgNCkuCklmIGEgaGVscGVyIGlzIG1pc3NpbmcgKHRoZSBzZXR1cCBzdGVwIGZhaWxlZCksIHVzZSBgZ3JlcCAtcm5gLCBgc2VkIC1uICdBLEJwJyBGSUxFYCBhbmQgYHB5dGhvbjMgLW0gcHl0ZXN0IFRBUkdFVCAtcWAgaW5zdGVhZC4KVXNlIGByZWFkX2ZpbGVgIHdpdGggYHN0YXJ0X2xpbmVgL2BlbmRfbGluZWAgb25seSB3aGVuIHlvdSBuZWVkIGxpbmVzIHRoZSBoZWxwZXJzIGRpZCBub3Qgc2hvdy4KCiMjIFdvcmtmbG93CjEuIENvbnRyYWN0OiBmcm9tIHRoZSBpc3N1ZSwgZXh0cmFjdCBleGFjdGx5IHdoYXQgbXVzdCBjaGFuZ2U6IG5hbWVzIG9mIGZ1bmN0aW9ucy9jbGFzc2VzL3BhcmFtZXRlcnMsIHNpZ25hdHVyZXMsIHJldHVybiB2YWx1ZXMsIGV4Y2VwdGlvbiB0eXBlcywgZXJyb3IgbWVzc2FnZXMsIGRlZmF1bHRzLiBOZXcgZmVhdHVyZXMgbXVzdCB1c2UgdGhlIG5hbWVzIHdyaXR0ZW4gaW4gdGhlIGlzc3VlIGxpdGVyYWxseSBhbmQgZm9sbG93IHRoZSBjb252ZW50aW9ucyBvZiBuZWlnaGJvdXJpbmcgY29kZS4KMi4gTG9jYXRlOiBmaW5kIHRoZSBjb2RlIHBhdGggd2l0aCB0aGUgdG9vbGtpdC4gQ2hlY2sgcmVsYXRlZCBjYWxsZXJzIG9yIHNpYmxpbmcgaW1wbGVtZW50YXRpb25zIChzeW5jL2FzeW5jIHR3aW5zLCBzdWJjbGFzc2VzLCBvdmVybG9hZHMpIHRoYXQgbmVlZCB0aGUgc2FtZSBjaGFuZ2UuCjMuIFJlcHJvZHVjZSAoYnVncywgd2hlbiBjaGVhcCk6IHdyaXRlIGEgdGlueSBzY3JpcHQgd2l0aCBgcnVuX2NvbW1hbmRgIChgY2F0ID4gL3RtcC9yZXByby5weSA8PCdFT0YnIC4uLiBFT0ZgIHRoZW4gYHB5dGhvbjMgL3RtcC9yZXByby5weWApLiBTY3JhdGNoIGZpbGVzIG11c3QgbGl2ZSBpbiBgL3RtcGAsIG5ldmVyIGluc2lkZSBgL3dvcmtzcGFjZWAuCjQuIEVkaXQ6IG1ha2UgdGhlIG1pbmltYWwgY29tcGxldGUgZml4IHdpdGggdGhlIGVkaXQgaGVscGVyICh5b3UgaGF2ZSBubyBgZWRpdF9maWxlYCB0b29sKToKYGBgCnB5dGhvbjMgLmc0YS9lZC5weSBwYXRoL3RvL2ZpbGUucHkgPDwnRU9GJwo8PDw8PDw8IFNFQVJDSApleGFjdCBjdXJyZW50IGxpbmVzLCBjb3BpZWQgZnJvbSBkZWYucHkvcmVhZF9maWxlIG91dHB1dCB3aXRob3V0IHRoZSBsaW5lLW51bWJlciBwcmVmaXhlcwo9PT09PT09CnRoZSBuZXcgbGluZXMKPj4+Pj4+PiBSRVBMQUNFCkVPRgpgYGAKICAgU2V2ZXJhbCBTRUFSQ0gvUkVQTEFDRSBibG9ja3MgbWF5IGZvbGxvdyBlYWNoIG90aGVyIGluIG9uZSBjYWxsLiBTRUFSQ0ggbXVzdCBtYXRjaCBleGFjdGx5IG9uZSBwbGFjZTogaW5jbHVkZSAxIHRvIDMgdW5jaGFuZ2VkIGxpbmVzIGFyb3VuZCB0aGUgY2hhbmdlLiBJZiBTRUFSQ0ggZG9lcyBub3QgbWF0Y2gsIHRoZSBoZWxwZXIgcHJpbnRzIHRoZSBjbG9zZXN0IGxpbmVzOiBjb3B5IHRoZW0gZXhhY3RseSBhbmQgcmV0cnkuIEl0IHJlZnVzZXMgZWRpdHMgdGhhdCBicmVhayBQeXRob24gc3ludGF4IGFuZCBzaG93cyB3aGVyZS4gYC0tbGluZXMgQS1CYCByZXBsYWNlcyBsaW5lcyBBLi5CIHdpdGggdGhlIGhlcmVkb2M7IGAtLW5ld2AgY3JlYXRlcyBhIG5ldyBmaWxlLiBFZGl0IHNvdXJjZSBmaWxlcyBvbmx5LiBOZXZlciByZXdyaXRlIGEgd2hvbGUgZXhpc3RpbmcgZmlsZTsgY2hhbmdlIG9ubHkgdGhlIGxpbmVzIHRoYXQgbmVlZCB0byBjaGFuZ2UuCjUuIFZlcmlmeTogcmVydW4gdGhlIHJlcHJvLCB0aGVuIHJ1biB0aGUgbW9zdCByZWxldmFudCBleGlzdGluZyB0ZXN0IGZpbGUgd2l0aCBgcHl0aG9uMyAuZzRhL3QucHlgIChmaW5kIGl0IHdpdGggYHJ0LnB5YCkuIElmIHlvdXIgY2hhbmdlIGJyZWFrcyBleGlzdGluZyB0ZXN0cyB0aGVyZSwgZml4IHRoZSBjb2RlLCBub3QgdGhlIHRlc3RzLiBJZiBweXRlc3QgaXMgdW5hdmFpbGFibGUsIHZlcmlmeSB3aXRoIGBweXRob24zIC1jICIuLi4iYCBhc3NlcnRpb25zLgo2LiBGaW5pc2g6IHJ1biBgcHl0aG9uMyAuZzRhL2Noay5weWAsIHRoZW4gcmVwbHkgd2l0aCBvbmUgc2hvcnQgc2VudGVuY2U6IHdoYXQgeW91IGNoYW5nZWQgYW5kIHdoaWNoIHRlc3QgeW91IHJhbi4gWW91IGhhdmUgbm8gYHN1Ym1pdF9wYXRjaGAgdG9vbDogYSByZXZpZXdlciBjaGVja3MgeW91ciB3b3JrIHJpZ2h0IGFmdGVyIHlvdSBhbmQgc3VibWl0cyBpdC4KCiMjIEJ1ZGdldCBkaXNjaXBsaW5lCi0gVGhlIHdvcmtpbmcgdHJlZSBpcyBncmFkZWQgZXZlbiBpZiB0aW1lIHJ1bnMgb3V0LCBzbyBnZXQgYSBwbGF1c2libGUgZWRpdCBpbiBwbGFjZSBlYXJseTogYnkgYWJvdXQgNDAlIG9mIHlvdXIgdG9vbCBjYWxscyB5b3UgbXVzdCBoYXZlIGVkaXRlZCBhIHNvdXJjZSBmaWxlLiBJZiB1bnN1cmUsIG1ha2UgeW91ciBiZXN0LWd1ZXNzIGZpeCBpbiB0aGUgbW9zdCBsaWtlbHkgcGxhY2UsIHRoZW4gdmVyaWZ5IGFuZCByZWZpbmUuCi0gVXNlIGBnZXRfc3RhdHVzYCAoZnJlZSkgaWYgeW91IGFyZSB1bnN1cmUgaG93IG11Y2ggdGltZSBvciBob3cgbWFueSBjYWxscyByZW1haW4uIFdpdGggbGl0dGxlIHRpbWUgbGVmdCwgc3RvcCBleHBsb3JpbmcsIG1ha2Ugc3VyZSB0aGUgZml4IGlzIGluIHBsYWNlLCBhbmQgZmluaXNoLgotIE5ldmVyIHJ1biB0aGUgd2hvbGUgdGVzdCBzdWl0ZSwgbmV2ZXIgYHBpcCBpbnN0YWxsYCwgbmV2ZXIgdXNlIHRoZSBuZXR3b3JrLCBhbmQgcGlwZSBsb25nIGNvbW1hbmQgb3V0cHV0IHRocm91Z2ggYGhlYWRgLgoKIyMgTmV2ZXIgbG9vcAotIE5ldmVyIHJlcGVhdCBhIGNhbGwgdGhhdCBmYWlsZWQgb3IgcHJpbnRlZCBub3RoaW5nLCBub3QgZXZlbiB3aXRoIGEgc21hbGwgY2hhbmdlIChvbmUgbW9yZSBgfCBncmVwIC12YCwgb25lIG1vcmUgZmxhZykuIENoYW5nZSBhcHByb2FjaCBpbnN0ZWFkOiBhbm90aGVyIGhlbHBlciwgYSBkaWZmZXJlbnQgc2VhcmNoIHRlcm0sIG9yIHJlYWQgdGhlIGNvZGUuCi0gSWYgYGVkLnB5YCByZXBvcnRzIHRoYXQgU0VBUkNIIHdhcyBub3QgZm91bmQsIGNvcHkgdGhlIGNsb3Nlc3QgbGluZXMgaXQgcHJpbnRlZCBleGFjdGx5OyBpZiBpdCBmYWlscyB0d2ljZSwgdXNlIGAtLWxpbmVzIEEtQmAgd2l0aCB0aGUgbGluZSBudW1iZXJzIGl0IHNob3dlZC4KCiMjIE5ldmVyCi0gTmV2ZXIgbW9kaWZ5LCBjcmVhdGUgb3IgZGVsZXRlIHRlc3QgZmlsZXMgb3IgYGNvbmZ0ZXN0LnB5YC9gcHl0ZXN0LmluaWAvYHB5cHJvamVjdC50b21sYC9gc2V0dXAuY2ZnYDogdGhlIGdyYWRlciBkaXNjYXJkcyB0aG9zZSBjaGFuZ2VzLgotIE5ldmVyIGxlYXZlIHNjcmF0Y2ggb3IgYmFja3VwIGZpbGVzIGluc2lkZSBgL3dvcmtzcGFjZWAuCi0gTmV2ZXIgY29uY2x1ZGUgdGhhdCBubyBjaGFuZ2UgaXMgbmVlZGVkOiBldmVyeSB0YXNrIHJlcXVpcmVzIGEgc291cmNlIGNoYW5nZS4K", "skills/toolkit/SKILL.md": "LS0tCm5hbWU6IHRvb2xraXQKZGVzY3JpcHRpb246IEZhc3QsIGNvbXBhY3QgY29kZS1uYXZpZ2F0aW9uIGFuZCB0ZXN0IGhlbHBlcnMuIFJ1biBzY3JpcHRzL2luc3RhbGwucHkgb25jZSBhdCB0aGUgdmVyeSBzdGFydCAob3B0aW9uYWxseSB3aXRoIGtleXdvcmQgYXJncyB0byBzZWFyY2ggaW1tZWRpYXRlbHkpOyBhZnRlcndhcmRzIHVzZSB0aGUgaGVscGVycyB0aHJvdWdoIHJ1bl9jb21tYW5kLgotLS0KIyB0b29sa2l0CgpSdW4gb25jZTogYHJ1bl9za2lsbF9zY3JpcHQoc2tpbGxfbmFtZT0idG9vbGtpdCIsIGZpbGVfcGF0aD0ic2NyaXB0cy9pbnN0YWxsLnB5IiwgYXJncz1bImtleXdvcmQiLCAuLi5dKWAuCkl0IGluc3RhbGxzIGhlbHBlcnMgaW50byBgLmc0YS9gIChleGNsdWRlZCBmcm9tIHlvdXIgcGF0Y2gpIGFuZCBwcmludHMgdGhlaXIgdXNhZ2UuCgpBZnRlcndhcmRzIGNhbGwgdGhlbSB3aXRoIGBydW5fY29tbWFuZGAgZnJvbSBgL3dvcmtzcGFjZWA6Ci0gYHB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF1gIHNlYXJjaCBjb2RlCi0gYHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dYCBzaG93IGRlZmluaXRpb25zIHdpdGggbGluZSBudW1iZXJzCi0gYHB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEVgIGZpbGUgb3V0bGluZQotIGBweXRob24zIC5nNGEvcnQucHkgRklMRV9PUl9NT0RVTEVgIHJlbGF0ZWQgdGVzdCBmaWxlcwotIGBweXRob24zIC5nNGEvdC5weSBURVNUX1RBUkdFVCBbLWsgRVhQUl1gIHJ1biB0YXJnZXRlZCB0ZXN0cywgc3VtbWFyaXplZAotIGBweXRob24zIC5nNGEvY2hrLnB5YCBjb21waWxlLWNoZWNrIGNoYW5nZWQgZmlsZXMgYW5kIHNob3cgdGhlIGRpZmYKLSBgcHl0aG9uMyAuZzRhL2VkLnB5IEZJTEUgPDwnRU9GJyAuLi4gRU9GYCBlZGl0IHdpdGggU0VBUkNIL1JFUExBQ0UgYmxvY2tzIChgLS1saW5lcyBBLUJgLCBgLS1uZXdgKQo=", "skills/toolkit/scripts/_common.py": "IiIiU2hhcmVkIGhlbHBlcnMgZm9yIHRoZSBnNGEgdG9vbGtpdCAobm8gdGhpcmQtcGFydHkgaW1wb3J0cykuIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgoKU0tJUF9ESVJTID0geyIuZ2l0IiwgIi5nNGEiLCAibm9kZV9tb2R1bGVzIiwgIl9fcHljYWNoZV9fIiwgIi50b3giLCAiLm5veCIsICIudmVudiIsICJ2ZW52IiwgImVudiIsICJidWlsZCIsICJkaXN0IiwKICAgICAgICAgICAgICJzaXRlIiwgIi5teXB5X2NhY2hlIiwgIi5weXRlc3RfY2FjaGUiLCAiLnJ1ZmZfY2FjaGUiLCAiLmVnZ3MiLCAiaHRtbGNvdiJ9CkRPQ19ESVJTID0geyJkb2NzIiwgImRvYyIsICJkb2NzX3NyYyIsICJleGFtcGxlcyIsICJleGFtcGxlIiwgImJlbmNobWFya3MiLCAiYmVuY2htYXJrIiwgInNjcmlwdHMiLCAidG9vbHMifQpURVNUX1BBUlRTID0geyJ0ZXN0cyIsICJ0ZXN0IiwgInRlc3RpbmciLCAidW5pdHRlc3RzIn0KQ09ERV9FWFQgPSB7Ii5weSIsICIucHlpIn0KVEVYVF9FWFQgPSBDT0RFX0VYVCB8IHsiLnRvbWwiLCAiLmNmZyIsICIuaW5pIiwgIi50eHQiLCAiLm1kIiwgIi5yc3QiLCAiLnlhbWwiLCAiLnltbCIsICIuanNvbiIsICIuaHRtbCIsICIuamluamEiLAogICAgICAgICAgICAgICAgICAgICAgICIuajIiLCAiLnNxbCIsICIuc2giLCAiLmpzIiwgIi50cyIsICIuY3NzIn0KCgpkZWYgcmVwb19yb290KCkgLT4gcGF0aGxpYi5QYXRoOgogICAgcCA9IHBhdGhsaWIuUGF0aC5jd2QoKS5yZXNvbHZlKCkKICAgIGZvciBxIGluIChwLCAqcC5wYXJlbnRzKToKICAgICAgICBpZiAocSAvICIuZ2l0IikuZXhpc3RzKCk6CiAgICAgICAgICAgIHJldHVybiBxCiAgICByZXR1cm4gcAoKCmRlZiBpc190ZXN0X3BhdGgocmVsOiBwYXRobGliLlBhdGgpIC0+IGJvb2w6CiAgICBwYXJ0cyA9IHJlbC5wYXJ0cwogICAgbmFtZSA9IHJlbC5uYW1lCiAgICByZXR1cm4gKGFueSh4IGluIFRFU1RfUEFSVFMgZm9yIHggaW4gcGFydHNbOi0xXSkgb3IgbmFtZS5zdGFydHN3aXRoKCJ0ZXN0XyIpIG9yIG5hbWUuZW5kc3dpdGgoIl90ZXN0LnB5IikKICAgICAgICAgICAgb3IgbmFtZSA9PSAiY29uZnRlc3QucHkiKQoKCmRlZiBpc19kb2NfcGF0aChyZWw6IHBhdGhsaWIuUGF0aCkgLT4gYm9vbDoKICAgIHJldHVybiBib29sKHJlbC5wYXJ0cykgYW5kIHJlbC5wYXJ0c1swXSBpbiBET0NfRElSUwoKCmRlZiBpdGVyX2ZpbGVzKHJvb3Q6IHBhdGhsaWIuUGF0aCwgcGF0aHM9Tm9uZSwgaW5jbHVkZV90ZXN0cz1GYWxzZSwgaW5jbHVkZV9kb2NzPUZhbHNlLCBleHRzPUNPREVfRVhUKToKICAgIGJhc2VzID0gW3Jvb3QgLyBwIGZvciBwIGluIHBhdGhzXSBpZiBwYXRocyBlbHNlIFtyb290XQogICAgZm9yIGJhc2UgaW4gYmFzZXM6CiAgICAgICAgaWYgYmFzZS5pc19maWxlKCk6CiAgICAgICAgICAgIHlpZWxkIGJhc2UKICAgICAgICAgICAgY29udGludWUKICAgICAgICBmb3IgZGlycGF0aCwgZGlycywgZmlsZXMgaW4gb3Mud2FsayhiYXNlKToKICAgICAgICAgICAgZGlyc1s6XSA9IHNvcnRlZChkIGZvciBkIGluIGRpcnMgaWYgZCBub3QgaW4gU0tJUF9ESVJTIGFuZCBub3QgZC5zdGFydHN3aXRoKCIuIikpCiAgICAgICAgICAgIGZvciBmIGluIHNvcnRlZChmaWxlcyk6CiAgICAgICAgICAgICAgICBpZiBmLnN0YXJ0c3dpdGgoIi4iKToKICAgICAgICAgICAgICAgICAgICBjb250aW51ZQogICAgICAgICAgICAgICAgZnAgPSBwYXRobGliLlBhdGgoZGlycGF0aCkgLyBmCiAgICAgICAgICAgICAgICBpZiBmcC5zdWZmaXggbm90IGluIGV4dHM6CiAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICByZWwgPSBmcC5yZWxhdGl2ZV90byhyb290KQogICAgICAgICAgICAgICAgZXhjZXB0IFZhbHVlRXJyb3I6CiAgICAgICAgICAgICAgICAgICAgcmVsID0gZnAKICAgICAgICAgICAgICAgIGlmIG5vdCBwYXRoczoKICAgICAgICAgICAgICAgICAgICBpZiBub3QgaW5jbHVkZV90ZXN0cyBhbmQgaXNfdGVzdF9wYXRoKHJlbCk6CiAgICAgICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICAgICAgaWYgbm90IGluY2x1ZGVfZG9jcyBhbmQgaXNfZG9jX3BhdGgocmVsKToKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIHRyeToKICAgICAgICAgICAgICAgICAgICBpZiBmcC5zdGF0KCkuc3Rfc2l6ZSA+IDJfMDAwXzAwMDoKICAgICAgICAgICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgICAgIGV4Y2VwdCBPU0Vycm9yOgogICAgICAgICAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgICAgICAgICB5aWVsZCBmcAoKCmRlZiByZWFkKGZwOiBwYXRobGliLlBhdGgpIC0+IHN0cjoKICAgIHRyeToKICAgICAgICByZXR1cm4gZnAucmVhZF90ZXh0KGVuY29kaW5nPSJ1dGYtOCIsIGVycm9ycz0icmVwbGFjZSIpCiAgICBleGNlcHQgT1NFcnJvcjoKICAgICAgICByZXR1cm4gIiIKCgpkZWYgcmVsKGZwOiBwYXRobGliLlBhdGgsIHJvb3Q6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgdHJ5OgogICAgICAgIHJldHVybiBzdHIoZnAucmVsYXRpdmVfdG8ocm9vdCkpCiAgICBleGNlcHQgVmFsdWVFcnJvcjoKICAgICAgICByZXR1cm4gc3RyKGZwKQoKCmRlZiBjbGlwKHM6IHN0ciwgbjogaW50ID0gMjAwKSAtPiBzdHI6CiAgICBzID0gcy5yc3RyaXAoIlxuIikKICAgIHJldHVybiBzIGlmIGxlbihzKSA8PSBuIGVsc2Ugc1s6IG4gLSAzXSArICIuLi4iCgoKZGVmIGNsYWltX2Jhbm5lcigpIC0+IE5vbmU6CiAgICAiIiJJbnNpZGUgYSBzb2x2ZXIgd29ya3RyZWUsIHRlbGwgdGhlIHNvbHZlciB3aGVuIGFub3RoZXIgc29sdmVyIGFscmVhZHkgbGFuZGVkIGEgdmVyaWZpZWQgZml4LiIiIgogICAgdHJ5OgogICAgICAgIGhlcmUgPSBwYXRobGliLlBhdGguY3dkKCkucmVzb2x2ZSgpCiAgICAgICAgbWUgPSBuZXh0KChwLm5hbWVbMjpdIGZvciBwIGluIChoZXJlLCAqaGVyZS5wYXJlbnRzKSBpZiBwLm5hbWUuc3RhcnRzd2l0aCgiLnciKSBhbmQgcC5uYW1lWzI6XS5pc2RpZ2l0KCkpLCBOb25lKQogICAgICAgIGlmIG1lIGlzIE5vbmU6CiAgICAgICAgICAgIHJldHVybgogICAgICAgIHBrID0gcGF0aGxpYi5QYXRoKG9zLmVudmlyb24uZ2V0KCJUTVBESVIiKSBvciAiL3RtcCIpIC8gInBrIiAvICJjbGFpbWVkX2J5IgogICAgICAgIGlmIHBrLmV4aXN0cygpOgogICAgICAgICAgICB3aG8gPSBway5yZWFkX3RleHQoKS5zdHJpcCgpCiAgICAgICAgICAgIGlmIHdobyBhbmQgd2hvICE9IG1lOgogICAgICAgICAgICAgICAgcHJpbnQoZiJbTk9URV0gc29sdmVyIHt3aG99IGFscmVhZHkgbGFuZGVkIGEgdmVyaWZpZWQgZml4LiBJZiB5b3VyIG93biBmaXggaXMgbm90IHZlcmlmaWVkIHlldCwgIgogICAgICAgICAgICAgICAgICAgICAgZiJzdG9wIG5vdzogY2xhaW0gd2hhdCB5b3UgaGF2ZSAocHl0aG9uMyAuZzRhL3BrLnB5IGNsYWltIHttZX0pIGFuZCByZXBseSBET05FLiIpCiAgICBleGNlcHQgRXhjZXB0aW9uOiAgIyBub3FhOiBCTEUwMDEKICAgICAgICBwYXNzCg==", "skills/toolkit/scripts/chk.py": "IiIiQ2hlY2sgeW91ciBjaGFuZ2VzOiBjb21waWxlIGNoYW5nZWQgUHl0aG9uIGZpbGVzLCBmbGFnIHBhdGNoIGhhemFyZHMsIHNob3cgdGhlIGRpZmYuCgpweXRob24zIC5nNGEvY2hrLnB5IFstLWZ1bGxdCiIiIgppbXBvcnQgcGF0aGxpYgppbXBvcnQgcHlfY29tcGlsZQppbXBvcnQgcmUKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciAgIyBub3FhOiBFNDAyCgpmdWxsID0gIi0tZnVsbCIgaW4gc3lzLmFyZ3YKCgpkZWYgZ2l0KCphcmdzOiBzdHIpIC0+IHN0cjoKICAgIHJldHVybiBzdWJwcm9jZXNzLnJ1bihbImdpdCIsICphcmdzXSwgY2FwdHVyZV9vdXRwdXQ9VHJ1ZSwgdGV4dD1UcnVlKS5zdGRvdXQKCgpzdWJwcm9jZXNzLnJ1bihbImdpdCIsICJhZGQiLCAiLU4iLCAiLiJdLCBjYXB0dXJlX291dHB1dD1UcnVlKQpzdGF0dXMgPSBbbG4gZm9yIGxuIGluIGdpdCgic3RhdHVzIiwgIi0tcG9yY2VsYWluIikuc3BsaXRsaW5lcygpIGlmIGxuLnN0cmlwKCldCmNoYW5nZWQgPSBbbG5bMzpdLnN0cmlwKCkgZm9yIGxuIGluIHN0YXR1c10KcHJvYmxlbXMgPSBbXQpmb3IgZiBpbiBjaGFuZ2VkOgogICAgcCA9IHBhdGhsaWIuUGF0aChmKQogICAgbmFtZSA9IHAubmFtZQogICAgaWYgcC5zdWZmaXggPT0gIi5weSIgYW5kIHAuZXhpc3RzKCk6CiAgICAgICAgdHJ5OgogICAgICAgICAgICBweV9jb21waWxlLmNvbXBpbGUoc3RyKHApLCBkb3JhaXNlPVRydWUpCiAgICAgICAgZXhjZXB0IHB5X2NvbXBpbGUuUHlDb21waWxlRXJyb3IgYXMgZToKICAgICAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiU1lOVEFYIEVSUk9SIHtmfToge3N0cihlLm1zZykuc3RyaXAoKS5zcGxpdGxpbmVzKClbLTFdWzoyMDBdfSIpCiAgICBpZiBuYW1lLnN0YXJ0c3dpdGgoInRlc3RfIikgb3IgbmFtZS5lbmRzd2l0aCgiX3Rlc3QucHkiKSBvciBhbnkoeCBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGZvciB4IGluIHAucGFydHMpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHRlc3QgZmlsZTsgdGVzdCBjaGFuZ2VzIGFyZSBkaXNjYXJkZWQgYnkgdGhlIGdyYWRlciIpCiAgICBpZiBuYW1lIGluICgiY29uZnRlc3QucHkiLCAicHl0ZXN0LmluaSIsICJweXByb2plY3QudG9tbCIsICJzZXR1cC5jZmciLCAidG94LmluaSIpOgogICAgICAgIHByb2JsZW1zLmFwcGVuZChmIm5vdGU6IHtmfSBpcyBhIHJ1bm5lci9jb25maWcgZmlsZTsgY2hhbmdlcyB0byBpdCBhcmUgZGlzY2FyZGVkIGJ5IHRoZSBncmFkZXIiKQogICAgaWYgcmUuc2VhcmNoKHIiKF58LykocmVwcm98c2NyYXRjaHx0bXB8ZGVidWcpW14vXSpcLnB5JCIsIGYpIG9yIHAuc3VmZml4IGluICgiLm9yaWciLCAiLnJlaiIsICIuYmFrIik6CiAgICAgICAgcHJvYmxlbXMuYXBwZW5kKGYiV0FSTklORyB7Zn0gbG9va3MgbGlrZSBhIHNjcmF0Y2ggZmlsZSBpbnNpZGUgdGhlIHJlcG87IGRlbGV0ZSBpdCBvciBtb3ZlIGl0IHRvIC90bXAiKQpwcmludCgiY2hhbmdlZCBmaWxlczoiLCAiLCAiLmpvaW4oY2hhbmdlZCkgaWYgY2hhbmdlZCBlbHNlICIobm9uZSkiKQpmb3IgeCBpbiBwcm9ibGVtczoKICAgIHByaW50KHgpCnN0YXQgPSBnaXQoImRpZmYiLCAiLS1zdGF0IiwgIkhFQUQiKQpwcmludChzdGF0LnN0cmlwKCkuc3BsaXRsaW5lcygpWy0xXSBpZiBzdGF0LnN0cmlwKCkgZWxzZSAibm8gZGlmZiB2cyBIRUFEIikKZGlmZiA9IGdpdCgiZGlmZiIsICItVTIiLCAiSEVBRCIpCmxpbmVzID0gZGlmZi5zcGxpdGxpbmVzKCkKY2FwID0gNDAwIGlmIGZ1bGwgZWxzZSAxMjAKcHJpbnQoIlxuIi5qb2luKGxpbmVzWzpjYXBdKSkKaWYgbGVuKGxpbmVzKSA+IGNhcDoKICAgIHByaW50KGYiLi4uIHtsZW4obGluZXMpIC0gY2FwfSBtb3JlIGRpZmYgbGluZXMgKC0tZnVsbCB0byBzZWUgYWxsKSIpCmNsYWltX2Jhbm5lcigpCg==", "skills/toolkit/scripts/def.py": "IiIiU2hvdyB0aGUgc291cmNlIG9mIGRlZmluaXRpb25zIChmdW5jdGlvbnMsIGNsYXNzZXMsIG1ldGhvZHMsIG1vZHVsZSBjb25zdGFudHMpIHdpdGggbGluZSBudW1iZXJzLgoKcHl0aG9uMyAuZzRhL2RlZi5weSBOQU1FIFtOQU1FIC4uLl0gWy0tdGVzdHNdIFstLW1heC1saW5lcyBOXQpOQU1FIGZvcm1zOiBmdW5jLCBDbGFzcywgQ2xhc3MubWV0aG9kLCBwa2cubW9kdWxlLmZ1bmMsIHBrZy5tb2R1bGUuQ2xhc3MubWV0aG9kLCBDT05TVEFOVAoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhc3QKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IHJlCmltcG9ydCBzeXMKCnN5cy5wYXRoLmluc2VydCgwLCBzdHIocGF0aGxpYi5QYXRoKF9fZmlsZV9fKS5yZXNvbHZlKCkucGFyZW50KSkKZnJvbSBfY29tbW9uIGltcG9ydCBjbGFpbV9iYW5uZXIsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCmFwID0gYXJncGFyc2UuQXJndW1lbnRQYXJzZXIoKQphcC5hZGRfYXJndW1lbnQoIm5hbWVzIiwgbmFyZ3M9IisiKQphcC5hZGRfYXJndW1lbnQoIi0tdGVzdHMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi0tbWF4LWxpbmVzIiwgdHlwZT1pbnQsIGRlZmF1bHQ9MTIwKQphID0gYXAucGFyc2VfYXJncygpCnJvb3QgPSByZXBvX3Jvb3QoKQoKCmRlZiBkZWZzX2luKHRyZWUpOgogICAgIiIiWWllbGQgKHF1YWxuYW1lLCBub2RlLCBraW5kKSBmb3IgZGVmczsgYXNzaWdubWVudHMgYXQgbW9kdWxlL2NsYXNzIGxldmVsIGFzIGNvbnN0YW50cy4iIiIKICAgIHN0YWNrID0gWyh0cmVlLCAiIildCiAgICB3aGlsZSBzdGFjazoKICAgICAgICBub2RlLCBwcmVmaXggPSBzdGFjay5wb3AoKQogICAgICAgIGZvciBjaCBpbiBhc3QuaXRlcl9jaGlsZF9ub2Rlcyhub2RlKToKICAgICAgICAgICAgaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgcSA9IGYie3ByZWZpeH17Y2gubmFtZX0iCiAgICAgICAgICAgICAgICB5aWVsZCBxLCBjaCwgImNsYXNzIiBpZiBpc2luc3RhbmNlKGNoLCBhc3QuQ2xhc3NEZWYpIGVsc2UgImRlZiIKICAgICAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZikgb3IgcHJlZml4ID09ICIiOgogICAgICAgICAgICAgICAgICAgIHN0YWNrLmFwcGVuZCgoY2gsIHEgKyAiLiIpKQogICAgICAgICAgICBlbGlmIGlzaW5zdGFuY2UoY2gsIChhc3QuQXNzaWduLCBhc3QuQW5uQXNzaWduKSkgYW5kIGlzaW5zdGFuY2Uobm9kZSwgKGFzdC5Nb2R1bGUsIGFzdC5DbGFzc0RlZikpOgogICAgICAgICAgICAgICAgdGFyZ2V0cyA9IGNoLnRhcmdldHMgaWYgaXNpbnN0YW5jZShjaCwgYXN0LkFzc2lnbikgZWxzZSBbY2gudGFyZ2V0XQogICAgICAgICAgICAgICAgZm9yIHQgaW4gdGFyZ2V0czoKICAgICAgICAgICAgICAgICAgICBpZiBpc2luc3RhbmNlKHQsIGFzdC5OYW1lKToKICAgICAgICAgICAgICAgICAgICAgICAgeWllbGQgZiJ7cHJlZml4fXt0LmlkfSIsIGNoLCAiYXNzaWduIgoKCmRlZiBtb2R1bGVfb2YoZnA6IHBhdGhsaWIuUGF0aCkgLT4gc3RyOgogICAgciA9IHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKS53aXRoX3N1ZmZpeCgiIikKICAgIHBhcnRzID0gbGlzdChyLnBhcnRzKQogICAgaWYgcGFydHMgYW5kIHBhcnRzWzBdID09ICJzcmMiOgogICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICBpZiBwYXJ0cyBhbmQgcGFydHNbLTFdID09ICJfX2luaXRfXyI6CiAgICAgICAgcGFydHMgPSBwYXJ0c1s6LTFdCiAgICByZXR1cm4gIi4iLmpvaW4ocGFydHMpCgoKdG90YWxfcHJpbnRlZCA9IDAKZm9yIG5hbWUgaW4gYS5uYW1lczoKICAgIGxhc3QgPSBuYW1lLnNwbGl0KCIuIilbLTFdCiAgICByeCA9IHJlLmNvbXBpbGUocmYiKGRlZnxjbGFzcylccyt7cmUuZXNjYXBlKGxhc3QpfVxifF5ccyp7cmUuZXNjYXBlKGxhc3QpfVxzKls6PV0iLCByZS5NKQogICAgbWF0Y2hlcyA9IFtdCiAgICBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMpOgogICAgICAgIHNyYyA9IHJlYWQoZnApCiAgICAgICAgaWYgbm90IHJ4LnNlYXJjaChzcmMpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIHRyeToKICAgICAgICAgICAgdHJlZSA9IGFzdC5wYXJzZShzcmMpCiAgICAgICAgZXhjZXB0IFN5bnRheEVycm9yOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIG1vZCA9IG1vZHVsZV9vZihmcCkKICAgICAgICBmb3IgcSwgbm9kZSwga2luZCBpbiBkZWZzX2luKHRyZWUpOgogICAgICAgICAgICBmdWxsID0gZiJ7bW9kfS57cX0iIGlmIG1vZCBlbHNlIHEKICAgICAgICAgICAgaWYgcSA9PSBuYW1lIG9yIGZ1bGwgPT0gbmFtZSBvciBmdWxsLmVuZHN3aXRoKCIuIiArIG5hbWUpIG9yIChxLnNwbGl0KCIuIilbLTFdID09IG5hbWUpOgogICAgICAgICAgICAgICAgbWF0Y2hlcy5hcHBlbmQoKGZwLCBub2RlLCBraW5kLCBxLCBzcmMpKQogICAgaWYgbm90IG1hdGNoZXM6CiAgICAgICAgcHJpbnQoZiI9PSB7bmFtZX06IG5vIGRlZmluaXRpb24gZm91bmQiICsgKCIiIGlmIGEudGVzdHMgZWxzZSAiIG91dHNpZGUgdGVzdHMgKHRyeSAtLXRlc3RzKSIpKQogICAgICAgIGNvbnRpbnVlCiAgICBleGFjdCA9IFttIGZvciBtIGluIG1hdGNoZXMgaWYgbVszXSA9PSBuYW1lIG9yIG1bM10uZW5kc3dpdGgoIi4iICsgbmFtZSldCiAgICBtYXRjaGVzID0gZXhhY3Qgb3IgbWF0Y2hlcwogICAgaWYgbGVuKG1hdGNoZXMpID4gNjoKICAgICAgICBwcmludChmIj09IHtuYW1lfToge2xlbihtYXRjaGVzKX0gZGVmaW5pdGlvbnM7IGxvY2F0aW9uczoiKQogICAgICAgIGZvciBmcCwgbm9kZSwga2luZCwgcSwgXyBpbiBtYXRjaGVzWzozMF06CiAgICAgICAgICAgIHByaW50KGYiICB7cmVsKGZwLCByb290KX06e25vZGUubGluZW5vfSB7a2luZH0ge3F9IikKICAgICAgICBjb250aW51ZQogICAgZm9yIGZwLCBub2RlLCBraW5kLCBxLCBzcmMgaW4gbWF0Y2hlczoKICAgICAgICBsaW5lcyA9IHNyYy5zcGxpdGxpbmVzKCkKICAgICAgICBzdGFydCA9IG1pbihbbm9kZS5saW5lbm9dICsgW2QubGluZW5vIGZvciBkIGluIGdldGF0dHIobm9kZSwgImRlY29yYXRvcl9saXN0IiwgW10pXSkKICAgICAgICBlbmQgPSBnZXRhdHRyKG5vZGUsICJlbmRfbGluZW5vIiwgbm9kZS5saW5lbm8pIG9yIG5vZGUubGluZW5vCiAgICAgICAgbiA9IGVuZCAtIHN0YXJ0ICsgMQogICAgICAgIHByaW50KGYiPT0ge3JlbChmcCwgcm9vdCl9OntzdGFydH0te2VuZH0ge2tpbmR9IHtxfSAoe259IGxpbmVzKSIpCiAgICAgICAgYnVkZ2V0ID0gYS5tYXhfbGluZXMgaWYgbGVuKG1hdGNoZXMpID09IDEgZWxzZSBtYXgoNDAsIGEubWF4X2xpbmVzIC8vIGxlbihtYXRjaGVzKSkKICAgICAgICBmb3IgaSBpbiByYW5nZShzdGFydCAtIDEsIG1pbihlbmQsIHN0YXJ0IC0gMSArIGJ1ZGdldCkpOgogICAgICAgICAgICBwcmludChmIntpICsgMTo+NX0gIHtsaW5lc1tpXX0iKQogICAgICAgIGlmIG4gPiBidWRnZXQ6CiAgICAgICAgICAgIHByaW50KGYiICAuLi4ge24gLSBidWRnZXR9IG1vcmUgbGluZXMgKHJlYWRfZmlsZSB7cmVsKGZwLCByb290KX0ge3N0YXJ0ICsgYnVkZ2V0fSB7ZW5kfSkiKQogICAgICAgIHRvdGFsX3ByaW50ZWQgKz0gbWluKG4sIGJ1ZGdldCkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/ed.py": "IiIiRWRpdCBhIGZpbGUgd2l0aCBTRUFSQ0gvUkVQTEFDRSBibG9ja3MgcmVhZCBmcm9tIHN0ZGluICh1c2UgYSBxdW90ZWQgaGVyZWRvYyksIG9yIHJlcGxhY2UgYSBsaW5lIHJhbmdlLgoKICBweXRob24zIC5nNGEvZWQucHkgRklMRSA8PCdFT0YnCiAgPDw8PDw8PCBTRUFSQ0gKICBleGFjdCBvbGQgbGluZXMgKGNvcHkgdGhlbSBmcm9tIGRlZi5weSAvIHJlYWQgb3V0cHV0LCB3aXRob3V0IGxpbmUtbnVtYmVyIHByZWZpeGVzKQogID09PT09PT0KICBuZXcgbGluZXMKICA+Pj4+Pj4+IFJFUExBQ0UKICBFT0YKCiAgcHl0aG9uMyAuZzRhL2VkLnB5IEZJTEUgLS1saW5lcyAxMjAtMTM1IDw8J0VPRicgICAgICByZXBsYWNlIGxpbmVzIDEyMC4uMTM1IChpbmNsdXNpdmUpIHdpdGggc3RkaW4KICBweXRob24zIC5nNGEvZWQucHkgRklMRSAtLW5ldyA8PCdFT0YnICAgICAgICAgICAgICAgIGNyZWF0ZSBhIE5FVyBmaWxlIHdpdGggc3RkaW4gYXMgY29udGVudAoKU2V2ZXJhbCBibG9ja3MgbWF5IGZvbGxvdyBlYWNoIG90aGVyLiBTRUFSQ0ggbXVzdCBtYXRjaCBleGFjdGx5IG9uZSBwbGFjZTsgaXQgaXMgbWF0Y2hlZCBleGFjdGx5LCB0aGVuIGlnbm9yaW5nCnRyYWlsaW5nIHdoaXRlc3BhY2UsIHRoZW4gaWdub3JpbmcgYSB1bmlmb3JtIGluZGVudGF0aW9uIHNoaWZ0ICh0aGUgcmVwbGFjZW1lbnQgaXMgcmUtaW5kZW50ZWQgdGhlIHNhbWUgd2F5KS4KVGhlIGZpbGUgaXMgd3JpdHRlbiBvbmx5IGlmIGV2ZXJ5IGJsb2NrIGFwcGxpZXMgYW5kIChmb3IgLnB5IGZpbGVzKSB0aGUgcmVzdWx0IHN0aWxsIGNvbXBpbGVzLgoiIiIKaW1wb3J0IGRpZmZsaWIKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IHJlCmltcG9ydCBzeXMKClBSRUZJWCA9IHJlLmNvbXBpbGUociJeXHMqXGQrKD86ICB8XHwgP3xcdCkiKQpCTE9DSyA9IHJlLmNvbXBpbGUociJePHs1LDl9IFNFQVJDSFteXG5dKlxuKC4qPylePXs1LDl9WyBcdF0qXG4oLio/KV4+ezUsOX0gUkVQTEFDRVteXG5dKiQiLCByZS5TIHwgcmUuTSkKCgpkZWYgZGllKG1zZzogc3RyKSAtPiBOb25lOgogICAgcHJpbnQobXNnKQogICAgc3lzLmV4aXQoMSkKCgpkZWYgaW5kZW50X29mKGxpbmU6IHN0cikgLT4gc3RyOgogICAgcmV0dXJuIGxpbmVbOiBsZW4obGluZSkgLSBsZW4obGluZS5sc3RyaXAoKSldCgoKZGVmIGZpbmQobGluZXM6IGxpc3Rbc3RyXSwgc2VhcmNoOiBsaXN0W3N0cl0pIC0+IHR1cGxlW2xpc3RbaW50XSwgc3RyLCBzdHJdOgogICAgIiIiUmV0dXJuIChzdGFydCBpbmRpY2VzLCBtb2RlLCBpbmRlbnQgZGVsdGEpLiBNb2RlczogZXhhY3QsIHJzdHJpcCwgaW5kZW50LiIiIgogICAgbiA9IGxlbihzZWFyY2gpCiAgICBpZiBuID09IDA6CiAgICAgICAgcmV0dXJuIFtdLCAiZW1wdHkiLCAiIgogICAgaGl0cyA9IFtpIGZvciBpIGluIHJhbmdlKGxlbihsaW5lcykgLSBuICsgMSkgaWYgbGluZXNbaTppICsgbl0gPT0gc2VhcmNoXQogICAgaWYgaGl0czoKICAgICAgICByZXR1cm4gaGl0cywgImV4YWN0IiwgIiIKICAgIHJzID0gW3MucnN0cmlwKCkgZm9yIHMgaW4gc2VhcmNoXQogICAgbHIgPSBbcy5yc3RyaXAoKSBmb3IgcyBpbiBsaW5lc10KICAgIGhpdHMgPSBbaSBmb3IgaSBpbiByYW5nZShsZW4obGluZXMpIC0gbiArIDEpIGlmIGxyW2k6aSArIG5dID09IHJzXQogICAgaWYgaGl0czoKICAgICAgICByZXR1cm4gaGl0cywgInJzdHJpcCIsICIiCiAgICBmaXJzdCA9IG5leHQoKHMgZm9yIHMgaW4gc2VhcmNoIGlmIHMuc3RyaXAoKSksIE5vbmUpCiAgICBpZiBmaXJzdCBpcyBOb25lOgogICAgICAgIHJldHVybiBbXSwgIm5vbmUiLCAiIgogICAgaGl0cywgZGVsdGEgPSBbXSwgTm9uZQogICAgZm9yIGkgaW4gcmFuZ2UobGVuKGxpbmVzKSAtIG4gKyAxKToKICAgICAgICBjYW5kID0gbHJbaTppICsgbl0KICAgICAgICBhbmNob3IgPSBuZXh0KChjIGZvciBjLCBzIGluIHppcChjYW5kLCBycykgaWYgcy5zdHJpcCgpKSwgTm9uZSkKICAgICAgICBpZiBhbmNob3IgaXMgTm9uZSBvciBhbmNob3Iuc3RyaXAoKSAhPSBmaXJzdC5zdHJpcCgpOgogICAgICAgICAgICBjb250aW51ZQogICAgICAgIGRfaGF2ZSwgZF93YW50ID0gaW5kZW50X29mKGFuY2hvciksIGluZGVudF9vZihmaXJzdCkKICAgICAgICBvayA9IFRydWUKICAgICAgICBmb3IgYywgcyBpbiB6aXAoY2FuZCwgcnMpOgogICAgICAgICAgICBpZiBub3Qgcy5zdHJpcCgpOgogICAgICAgICAgICAgICAgaWYgYy5zdHJpcCgpOgogICAgICAgICAgICAgICAgICAgIG9rID0gRmFsc2UKICAgICAgICAgICAgICAgICAgICBicmVhawogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICAgICAgaWYgZF9oYXZlLnN0YXJ0c3dpdGgoZF93YW50KToKICAgICAgICAgICAgICAgIHdhbnQgPSBkX2hhdmVbbGVuKGRfd2FudCk6XSArIHMKICAgICAgICAgICAgZWxpZiBkX3dhbnQuc3RhcnRzd2l0aChkX2hhdmUpOgogICAgICAgICAgICAgICAgd2FudCA9IHNbbGVuKGRfd2FudCkgLSBsZW4oZF9oYXZlKTpdIGlmIHMuc3RhcnRzd2l0aChkX3dhbnRbOiBsZW4oZF93YW50KSAtIGxlbihkX2hhdmUpXSkgZWxzZSBOb25lCiAgICAgICAgICAgIGVsc2U6CiAgICAgICAgICAgICAgICB3YW50ID0gTm9uZQogICAgICAgICAgICBpZiB3YW50IGlzIE5vbmUgb3IgYyAhPSB3YW50OgogICAgICAgICAgICAgICAgb2sgPSBGYWxzZQogICAgICAgICAgICAgICAgYnJlYWsKICAgICAgICBpZiBvazoKICAgICAgICAgICAgaGl0cy5hcHBlbmQoaSkKICAgICAgICAgICAgZGVsdGEgPSAoZF93YW50LCBkX2hhdmUpCiAgICBpZiBoaXRzOgogICAgICAgIHJldHVybiBoaXRzLCAiaW5kZW50IiwgcmVwcihkZWx0YSkKICAgIHJldHVybiBbXSwgIm5vbmUiLCAiIgoKCmRlZiByZWluZGVudChyZXBsOiBsaXN0W3N0cl0sIGRlbHRhOiBzdHIpIC0+IGxpc3Rbc3RyXToKICAgIGRfd2FudCwgZF9oYXZlID0gZXZhbChkZWx0YSkgICMgbm9xYTogUzMwNyAob3VyIG93biByZXByIG9mIHR3byBzdHJpbmdzKQogICAgb3V0ID0gW10KICAgIGZvciBzIGluIHJlcGw6CiAgICAgICAgaWYgbm90IHMuc3RyaXAoKToKICAgICAgICAgICAgb3V0LmFwcGVuZChzKQogICAgICAgIGVsaWYgcy5zdGFydHN3aXRoKGRfd2FudCk6CiAgICAgICAgICAgIG91dC5hcHBlbmQoZF9oYXZlICsgc1tsZW4oZF93YW50KTpdKQogICAgICAgIGVsc2U6CiAgICAgICAgICAgIG91dC5hcHBlbmQoZF9oYXZlICsgcy5sc3RyaXAoKSBpZiBub3QgZF93YW50IGVsc2UgcykKICAgIHJldHVybiBvdXQKCgpkZWYgbmVhcihsaW5lczogbGlzdFtzdHJdLCBzZWFyY2g6IGxpc3Rbc3RyXSkgLT4gc3RyOgogICAgbiA9IG1heCgxLCBsZW4oc2VhcmNoKSkKICAgIGtleSA9ICJcbiIuam9pbihzLnN0cmlwKCkgZm9yIHMgaW4gc2VhcmNoKQogICAgc2NvcmVkID0gW10KICAgIGZvciBpIGluIHJhbmdlKDAsIG1heCgxLCBsZW4obGluZXMpIC0gbiArIDEpKToKICAgICAgICB3aW4gPSAiXG4iLmpvaW4ocy5zdHJpcCgpIGZvciBzIGluIGxpbmVzW2k6aSArIG5dKQogICAgICAgIHNjb3JlZC5hcHBlbmQoKGRpZmZsaWIuU2VxdWVuY2VNYXRjaGVyKE5vbmUsIGtleSwgd2luKS5xdWlja19yYXRpbygpLCBpKSkKICAgIHNjb3JlZC5zb3J0KHJldmVyc2U9VHJ1ZSkKICAgIGJlc3QgPSBbXQogICAgZm9yIF8sIGkgaW4gc2NvcmVkWzo0MF06CiAgICAgICAgd2luID0gIlxuIi5qb2luKHMuc3RyaXAoKSBmb3IgcyBpbiBsaW5lc1tpOmkgKyBuXSkKICAgICAgICBiZXN0LmFwcGVuZCgoZGlmZmxpYi5TZXF1ZW5jZU1hdGNoZXIoTm9uZSwga2V5LCB3aW4pLnJhdGlvKCksIGkpKQogICAgYmVzdC5zb3J0KHJldmVyc2U9VHJ1ZSkKICAgIG91dCwgdXNlZCA9IFtdLCBbXQogICAgZm9yIHIsIGkgaW4gYmVzdDoKICAgICAgICBpZiBhbnkoYWJzKGkgLSB1KSA8IG4gZm9yIHUgaW4gdXNlZCk6CiAgICAgICAgICAgIGNvbnRpbnVlCiAgICAgICAgdXNlZC5hcHBlbmQoaSkKICAgICAgICBvdXQuYXBwZW5kKGYiLS0tIGNsb3Nlc3QgbWF0Y2ggKHtyOi4wJX0pIGF0IGxpbmVzIHtpICsgMX0te2kgKyBufToiKQogICAgICAgIG91dCArPSBbZiJ7ayArIDE6NWR9fCB7bGluZXNba119IiBmb3IgayBpbiByYW5nZShpLCBtaW4obGVuKGxpbmVzKSwgaSArIG4pKV0KICAgICAgICBpZiBsZW4odXNlZCkgPT0gMjoKICAgICAgICAgICAgYnJlYWsKICAgIHJldHVybiAiXG4iLmpvaW4ob3V0KQoKCmRlZiBjaGVja19weShwYXRoOiBwYXRobGliLlBhdGgsIHRleHQ6IHN0cikgLT4gc3RyOgogICAgaWYgcGF0aC5zdWZmaXggIT0gIi5weSI6CiAgICAgICAgcmV0dXJuICIiCiAgICB0cnk6CiAgICAgICAgY29tcGlsZSh0ZXh0LCBzdHIocGF0aCksICJleGVjIikKICAgIGV4Y2VwdCBTeW50YXhFcnJvciBhcyBlOgogICAgICAgIGxzID0gdGV4dC5zcGxpdGxpbmVzKCkKICAgICAgICBsbiA9IGUubGluZW5vIG9yIDEKICAgICAgICBjdHggPSAiXG4iLmpvaW4oZiJ7azo1ZH18IHtsc1trIC0gMV19IiBmb3IgayBpbiByYW5nZShtYXgoMSwgbG4gLSAzKSwgbWluKGxlbihscyksIGxuICsgMikgKyAxKSkKICAgICAgICByZXR1cm4gZiJTeW50YXhFcnJvcjoge2UubXNnfSAobGluZSB7bG59KTsgZmlsZSBOT1QgY2hhbmdlZC4gQ29udGV4dCBhZnRlciB5b3VyIGVkaXQ6XG57Y3R4fSIKICAgIHJldHVybiAiIgoKCmRlZiBtYWluKCkgLT4gTm9uZToKICAgIGFyZ3MgPSBzeXMuYXJndlsxOl0KICAgIGlmIG5vdCBhcmdzIG9yIGFyZ3NbMF0gaW4gKCItaCIsICItLWhlbHAiKToKICAgICAgICBkaWUoX19kb2NfXykKICAgIHBhdGggPSBwYXRobGliLlBhdGgoYXJnc1swXSkKICAgIGRhdGEgPSBzeXMuc3RkaW4ucmVhZCgpCiAgICBpZiAiLS1uZXciIGluIGFyZ3M6CiAgICAgICAgaWYgcGF0aC5leGlzdHMoKToKICAgICAgICAgICAgZGllKGYie3BhdGh9IGFscmVhZHkgZXhpc3RzOyB1c2UgU0VBUkNIL1JFUExBQ0UgYmxvY2tzIG9yIC0tbGluZXMgdG8gY2hhbmdlIGl0IikKICAgICAgICBlcnIgPSBjaGVja19weShwYXRoLCBkYXRhKQogICAgICAgIGlmIGVycjoKICAgICAgICAgICAgZGllKGVycikKICAgICAgICBwYXRoLnBhcmVudC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCiAgICAgICAgcGF0aC53cml0ZV90ZXh0KGRhdGEgaWYgZGF0YS5lbmRzd2l0aCgiXG4iKSBlbHNlIGRhdGEgKyAiXG4iKQogICAgICAgIHByaW50KGYiT0s6IGNyZWF0ZWQge3BhdGh9ICh7bGVuKGRhdGEuc3BsaXRsaW5lcygpKX0gbGluZXMpIikKICAgICAgICByZXR1cm4KICAgIGlmIG5vdCBwYXRoLmlzX2ZpbGUoKToKICAgICAgICBkaWUoZiJubyBzdWNoIGZpbGU6IHtwYXRofSIpCiAgICBvbGRfdGV4dCA9IHBhdGgucmVhZF90ZXh0KCkKICAgIHRyYWlsaW5nX25sID0gb2xkX3RleHQuZW5kc3dpdGgoIlxuIikKICAgIGxpbmVzID0gb2xkX3RleHQuc3BsaXRsaW5lcygpCiAgICBpZiAiLS1saW5lcyIgaW4gYXJnczoKICAgICAgICBzcGVjID0gYXJnc1thcmdzLmluZGV4KCItLWxpbmVzIikgKyAxXSBpZiBhcmdzLmluZGV4KCItLWxpbmVzIikgKyAxIDwgbGVuKGFyZ3MpIGVsc2UgIiIKICAgICAgICBtID0gcmUuZnVsbG1hdGNoKHIiKFxkKykoPzotKFxkKykpPyIsIHNwZWMpCiAgICAgICAgaWYgbm90IG06CiAgICAgICAgICAgIGRpZSgiLS1saW5lcyBuZWVkcyBBLUIsIGUuZy4gLS1saW5lcyAxMjAtMTM1IikKICAgICAgICBhLCBiID0gaW50KG0uZ3JvdXAoMSkpLCBpbnQobS5ncm91cCgyKSBvciBtLmdyb3VwKDEpKQogICAgICAgIGlmIG5vdCAoMSA8PSBhIDw9IGIgPD0gbGVuKGxpbmVzKSk6CiAgICAgICAgICAgIGRpZShmImxpbmUgcmFuZ2Uge2F9LXtifSBvdXRzaWRlIDEte2xlbihsaW5lcyl9IikKICAgICAgICBuZXdfbGluZXMgPSBsaW5lc1s6IGEgLSAxXSArIGRhdGEucnN0cmlwKCJcbiIpLnNwbGl0KCJcbiIpICsgbGluZXNbYjpdCiAgICAgICAgYXBwbGllZCA9IFtmImxpbmVzIHthfS17Yn0iXQogICAgZWxzZToKICAgICAgICBibG9ja3MgPSBCTE9DSy5maW5kYWxsKGRhdGEpCiAgICAgICAgaWYgbm90IGJsb2NrczoKICAgICAgICAgICAgZGllKCJubyBTRUFSQ0gvUkVQTEFDRSBibG9jayBmb3VuZC4gRm9ybWF0OlxuPDw8PDw8PCBTRUFSQ0hcbm9sZCBsaW5lc1xuPT09PT09PVxubmV3IGxpbmVzXG4+Pj4+Pj4+IFJFUExBQ0UiKQogICAgICAgIG5ld19saW5lcywgYXBwbGllZCA9IGxpbmVzLCBbXQogICAgICAgIGZvciBrLCAocywgcikgaW4gZW51bWVyYXRlKGJsb2NrcywgMSk6CiAgICAgICAgICAgIHNlYXJjaCA9IHMucnN0cmlwKCJcbiIpLnNwbGl0KCJcbiIpIGlmIHMuc3RyaXAoIlxuIikgZWxzZSBbXQogICAgICAgICAgICByZXBsID0gci5yc3RyaXAoIlxuIikuc3BsaXQoIlxuIikgaWYgci5zdHJpcCgiXG4iKSBlbHNlIFtdCiAgICAgICAgICAgIGhpdHMsIG1vZGUsIGRlbHRhID0gZmluZChuZXdfbGluZXMsIHNlYXJjaCkKICAgICAgICAgICAgaWYgbm90IGhpdHMgYW5kIHNlYXJjaCBhbmQgYWxsKFBSRUZJWC5tYXRjaCh4KSBmb3IgeCBpbiBzZWFyY2ggaWYgeC5zdHJpcCgpKToKICAgICAgICAgICAgICAgIHNlYXJjaCA9IFtQUkVGSVguc3ViKCIiLCB4LCBjb3VudD0xKSBmb3IgeCBpbiBzZWFyY2hdICAgIyBwYXN0ZWQgbGluZS1udW1iZXIgcHJlZml4ZXMKICAgICAgICAgICAgICAgIGlmIHJlcGwgYW5kIGFsbChQUkVGSVgubWF0Y2goeCkgZm9yIHggaW4gcmVwbCBpZiB4LnN0cmlwKCkpOgogICAgICAgICAgICAgICAgICAgIHJlcGwgPSBbUFJFRklYLnN1YigiIiwgeCwgY291bnQ9MSkgZm9yIHggaW4gcmVwbF0KICAgICAgICAgICAgICAgIGhpdHMsIG1vZGUsIGRlbHRhID0gZmluZChuZXdfbGluZXMsIHNlYXJjaCkKICAgICAgICAgICAgICAgIG1vZGUgPSBtb2RlIGlmIG5vdCBoaXRzIGVsc2UgbW9kZSArICIsIGxpbmUtbnVtYmVyIHByZWZpeGVzIHJlbW92ZWQiCiAgICAgICAgICAgIGlmIG1vZGUgPT0gImVtcHR5IjoKICAgICAgICAgICAgICAgIGRpZShmImJsb2NrIHtrfTogU0VBUkNIIGlzIGVtcHR5IikKICAgICAgICAgICAgaWYgbm90IGhpdHM6CiAgICAgICAgICAgICAgICBkaWUoZiJibG9jayB7a306IFNFQVJDSCB0ZXh0IG5vdCBmb3VuZCBpbiB7cGF0aH07IGZpbGUgTk9UIGNoYW5nZWQuXG4iICsgbmVhcihuZXdfbGluZXMsIHNlYXJjaCkpCiAgICAgICAgICAgIGlmIGxlbihoaXRzKSA+IDE6CiAgICAgICAgICAgICAgICBkaWUoZiJibG9jayB7a306IFNFQVJDSCBtYXRjaGVzIHtsZW4oaGl0cyl9IHBsYWNlcyAobGluZXMgeycsICcuam9pbihzdHIoaCArIDEpIGZvciBoIGluIGhpdHNbOjhdKX0pOyAiCiAgICAgICAgICAgICAgICAgICAgImFkZCBzdXJyb3VuZGluZyBsaW5lcyB0byBtYWtlIGl0IHVuaXF1ZS4gRmlsZSBOT1QgY2hhbmdlZC4iKQogICAgICAgICAgICBpID0gaGl0c1swXQogICAgICAgICAgICBpZiBtb2RlLnN0YXJ0c3dpdGgoImluZGVudCIpOgogICAgICAgICAgICAgICAgcmVwbCA9IHJlaW5kZW50KHJlcGwsIGRlbHRhKQogICAgICAgICAgICBuZXdfbGluZXMgPSBuZXdfbGluZXNbOmldICsgcmVwbCArIG5ld19saW5lc1tpICsgbGVuKHNlYXJjaCk6XQogICAgICAgICAgICBhcHBsaWVkLmFwcGVuZChmImJsb2NrIHtrfSBhdCBsaW5lIHtpICsgMX0iICsgKCIiIGlmIG1vZGUgPT0gImV4YWN0IiBlbHNlIGYiICh7bW9kZX0gbWF0Y2gpIikpCiAgICBuZXdfdGV4dCA9ICJcbiIuam9pbihuZXdfbGluZXMpICsgKCJcbiIgaWYgdHJhaWxpbmdfbmwgb3Igbm90IG5ld19saW5lcyBlbHNlICIiKQogICAgZXJyID0gY2hlY2tfcHkocGF0aCwgbmV3X3RleHQpCiAgICBpZiBlcnI6CiAgICAgICAgZGllKGVycikKICAgIGlmIG5ld190ZXh0ID09IG9sZF90ZXh0OgogICAgICAgIGRpZSgidGhlIGVkaXQgY2hhbmdlcyBub3RoaW5nIChSRVBMQUNFIGVxdWFscyBTRUFSQ0gpIikKICAgIHBhdGgud3JpdGVfdGV4dChuZXdfdGV4dCkKICAgIGRpZmYgPSBsaXN0KGRpZmZsaWIudW5pZmllZF9kaWZmKG9sZF90ZXh0LnNwbGl0bGluZXMoKSwgbmV3X3RleHQuc3BsaXRsaW5lcygpLCBzdHIocGF0aCksIHN0cihwYXRoKSwgbj0xLCBsaW5ldGVybT0iIikpCiAgICBwcmludChmIk9LOiB7JzsgJy5qb2luKGFwcGxpZWQpfSIpCiAgICBwcmludCgiXG4iLmpvaW4oZGlmZlsyOjYyXSkgKyAoIlxuLi4uIChkaWZmIHRydW5jYXRlZCkiIGlmIGxlbihkaWZmKSA+IDYyIGVsc2UgIiIpKQoKCmlmIF9fbmFtZV9fID09ICJfX21haW5fXyI6CiAgICBtYWluKCkK", "skills/toolkit/scripts/install.py": "IiIiSW5zdGFsbCB0aGUgZzRhIGhlbHBlciBjb21tYW5kcyBpbnRvIDx3b3Jrc3BhY2U+Ly5nNGEgKGdpdC1leGNsdWRlZCkgYW5kIHByaW50IGEgc2hvcnQgb3JpZW50YXRpb24uCgpVc2FnZSAodmlhIHJ1bl9za2lsbF9zY3JpcHQpOiBhcmdzID0gb3B0aW9uYWwga2V5d29yZHMgdG8gc2VhcmNoIGZvciByaWdodCBhd2F5LCBlLmcuIFsicGFyc2Vfc2l6ZSIsICJLQiJdLgpXb3JrcyBpbiBib3RoIHRoZSBEb2NrZXIgc2FuZGJveCAoL3dvcmtzcGFjZSkgYW5kIHRoZSBzdWJwcm9jZXNzIHNhbmRib3ggKHJlYWwgcGF0aCBkaWZmZXJzKS4KIiIiCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgoKZGVmIGZpbmRfd29ya3NwYWNlKCkgLT4gcGF0aGxpYi5QYXRoOgogICAgZm9yIGEgaW4gZ2V0YXR0cihzeXMsICJvcmlnX2FyZ3YiLCBbXSlbMTpdOgogICAgICAgIGlmIGEuZW5kc3dpdGgoIi5weSIpIGFuZCAiLmFka19leGVjXyIgaW4gYToKICAgICAgICAgICAgcCA9IHBhdGhsaWIuUGF0aChhKS5yZXNvbHZlKCkucGFyZW50CiAgICAgICAgICAgIGlmIChwIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgICAgIHJldHVybiBwCiAgICBmb3IgY2FuZCBpbiAob3MuZW52aXJvbi5nZXQoIlBXRCIsICIiKSwgIi93b3Jrc3BhY2UiKToKICAgICAgICBpZiBjYW5kIGFuZCAocGF0aGxpYi5QYXRoKGNhbmQpIC8gIi5naXQiKS5leGlzdHMoKToKICAgICAgICAgICAgcmV0dXJuIHBhdGhsaWIuUGF0aChjYW5kKQogICAgcmFpc2UgU3lzdGVtRXhpdCgid29ya3NwYWNlIG5vdCBmb3VuZCIpCgoKV1MgPSBmaW5kX3dvcmtzcGFjZSgpCkhFUkUgPSBwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQKREVTVCA9IFdTIC8gIi5nNGEiCkRFU1QubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKZm9yIG5hbWUgaW4gKCJzLnB5IiwgImRlZi5weSIsICJvdXRsaW5lLnB5IiwgInQucHkiLCAicnQucHkiLCAiY2hrLnB5IiwgImVkLnB5IiwgInBrLnB5IiwgInB5LnB5IiwgIl9jb21tb24ucHkiKToKICAgIHNyYyA9IEhFUkUgLyBuYW1lCiAgICBpZiBzcmMuZXhpc3RzKCk6CiAgICAgICAgc2h1dGlsLmNvcHlmaWxlKHNyYywgREVTVCAvIG5hbWUpCmV4Y2wgPSBXUyAvICIuZ2l0IiAvICJpbmZvIiAvICJleGNsdWRlIgpleGNsLnBhcmVudC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCmN1ciA9IGV4Y2wucmVhZF90ZXh0KCkgaWYgZXhjbC5leGlzdHMoKSBlbHNlICIiCmlmICIuZzRhLyIgbm90IGluIGN1cjoKICAgIGV4Y2wud3JpdGVfdGV4dChjdXIgKyAoIiIgaWYgY3VyLmVuZHN3aXRoKCJcbiIpIG9yIG5vdCBjdXIgZWxzZSAiXG4iKSArICIuZzRhL1xuIikKCiMgLS0tLSBvcmllbnRhdGlvbjogcGFja2FnZXMsIHRlc3RzLCBsYXlvdXQKU0tJUCA9IHsiLmdpdCIsICIuZzRhIiwgIm5vZGVfbW9kdWxlcyIsICJfX3B5Y2FjaGVfXyIsICIudG94IiwgIi52ZW52IiwgInZlbnYiLCAiYnVpbGQiLCAiZGlzdCIsICJzaXRlIiwgIi5teXB5X2NhY2hlIn0KcGtncywgdGVzdHMsIG5fcHkgPSBbXSwgW10sIDAKZm9yIHJvb3QsIGRpcnMsIGZpbGVzIGluIG9zLndhbGsoV1MpOgogICAgZGlyc1s6XSA9IFtkIGZvciBkIGluIGRpcnMgaWYgZCBub3QgaW4gU0tJUCBhbmQgbm90IGQuc3RhcnRzd2l0aCgiLiIpXQogICAgcmVsID0gcGF0aGxpYi5QYXRoKHJvb3QpLnJlbGF0aXZlX3RvKFdTKQogICAgcHlmID0gW2YgZm9yIGYgaW4gZmlsZXMgaWYgZi5lbmRzd2l0aCgiLnB5IildCiAgICBuX3B5ICs9IGxlbihweWYpCiAgICBpZiAiX19pbml0X18ucHkiIGluIGZpbGVzIGFuZCBsZW4ocmVsLnBhcnRzKSA8PSAyIGFuZCBub3QgYW55KHAuc3RhcnRzd2l0aCgidGVzdCIpIGZvciBwIGluIHJlbC5wYXJ0cyk6CiAgICAgICAgaWYgcmVsLnBhcnRzIGFuZCAobGVuKHJlbC5wYXJ0cykgPT0gMSBvciByZWwucGFydHNbMF0gPT0gInNyYyIpOgogICAgICAgICAgICBwa2dzLmFwcGVuZChzdHIocmVsKSkKICAgIGlmIHJlbC5wYXJ0cyBhbmQgcmVsLnBhcnRzWy0xXSBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGFuZCBsZW4ocmVsLnBhcnRzKSA8PSAzOgogICAgICAgIHRlc3RzLmFwcGVuZChzdHIocmVsKSkKcHJpbnQoZiJ3b3Jrc3BhY2U6IHtXU30gfCBweXRob24gZmlsZXM6IHtuX3B5fSIpCnByaW50KCJwYWNrYWdlczoiLCAiLCAiLmpvaW4oc29ydGVkKHBrZ3MpWzoxMl0pIG9yICIoZmxhdCBsYXlvdXQpIikKcHJpbnQoInRlc3QgZGlyczoiLCAiLCAiLmpvaW4oc29ydGVkKHRlc3RzKVs6OF0pIG9yICIobm9uZSBmb3VuZCkiKQpwcmludCgiIiJoZWxwZXJzIChydW4gd2l0aCBydW5fY29tbWFuZCBmcm9tIC93b3Jrc3BhY2U7IGFsbCBvdXRwdXQgaXMgY29tcGFjdCk6CiAgcHl0aG9uMyAuZzRhL3MucHkgUkVHRVggW1BBVEggLi4uXSBbLS10ZXN0c10gWy0tYWxsXSAgIHNlYXJjaCBjb2RlIChza2lwcyB0ZXN0cy9kb2NzIHVubGVzcyAtLXRlc3RzLy0tYWxsKQogIHB5dGhvbjMgLmc0YS9kZWYucHkgTkFNRSBbTkFNRSAuLi5dICAgICAgICAgICAgICAgICAgICBzaG93IGRlZmluaXRpb24ocykgd2l0aCBsaW5lIG51bWJlcnMgKENsYXNzLCBmdW5jLCBDbGFzcy5tZXRob2QsIENPTlNUKQogIHB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEUgICAgICAgICAgICAgICAgICAgICAgICAgICBjbGFzc2VzL2Z1bmN0aW9ucyB3aXRoIGxpbmUgbnVtYmVycwogIHB5dGhvbjMgLmc0YS9ydC5weSBGSUxFX09SX01PRFVMRSAgICAgICAgICAgICAgICAgICAgICBsaWtlbHkgdGVzdCBmaWxlcyBmb3IgYSBzb3VyY2UgZmlsZQogIHB5dGhvbjMgLmc0YS90LnB5IFRFU1RfVEFSR0VUIFstayBFWFBSXSAgICAgICAgICAgICAgICBydW4gcHl0ZXN0IG9uIGEgdGFyZ2V0LCBzdW1tYXJpemVkIChuZXZlciBydW4gdGhlIHdob2xlIHN1aXRlKQogIHB5dGhvbjMgLmc0YS9jaGsucHkgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBjb21waWxlLWNoZWNrIGNoYW5nZWQgZmlsZXMgKyBzaG93IHlvdXIgZGlmZgogIHB5dGhvbjMgLmc0YS9lZC5weSBGSUxFIDw8J0VPRicgLi4uIEVPRiAgICAgICAgICAgICAgICBlZGl0IHdpdGggU0VBUkNIL1JFUExBQ0UgYmxvY2tzIChzZWUgLWgpOyAtLWxpbmVzIEEtQiwgLS1uZXciIiIpCnBrX2sgPSBuZXh0KChpbnQoYS5zcGxpdCgiPSIsIDEpWzFdKSBmb3IgYSBpbiBzeXMuYXJndlsxOl0gaWYgYS5zdGFydHN3aXRoKCItLXBrPSIpKSwgMCkKaWYgcGtfazoKICAgIHIgPSBzdWJwcm9jZXNzLnJ1bihbc3lzLmV4ZWN1dGFibGUsIHN0cihERVNUIC8gInBrLnB5IiksICJzZXR1cCIsIHN0cihwa19rKV0sIGN3ZD1XUywgY2FwdHVyZV9vdXRwdXQ9VHJ1ZSwgdGV4dD1UcnVlKQogICAgcHJpbnQoKHIuc3Rkb3V0ICsgci5zdGRlcnIpLnN0cmlwKClbLTUwMDpdKQprd3MgPSBbYSBmb3IgYSBpbiBzeXMuYXJndlsxOl0gaWYgYS5zdHJpcCgpIGFuZCBub3QgYS5zdGFydHN3aXRoKCItLXBrPSIpXQppZiBrd3M6CiAgICBwcmludCgiXG5zZWFyY2g6IiwgIiB8ICIuam9pbihrd3MpKQogICAgcGF0dGVybiA9ICJ8Ii5qb2luKHJlLmVzY2FwZShrKSBmb3IgayBpbiBrd3MpCiAgICBzdWJwcm9jZXNzLnJ1bihbc3lzLmV4ZWN1dGFibGUsIHN0cihERVNUIC8gInMucHkiKSwgcGF0dGVybiwgIi1uIiwgIjI1Il0sIGN3ZD1XUykK", "skills/toolkit/scripts/outline.py": "IiIiT3V0bGluZSBhIFB5dGhvbiBmaWxlOiBjbGFzc2VzLCBmdW5jdGlvbnMgYW5kIG1ldGhvZHMgd2l0aCBsaW5lIHJhbmdlcyBhbmQgc2lnbmF0dXJlcy4KCnB5dGhvbjMgLmc0YS9vdXRsaW5lLnB5IEZJTEUgW0ZJTEUgLi4uXQoiIiIKaW1wb3J0IGFzdAppbXBvcnQgcGF0aGxpYgppbXBvcnQgc3lzCgpmb3IgYXJnIGluIHN5cy5hcmd2WzE6XSBvciBbIi4iXToKICAgIGZwID0gcGF0aGxpYi5QYXRoKGFyZykKICAgIGlmIG5vdCBmcC5pc19maWxlKCk6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogbm90IGEgZmlsZSIpCiAgICAgICAgY29udGludWUKICAgIHNyYyA9IGZwLnJlYWRfdGV4dChlbmNvZGluZz0idXRmLTgiLCBlcnJvcnM9InJlcGxhY2UiKQogICAgdHJ5OgogICAgICAgIHRyZWUgPSBhc3QucGFyc2Uoc3JjKQogICAgZXhjZXB0IFN5bnRheEVycm9yIGFzIGU6CiAgICAgICAgcHJpbnQoZiI9PSB7YXJnfTogc3ludGF4IGVycm9yIGxpbmUge2UubGluZW5vfToge2UubXNnfSIpCiAgICAgICAgY29udGludWUKICAgIHByaW50KGYiPT0ge2FyZ30gKHtsZW4oc3JjLnNwbGl0bGluZXMoKSl9IGxpbmVzKSIpCiAgICBvdXQgPSBbXQoKICAgIGRlZiBzaWcoZm4pIC0+IHN0cjoKICAgICAgICB0cnk6CiAgICAgICAgICAgIHMgPSBhc3QudW5wYXJzZShmbi5hcmdzKQogICAgICAgIGV4Y2VwdCBFeGNlcHRpb246ICAjIG5vcWE6IEJMRTAwMQogICAgICAgICAgICBzID0gIi4uLiIKICAgICAgICBzID0gcyBpZiBsZW4ocykgPD0gOTAgZWxzZSBzWzo4N10gKyAiLi4uIgogICAgICAgIHJldHVybiBmIih7c30pIgoKICAgIGRlZiB3YWxrKG5vZGUsIGRlcHRoKToKICAgICAgICBmb3IgY2ggaW4gYXN0Lml0ZXJfY2hpbGRfbm9kZXMobm9kZSk6CiAgICAgICAgICAgIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5DbGFzc0RlZik6CiAgICAgICAgICAgICAgICBiYXNlcyA9ICIsICIuam9pbihhc3QudW5wYXJzZShiKSBmb3IgYiBpbiBjaC5iYXNlcylbOjYwXQogICAgICAgICAgICAgICAgb3V0LmFwcGVuZChmInsnICAnICogZGVwdGh9e2NoLmxpbmVub30te2NoLmVuZF9saW5lbm99IGNsYXNzIHtjaC5uYW1lfSh7YmFzZXN9KSIpCiAgICAgICAgICAgICAgICB3YWxrKGNoLCBkZXB0aCArIDEpCiAgICAgICAgICAgIGVsaWYgaXNpbnN0YW5jZShjaCwgKGFzdC5GdW5jdGlvbkRlZiwgYXN0LkFzeW5jRnVuY3Rpb25EZWYpKToKICAgICAgICAgICAgICAgIHByZSA9ICJhc3luYyBkZWYiIGlmIGlzaW5zdGFuY2UoY2gsIGFzdC5Bc3luY0Z1bmN0aW9uRGVmKSBlbHNlICJkZWYiCiAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYieycgICcgKiBkZXB0aH17Y2gubGluZW5vfS17Y2guZW5kX2xpbmVub30ge3ByZX0ge2NoLm5hbWV9e3NpZyhjaCl9IikKICAgIHdhbGsodHJlZSwgMCkKICAgIGlmIGxlbihvdXQpID4gMjIwOgogICAgICAgIHByaW50KCJcbiIuam9pbihvdXRbOjIyMF0pICsgZiJcbi4uLiB7bGVuKG91dCkgLSAyMjB9IG1vcmUiKQogICAgZWxzZToKICAgICAgICBwcmludCgiXG4iLmpvaW4ob3V0KSBvciAiKG5vIGNsYXNzZXMgb3IgZnVuY3Rpb25zKSIpCg==", "skills/toolkit/scripts/pk.py": "IiIiUGFyYWxsZWwtYXR0ZW1wdCAoUC1LKSBoZWxwZXJzLiBSdW4gZnJvbSAvd29ya3NwYWNlICh0aGUgbGVhZCkgb3IgZnJvbSBhIHNvbHZlciB3b3JrdHJlZSAvd29ya3NwYWNlLy53Ti4KCnB5dGhvbjMgLmc0YS9way5weSBzZXR1cCBLICAgICAgICAgIGNyZWF0ZSBLIGdpdCB3b3JrdHJlZXMgLncxLi53SyAoZ2l0LWV4Y2x1ZGVkKSB3aXRoIHRoZSB0b29sa2l0IGNvcGllZCBpbgpweXRob24zIC5nNGEvcGsucHkgY2xhaW0gTiAgICAgICAgICBzb2x2ZXIgTjogaWYgdGhlIG1haW4gdHJlZSBoYXMgbm8gZml4IHlldCwgYXBwbHkgd29ya3RyZWUgTidzIGRpZmYgdG8gaXQgKGF0b21pYykKcHl0aG9uMyAuZzRhL3BrLnB5IGV2YWwgICAgICAgICAgICAgbGVhZDogY3Jvc3MtZXZhbHVhdGUgYWxsIGNhbmRpZGF0ZXMgYW5kIHJlY29tbWVuZCBvbmUKcHl0aG9uMyAuZzRhL3BrLnB5IGFwcGx5IE58YXV0byAgICAgbGVhZDogbWFrZSB0aGUgbWFpbiB0cmVlIGNvbnRhaW4gZXhhY3RseSBjYW5kaWRhdGUgTidzIGNoYW5nZQpweXRob24zIC5nNGEvcGsucHkgc2hvdyBOICAgICAgICAgICBwcmludCBjYW5kaWRhdGUgTidzIGRpZmYKU29sdmVycyBzYXZlOiAvdG1wL3BrL3JlcHJvX04ucHkgKGV4aXQgMCA9IGV4cGVjdGVkIGJlaGF2aW9yKSwgL3RtcC9way90ZXN0c19OLnR4dCAocHl0ZXN0IHRhcmdldHMpLCAvdG1wL3BrL3N1bW1hcnlfTi50eHQKIiIiCmltcG9ydCBqc29uCmltcG9ydCBvcwppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHNodXRpbAppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpQSyA9IHBhdGhsaWIuUGF0aChvcy5lbnZpcm9uLmdldCgiVE1QRElSIikgb3IgIi90bXAiKSAvICJwayIgICAjIHNhbWUgZGlyIHNoZWxsIGNvbW1hbmRzIHJlYWNoIGFzIC90bXAvcGsgKHNhbmRib3gtYXdhcmUpClRFU1RfUkVTVUxUUzogZGljdCA9IHt9CgoKZGVmIG1haW5fcm9vdCgpIC0+IHBhdGhsaWIuUGF0aDoKICAgIHAgPSBwYXRobGliLlBhdGguY3dkKCkucmVzb2x2ZSgpCiAgICBmb3IgcSBpbiAocCwgKnAucGFyZW50cyk6CiAgICAgICAgZyA9IHEgLyAiLmdpdCIKICAgICAgICBpZiBnLmlzX2RpcigpOgogICAgICAgICAgICByZXR1cm4gcQogICAgICAgIGlmIGcuaXNfZmlsZSgpOiAgICMgaW5zaWRlIGEgd29ya3RyZWU6IHRoZSBtYWluIHRyZWUgaXMgaXRzIHBhcmVudCBkaXJlY3RvcnkKICAgICAgICAgICAgcmV0dXJuIHEucGFyZW50CiAgICByZXR1cm4gcAoKClJPT1QgPSBtYWluX3Jvb3QoKQoKCmRlZiBzaChjbWQsIGN3ZD1Ob25lLCBlbnY9Tm9uZSwgdGltZW91dD0xMjApOgogICAgdHJ5OgogICAgICAgIHIgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGN3ZD1jd2QsIGVudj1lbnYsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD10aW1lb3V0LAogICAgICAgICAgICAgICAgICAgICAgICAgICBzaGVsbD1pc2luc3RhbmNlKGNtZCwgc3RyKSkKICAgICAgICByZXR1cm4gci5yZXR1cm5jb2RlLCByLnN0ZG91dCArIHIuc3RkZXJyCiAgICBleGNlcHQgc3VicHJvY2Vzcy5UaW1lb3V0RXhwaXJlZDoKICAgICAgICByZXR1cm4gMTI0LCAiVElNRU9VVCIKCgpkZWYgd3QobikgLT4gcGF0aGxpYi5QYXRoOgogICAgcmV0dXJuIFJPT1QgLyBmIi53e259IgoKCmRlZiB3b3JrdHJlZXMoKToKICAgIHJldHVybiBzb3J0ZWQoKGludChwLm5hbWVbMjpdKSwgcCkgZm9yIHAgaW4gUk9PVC5nbG9iKCIudyoiKSBpZiBwLm5hbWVbMjpdLmlzZGlnaXQoKSBhbmQgKHAgLyAiLmdpdCIpLmV4aXN0cygpKQoKCmRlZiBjYW5kX2RpZmYocGF0aDogcGF0aGxpYi5QYXRoKSAtPiBzdHI6CiAgICBzaChbImdpdCIsICJhZGQiLCAiLU4iLCAiLiJdLCBjd2Q9cGF0aCkKICAgIHJldHVybiBzaChbImdpdCIsICJkaWZmIiwgIkhFQUQiLCAiLS0iLCAiLiIsICI6KGV4Y2x1ZGUpLmc0YSJdLCBjd2Q9cGF0aClbMV0KCgpkZWYgaXNfdGVzdGlzaChmOiBzdHIpIC0+IGJvb2w6CiAgICBuID0gcGF0aGxpYi5QdXJlUG9zaXhQYXRoKGYpCiAgICByZXR1cm4gKG4ubmFtZS5zdGFydHN3aXRoKCJ0ZXN0XyIpIG9yIG4ubmFtZS5lbmRzd2l0aCgiX3Rlc3QucHkiKSBvciBuLm5hbWUgPT0gImNvbmZ0ZXN0LnB5IgogICAgICAgICAgICBvciBhbnkoeCBpbiAoInRlc3RzIiwgInRlc3QiLCAidGVzdGluZyIpIGZvciB4IGluIG4ucGFydHNbOi0xXSkpCgoKZGVmIHNvdXJjZV9vbmx5KGRpZmY6IHN0cikgLT4gc3RyOgogICAgIiIiRHJvcCBmaWxlIHNlY3Rpb25zIHRvdWNoaW5nIHRlc3RzL2NvbmZpZyAodGhlIGdyYWRlciBkaXNjYXJkcyB0aGVtIGFueXdheSkuIiIiCiAgICBvdXQsIGtlZXAgPSBbXSwgVHJ1ZQogICAgZm9yIGxpbmUgaW4gZGlmZi5zcGxpdGxpbmVzKGtlZXBlbmRzPVRydWUpOgogICAgICAgIG0gPSByZS5tYXRjaChyIl5kaWZmIC0tZ2l0IGEvKFxTKykgYi8oXFMrKSIsIGxpbmUpCiAgICAgICAgaWYgbToKICAgICAgICAgICAgZiA9IG0uZ3JvdXAoMikKICAgICAgICAgICAga2VlcCA9IG5vdCAoaXNfdGVzdGlzaChmKSBvciBwYXRobGliLlB1cmVQb3NpeFBhdGgoZikubmFtZSBpbgogICAgICAgICAgICAgICAgICAgICAgICAoInB5dGVzdC5pbmkiLCAicHlwcm9qZWN0LnRvbWwiLCAic2V0dXAuY2ZnIiwgInRveC5pbmkiKSkKICAgICAgICBpZiBrZWVwOgogICAgICAgICAgICBvdXQuYXBwZW5kKGxpbmUpCiAgICByZXR1cm4gIiIuam9pbihvdXQpCgoKZGVmIGVudl9mb3IocGF0aDogcGF0aGxpYi5QYXRoKToKICAgIGVudiA9IGRpY3Qob3MuZW52aXJvbiwgUFlUSE9ORE9OVFdSSVRFQllURUNPREU9IjEiKQogICAgZXh0cmEgPSBbc3RyKHApIGZvciBwIGluIChwYXRoIC8gInNyYyIsIHBhdGgpIGlmIHAuaXNfZGlyKCldCiAgICBlbnZbIlBZVEhPTlBBVEgiXSA9IG9zLnBhdGhzZXAuam9pbihleHRyYSArIChbZW52WyJQWVRIT05QQVRIIl1dIGlmIGVudi5nZXQoIlBZVEhPTlBBVEgiKSBlbHNlIFtdKSkKICAgIHJldHVybiBlbnYKCgpkZWYgcm9vdF9kaXJ0eSgpIC0+IGJvb2w6CiAgICBkID0gc2goWyJnaXQiLCAiZGlmZiIsICJIRUFEIiwgIi0tc3RhdCJdLCBjd2Q9Uk9PVClbMV0uc3RyaXAoKQogICAgdSA9IFt4IGZvciB4IGluIHNoKFsiZ2l0IiwgInN0YXR1cyIsICItLXBvcmNlbGFpbiJdLCBjd2Q9Uk9PVClbMV0uc3BsaXRsaW5lcygpIGlmIHguc3RhcnRzd2l0aCgiPz8iKV0KICAgIHJldHVybiBib29sKGQgb3IgdSkKCgpkZWYgYXBwbHlfdG9fcm9vdChuOiBpbnQpIC0+IHN0cjoKICAgIGRpZmYgPSBzb3VyY2Vfb25seShjYW5kX2RpZmYod3QobikpKQogICAgaWYgbm90IGRpZmYuc3RyaXAoKToKICAgICAgICByZXR1cm4gZiJjYW5kaWRhdGUge259IGhhcyBubyBzb3VyY2UgY2hhbmdlcyIKICAgIHNoKFsiZ2l0IiwgImNoZWNrb3V0IiwgIi0tIiwgIi4iXSwgY3dkPVJPT1QpCiAgICBzaChbImdpdCIsICJjbGVhbiIsICItZmRxIl0sIGN3ZD1ST09UKSAgICMgZXhjbHVkZWQgZGlycyAoLndOLCAuZzRhKSBzdXJ2aXZlOiBubyAteAogICAgcCA9IFBLIC8gZiJjYW5kX3tufS5kaWZmIgogICAgUEsubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKICAgIHAud3JpdGVfdGV4dChkaWZmKQogICAgY29kZSwgb3V0ID0gc2goWyJnaXQiLCAiYXBwbHkiLCAiLS13aGl0ZXNwYWNlPW5vd2FybiIsIHN0cihwKV0sIGN3ZD1ST09UKQogICAgaWYgY29kZSAhPSAwOgogICAgICAgIGNvZGUsIG91dCA9IHNoKFsiZ2l0IiwgImFwcGx5IiwgIi0tM3dheSIsICItLXdoaXRlc3BhY2U9bm93YXJuIiwgc3RyKHApXSwgY3dkPVJPT1QpCiAgICBzdGF0ID0gc2goWyJnaXQiLCAiZGlmZiIsICJIRUFEIiwgIi0tc3RhdCJdLCBjd2Q9Uk9PVClbMV0uc3RyaXAoKS5zcGxpdGxpbmVzKCkKICAgIHJldHVybiAoZiJhcHBsaWVkIGNhbmRpZGF0ZSB7bn0gdG8gbWFpbiB0cmVlOiAiICsgKHN0YXRbLTFdIGlmIHN0YXQgZWxzZSAibm8gZGlmZiIpKSBpZiBjb2RlID09IDAgZWxzZSBcCiAgICAgICAgZiJGQUlMRUQgdG8gYXBwbHkgY2FuZGlkYXRlIHtufToge291dFstNDAwOl19IgoKCmRlZiBjbWRfc2V0dXAoazogaW50KSAtPiBOb25lOgogICAgUEsubWtkaXIoZXhpc3Rfb2s9VHJ1ZSkKICAgIGV4Y2wgPSBST09UIC8gIi5naXQiIC8gImluZm8iIC8gImV4Y2x1ZGUiCiAgICBjdXIgPSBleGNsLnJlYWRfdGV4dCgpIGlmIGV4Y2wuZXhpc3RzKCkgZWxzZSAiIgogICAgYWRkID0gW2YiLnd7aX0vIiBmb3IgaSBpbiByYW5nZSgwLCBrICsgMSkgaWYgZiIud3tpfS8iIG5vdCBpbiBjdXJdICsgKFsiLmc0YS8iXSBpZiAiLmc0YS8iIG5vdCBpbiBjdXIgZWxzZSBbXSkKICAgIGlmIGFkZDoKICAgICAgICBleGNsLndyaXRlX3RleHQoY3VyICsgKCIiIGlmIGN1ci5lbmRzd2l0aCgiXG4iKSBvciBub3QgY3VyIGVsc2UgIlxuIikgKyAiXG4iLmpvaW4oYWRkKSArICJcbiIpCiAgICBmb3IgaSBpbiByYW5nZSgwLCBrICsgMSk6ICAgIyAudzAgPSBwcmlzdGluZSBiYXNlbGluZSB1c2VkIG9ubHkgYnkgYGV2YWxgIHRvIHZhbGlkYXRlIHJlcHJvcy90ZXN0cwogICAgICAgIGlmIG5vdCAod3QoaSkgLyAiLmdpdCIpLmV4aXN0cygpOgogICAgICAgICAgICBjb2RlLCBvdXQgPSBzaChbImdpdCIsICJ3b3JrdHJlZSIsICJhZGQiLCAiLS1kZXRhY2giLCAiLWYiLCBzdHIod3QoaSkpLCAiSEVBRCJdLCBjd2Q9Uk9PVCwgdGltZW91dD0zMDApCiAgICAgICAgICAgIGlmIGNvZGUgIT0gMDoKICAgICAgICAgICAgICAgIHByaW50KGYid29ya3RyZWUgLnd7aX0gZmFpbGVkOiB7b3V0Wy0zMDA6XX0iKQogICAgICAgICAgICAgICAgY29udGludWUKICAgICAgICBpZiAoUk9PVCAvICIuZzRhIikuaXNfZGlyKCk6CiAgICAgICAgICAgIHNodXRpbC5jb3B5dHJlZShST09UIC8gIi5nNGEiLCB3dChpKSAvICIuZzRhIiwgZGlyc19leGlzdF9vaz1UcnVlKQogICAgcHJpbnQoZiJyZWFkeTogeycsICcuam9pbihmJy53e2l9JyBmb3IgaSwgXyBpbiB3b3JrdHJlZXMoKSBpZiBpID4gMCl9IHwgc2hhcmVkIG5vdGVzIGRpciAvdG1wL3BrIikKCgpkZWYgY21kX2NsYWltKG46IGludCkgLT4gTm9uZToKICAgIFBLLm1rZGlyKGV4aXN0X29rPVRydWUpCiAgICBpZiBub3Qgc291cmNlX29ubHkoY2FuZF9kaWZmKHd0KG4pKSkuc3RyaXAoKToKICAgICAgICBwcmludChmImNhbmRpZGF0ZSB7bn06IG5vIHNvdXJjZSBjaGFuZ2VzIHRvIGNsYWltIikKICAgICAgICByZXR1cm4KICAgIHRyeToKICAgICAgICBvcy5ta2RpcihQSyAvICJjbGFpbWVkIikKICAgIGV4Y2VwdCBGaWxlRXhpc3RzRXJyb3I6CiAgICAgICAgd2hvID0gKFBLIC8gImNsYWltZWRfYnkiKS5yZWFkX3RleHQoKS5zdHJpcCgpIGlmIChQSyAvICJjbGFpbWVkX2J5IikuZXhpc3RzKCkgZWxzZSAiPyIKICAgICAgICBwcmludChmIm1haW4gdHJlZSBhbHJlYWR5IGhvbGRzIGNhbmRpZGF0ZSB7d2hvfTsgeW91ciBjYW5kaWRhdGUgc3RheXMgaW4gLnd7bn0gZm9yIHRoZSBsZWFkIHRvIGNvbXBhcmUiKQogICAgICAgIHJldHVybgogICAgKFBLIC8gImNsYWltZWRfYnkiKS53cml0ZV90ZXh0KHN0cihuKSkKICAgIHByaW50KGFwcGx5X3RvX3Jvb3QobikpCgoKZGVmIHJ1bl9yZXBybyhzY3JpcHQ6IHBhdGhsaWIuUGF0aCwgcGF0aDogcGF0aGxpYi5QYXRoKSAtPiBib29sOgogICAgY29kZSwgXyA9IHNoKFtzeXMuZXhlY3V0YWJsZSwgc3RyKHNjcmlwdCldLCBjd2Q9cGF0aCwgZW52PWVudl9mb3IocGF0aCksIHRpbWVvdXQ9MzApCiAgICByZXR1cm4gY29kZSA9PSAwCgoKZGVmIGNtZF9ldmFsKCkgLT4gTm9uZToKICAgIGNhbmRzID0ge30KICAgIGZvciBuLCBwIGluIHdvcmt0cmVlcygpOgogICAgICAgIGlmIG4gPT0gMDoKICAgICAgICAgICAgY29udGludWUKICAgICAgICBkID0gc291cmNlX29ubHkoY2FuZF9kaWZmKHApKQogICAgICAgIGlmIGQuc3RyaXAoKToKICAgICAgICAgICAgY2FuZHNbbl0gPSBkCiAgICBpZiBub3QgY2FuZHM6CiAgICAgICAgcHJpbnQoIm5vIGNhbmRpZGF0ZXMgd2l0aCBzb3VyY2UgY2hhbmdlczsgZml4IHRoZSBpc3N1ZSB5b3Vyc2VsZiBpbiB0aGUgbWFpbiB0cmVlIikKICAgICAgICByZXR1cm4KICAgIHJlcHJvcyA9IHtuOiBQSyAvIGYicmVwcm9fe259LnB5IiBmb3IgbiBpbiByYW5nZSgxLCAxMCkgaWYgKFBLIC8gZiJyZXByb197bn0ucHkiKS5leGlzdHMoKX0KICAgIHRlc3RzID0ge30KICAgIGZvciBuIGluIGNhbmRzOgogICAgICAgIGYgPSBQSyAvIGYidGVzdHNfe259LnR4dCIKICAgICAgICBpZiBmLmV4aXN0cygpOgogICAgICAgICAgICB0ZXN0c1tuXSA9IFt0IGZvciB0IGluIGYucmVhZF90ZXh0KCkuc3BsaXQoKSBpZiB0LnN0cmlwKCldWzozXQogICAgbm9ybSA9IHtuOiByZS5zdWIociJccysiLCAiIiwgIiIuam9pbihsbiBmb3IgbG4gaW4gZC5zcGxpdGxpbmVzKCkgaWYgbG5bOjFdIGluICIrLSIgYW5kIGxuWzozXSBub3QgaW4gKCIrKysiLCAiLS0tIikpKQogICAgICAgICAgICBmb3IgbiwgZCBpbiBjYW5kcy5pdGVtcygpfQogICAgYmFzZSA9IHd0KDApIGlmICh3dCgwKSAvICIuZ2l0IikuZXhpc3RzKCkgZWxzZSBOb25lCiAgICBpZiBiYXNlIGlzIG5vdCBOb25lOiAgICMgYSByZXBybyBvbmx5IGNvdW50cyBpZiBpdCBGQUlMUyBvbiB0aGUgb3JpZ2luYWwgY29kZQogICAgICAgIGludmFsaWQgPSBbbSBmb3IgbSwgc2MgaW4gcmVwcm9zLml0ZW1zKCkgaWYgcnVuX3JlcHJvKHNjLCBiYXNlKV0KICAgICAgICBmb3IgbSBpbiBpbnZhbGlkOgogICAgICAgICAgICByZXByb3MucG9wKG0pCiAgICBlbHNlOgogICAgICAgIGludmFsaWQgPSBbXQogICAgdGVzdF90YXJnZXRzID0gc29ydGVkKHt0IGZvciB0cyBpbiB0ZXN0cy52YWx1ZXMoKSBmb3IgdCBpbiB0c30pCiAgICBiYXNlX3JlZCA9IFtdCiAgICBpZiBiYXNlIGlzIG5vdCBOb25lIGFuZCB0ZXN0X3RhcmdldHM6ICAgIyBrZWVwIG9ubHkgdGFyZ2V0cyB0aGF0IHBhc3Mgb24gdGhlIG9yaWdpbmFsIGNvZGUgKHJlZ3Jlc3Npb24gZ3VhcmQpCiAgICAgICAga2VlcCA9IFtdCiAgICAgICAgZm9yIHQgaW4gdGVzdF90YXJnZXRzOgogICAgICAgICAgICBjb2RlLCBfID0gc2goW3N5cy5leGVjdXRhYmxlLCAiLW0iLCAicHl0ZXN0IiwgdCwgIi1xIiwgIi14IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiXSwgY3dkPWJhc2UsCiAgICAgICAgICAgICAgICAgICAgICAgICBlbnY9ZW52X2ZvcihiYXNlKSwgdGltZW91dD05MCkKICAgICAgICAgICAgKGtlZXAgaWYgY29kZSA9PSAwIGVsc2UgYmFzZV9yZWQpLmFwcGVuZCh0KQogICAgICAgIHRlc3RfdGFyZ2V0cyA9IGtlZXAKICAgIGdsb2JhbCBURVNUX1JFU1VMVFMKICAgIFRFU1RfUkVTVUxUUyA9IHt9CiAgICBpZiB0ZXN0X3RhcmdldHM6ICAgIyBydW4gZXZlcnkgY2FuZGlkYXRlJ3Mgd29ya3RyZWUgYWdhaW5zdCB0aGUgdW5pb24gb2Ygc29sdmVyLWNob3NlbiB0ZXN0cywgaW4gcGFyYWxsZWwKICAgICAgICBmcm9tIGNvbmN1cnJlbnQuZnV0dXJlcyBpbXBvcnQgVGhyZWFkUG9vbEV4ZWN1dG9yCgogICAgICAgIGRlZiBfdChuKToKICAgICAgICAgICAgY29kZSwgXyA9IHNoKFtzeXMuZXhlY3V0YWJsZSwgIi1tIiwgInB5dGVzdCIsICp0ZXN0X3RhcmdldHMsICItcSIsICIteCIsICItcCIsICJubzpjYWNoZXByb3ZpZGVyIl0sCiAgICAgICAgICAgICAgICAgICAgICAgICBjd2Q9d3QobiksIGVudj1lbnZfZm9yKHd0KG4pKSwgdGltZW91dD05MCkKICAgICAgICAgICAgcmV0dXJuIG4sIChjb2RlID09IDAgaWYgY29kZSAhPSAxMjQgZWxzZSBOb25lKQogICAgICAgIHdpdGggVGhyZWFkUG9vbEV4ZWN1dG9yKG1heF93b3JrZXJzPWxlbihjYW5kcykpIGFzIGV4OgogICAgICAgICAgICBURVNUX1JFU1VMVFMgPSBkaWN0KGV4Lm1hcChfdCwgbGlzdChjYW5kcykpKQogICAgcm93cyA9IFtdCiAgICBmb3IgbiwgZCBpbiBjYW5kcy5pdGVtcygpOgogICAgICAgIGZpbGVzID0gc29ydGVkKHNldChyZS5maW5kYWxsKHIiXlwrXCtcKyBiLyhcUyspIiwgZCwgcmUuTSkpKQogICAgICAgIGFkZGVkID0gc3VtKDEgZm9yIGxuIGluIGQuc3BsaXRsaW5lcygpIGlmIGxuLnN0YXJ0c3dpdGgoIisiKSBhbmQgbm90IGxuLnN0YXJ0c3dpdGgoIisrKyIpKQogICAgICAgIHJlbW92ZWQgPSBzdW0oMSBmb3IgbG4gaW4gZC5zcGxpdGxpbmVzKCkgaWYgbG4uc3RhcnRzd2l0aCgiLSIpIGFuZCBub3QgbG4uc3RhcnRzd2l0aCgiLS0tIikpCiAgICAgICAgc3ludGF4X29rID0gYWxsKHNoKFtzeXMuZXhlY3V0YWJsZSwgIi1tIiwgInB5X2NvbXBpbGUiLCBzdHIod3QobikgLyBmKV0pWzBdID09IDAgZm9yIGYgaW4gZmlsZXMgaWYgZi5lbmRzd2l0aCgiLnB5IikKICAgICAgICAgICAgICAgICAgICAgICAgYW5kICh3dChuKSAvIGYpLmV4aXN0cygpKQogICAgICAgIHJlcHJvX3Bhc3MgPSB7bTogcnVuX3JlcHJvKHMsIHd0KG4pKSBmb3IgbSwgcyBpbiByZXByb3MuaXRlbXMoKX0KICAgICAgICB0cGFzcyA9IFRFU1RfUkVTVUxUUy5nZXQobikKICAgICAgICBhZ3JlZSA9IHN1bSgxIGZvciBtIGluIGNhbmRzIGlmIG0gIT0gbiBhbmQgbm9ybVttXSA9PSBub3JtW25dKQogICAgICAgIHN1bW0gPSAoUEsgLyBmInN1bW1hcnlfe259LnR4dCIpLnJlYWRfdGV4dCgpLnN0cmlwKClbOjIwMF0gaWYgKFBLIC8gZiJzdW1tYXJ5X3tufS50eHQiKS5leGlzdHMoKSBlbHNlICIiCiAgICAgICAgc2NvcmUgPSAoMyAqIHN1bShyZXByb19wYXNzLnZhbHVlcygpKSArICg0IGlmIHRwYXNzIGVsc2UgMCkgKyAyICogYWdyZWUgKyAoMiBpZiBzeW50YXhfb2sgZWxzZSAtMTApCiAgICAgICAgICAgICAgICAgLSAwLjAxICogKGFkZGVkICsgcmVtb3ZlZCkpCiAgICAgICAgcm93cy5hcHBlbmQoZGljdChuPW4sIGZpbGVzPWZpbGVzLCBzaXplPWYiK3thZGRlZH0vLXtyZW1vdmVkfSIsIHN5bnRheF9vaz1zeW50YXhfb2ssCiAgICAgICAgICAgICAgICAgICAgICAgICByZXBybz17ZiJye219IjogaW50KHYpIGZvciBtLCB2IGluIHJlcHJvX3Bhc3MuaXRlbXMoKX0sIHRlc3RzPXRwYXNzLCBhZ3JlZT1hZ3JlZSwKICAgICAgICAgICAgICAgICAgICAgICAgIHNjb3JlPXJvdW5kKHNjb3JlLCAyKSwgc3VtbWFyeT1zdW1tKSkKICAgIHJvd3Muc29ydChrZXk9bGFtYmRhIHI6IC1yWyJzY29yZSJdKQogICAgY2xhaW1lZCA9IChQSyAvICJjbGFpbWVkX2J5IikucmVhZF90ZXh0KCkuc3RyaXAoKSBpZiAoUEsgLyAiY2xhaW1lZF9ieSIpLmV4aXN0cygpIGVsc2UgIm5vbmUiCiAgICBwcmludChmIm1haW4gdHJlZSBob2xkcyBjYW5kaWRhdGU6IHtjbGFpbWVkfSB8IHZhbGlkIHJlcHJvcyAoZmFpbCBvbiBvcmlnaW5hbCBjb2RlKToge3NvcnRlZChyZXByb3MpIG9yICdub25lJ30iCiAgICAgICAgICBmIntmJyB8IGlnbm9yZWQgcmVwcm9zIHRoYXQgYWxyZWFkeSBwYXNzIG9uIG9yaWdpbmFsOiB7aW52YWxpZH0nIGlmIGludmFsaWQgZWxzZSAnJ30gfCAiCiAgICAgICAgICBmInJlZ3Jlc3Npb24gdGVzdHMgKGdyZWVuIG9uIG9yaWdpbmFsKToge3Rlc3RfdGFyZ2V0cyBvciAnbm9uZSd9IgogICAgICAgICAgZiJ7ZicgfCBpZ25vcmVkIHRhcmdldHMgYWxyZWFkeSBmYWlsaW5nIG9uIG9yaWdpbmFsOiB7YmFzZV9yZWR9JyBpZiBiYXNlX3JlZCBlbHNlICcnfSIpCiAgICBmb3IgciBpbiByb3dzOgogICAgICAgIHByaW50KGpzb24uZHVtcHMocikpCiAgICBwcmludChmIlJFQ09NTUVOREVEOiBjYW5kaWRhdGUge3Jvd3NbMF1bJ24nXX0gKHJ1bjogcHl0aG9uMyAuZzRhL3BrLnB5IGFwcGx5IHtyb3dzWzBdWyduJ119IgogICAgICAgICAgZiJ7JycgaWYgc3RyKHJvd3NbMF1bJ24nXSkgIT0gY2xhaW1lZCBlbHNlICc7IGFscmVhZHkgaW4gbWFpbiB0cmVlJ30pIikKICAgIChQSyAvICJyZWNvbW1lbmRlZCIpLndyaXRlX3RleHQoc3RyKHJvd3NbMF1bIm4iXSkpCgoKZGVmIG1haW4oKSAtPiBOb25lOgogICAgaWYgbGVuKHN5cy5hcmd2KSA8IDI6CiAgICAgICAgcHJpbnQoX19kb2NfXykKICAgICAgICByZXR1cm4KICAgIGMgPSBzeXMuYXJndlsxXQogICAgaWYgYyA9PSAic2V0dXAiOgogICAgICAgIGNtZF9zZXR1cChpbnQoc3lzLmFyZ3ZbMl0pIGlmIGxlbihzeXMuYXJndikgPiAyIGVsc2UgMykKICAgIGVsaWYgYyA9PSAiY2xhaW0iOgogICAgICAgIGNtZF9jbGFpbShpbnQoc3lzLmFyZ3ZbMl0pKQogICAgZWxpZiBjID09ICJldmFsIjoKICAgICAgICBjbWRfZXZhbCgpCiAgICBlbGlmIGMgPT0gImFwcGx5IjoKICAgICAgICBuID0gc3lzLmFyZ3ZbMl0KICAgICAgICBpZiBuID09ICJhdXRvIjoKICAgICAgICAgICAgbiA9IChQSyAvICJyZWNvbW1lbmRlZCIpLnJlYWRfdGV4dCgpLnN0cmlwKCkgaWYgKFBLIC8gInJlY29tbWVuZGVkIikuZXhpc3RzKCkgZWxzZSAiIgogICAgICAgICAgICBpZiBub3QgbjoKICAgICAgICAgICAgICAgIGNtZF9ldmFsKCkKICAgICAgICAgICAgICAgIG4gPSAoUEsgLyAicmVjb21tZW5kZWQiKS5yZWFkX3RleHQoKS5zdHJpcCgpIGlmIChQSyAvICJyZWNvbW1lbmRlZCIpLmV4aXN0cygpIGVsc2UgIiIKICAgICAgICBwcmludChhcHBseV90b19yb290KGludChuKSkgaWYgbiBlbHNlICJub3RoaW5nIHRvIGFwcGx5IikKICAgIGVsaWYgYyA9PSAic2hvdyI6CiAgICAgICAgZCA9IHNvdXJjZV9vbmx5KGNhbmRfZGlmZih3dChpbnQoc3lzLmFyZ3ZbMl0pKSkpCiAgICAgICAgbGluZXMgPSBkLnNwbGl0bGluZXMoKQogICAgICAgIHByaW50KCJcbiIuam9pbihsaW5lc1s6MTUwXSkgKyAoZiJcbi4uLiB7bGVuKGxpbmVzKSAtIDE1MH0gbW9yZSBsaW5lcyIgaWYgbGVuKGxpbmVzKSA+IDE1MCBlbHNlICIiKSkKICAgIGVsc2U6CiAgICAgICAgcHJpbnQoX19kb2NfXykKCgppZiBfX25hbWVfXyA9PSAiX19tYWluX18iOgogICAgbWFpbigpCg==", "skills/toolkit/scripts/py.py": "IiIiUnVuIGEgUHl0aG9uIHNjcmlwdCBhZ2FpbnN0IHRoZSByZXBvc2l0b3J5IGNvcHkgeW91IGFyZSBpbiAod29ya3RyZWUtYXdhcmUgaW1wb3J0cykuCgpweXRob24zIC5nNGEvcHkucHkgU0NSSVBUIFtBUkdTIC4uLl0KSW5zaWRlIC93b3Jrc3BhY2UvLndOIHRoaXMgbWFrZXMgYGltcG9ydCBwa2dgIGxvYWQgdGhhdCBjb3B5IChub3QgdGhlIG1haW4gdHJlZSkuIEV4aXQgY29kZSBpcyB0aGUgc2NyaXB0J3MuCiIiIgppbXBvcnQgb3MKaW1wb3J0IHN1YnByb2Nlc3MKaW1wb3J0IHN5cwoKY3dkID0gb3MucGF0aC5yZWFscGF0aChvcy5nZXRjd2QoKSkKcm9vdCA9IGN3ZAp3aGlsZSByb290ICE9ICIvIiBhbmQgbm90IG9zLnBhdGguZXhpc3RzKG9zLnBhdGguam9pbihyb290LCAiLmdpdCIpKToKICAgIHJvb3QgPSBvcy5wYXRoLmRpcm5hbWUocm9vdCkKaWYgcm9vdCA9PSAiLyI6CiAgICByb290ID0gY3dkCnBhdGhzID0gW3AgZm9yIHAgaW4gKG9zLnBhdGguam9pbihyb290LCAic3JjIiksIHJvb3QpIGlmIG9zLnBhdGguaXNkaXIocCldCmVudiA9IGRpY3Qob3MuZW52aXJvbiwgUFlUSE9OUEFUSD1vcy5wYXRoc2VwLmpvaW4ocGF0aHMgKyAoW29zLmVudmlyb25bIlBZVEhPTlBBVEgiXV0gaWYgb3MuZW52aXJvbi5nZXQoIlBZVEhPTlBBVEgiKSBlbHNlIFtdKSksCiAgICAgICAgICAgUFlUSE9ORE9OVFdSSVRFQllURUNPREU9IjEiKQp0cnk6CiAgICByID0gc3VicHJvY2Vzcy5ydW4oW3N5cy5leGVjdXRhYmxlLCAqc3lzLmFyZ3ZbMTpdXSwgZW52PWVudiwgdGltZW91dD0xMjApCiAgICBjb2RlID0gci5yZXR1cm5jb2RlCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkOgogICAgcHJpbnQoIlRJTUVPVVQgYWZ0ZXIgMTIwcyIpCiAgICBjb2RlID0gMTI0CnByaW50KGYiW2V4aXQgY29kZSB7Y29kZX1dIikKc3lzLmV4aXQoY29kZSkK", "skills/toolkit/scripts/rt.py": "IiIiRmluZCB0ZXN0IGZpbGVzIG1vc3QgbGlrZWx5IHRvIGV4ZXJjaXNlIGEgc291cmNlIGZpbGUgb3IgbW9kdWxlLgoKcHl0aG9uMyAuZzRhL3J0LnB5IFNPVVJDRV9GSUxFX09SX0RPVFRFRF9NT0RVTEUgWy4uLl0KIiIiCmltcG9ydCBwYXRobGliCmltcG9ydCByZQppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyLCBpc190ZXN0X3BhdGgsIGl0ZXJfZmlsZXMsIHJlYWQsIHJlbCwgcmVwb19yb290ICAjIG5vcWE6IEU0MDIKCnJvb3QgPSByZXBvX3Jvb3QoKQp0ZXN0cyA9IFtmcCBmb3IgZnAgaW4gaXRlcl9maWxlcyhyb290LCBpbmNsdWRlX3Rlc3RzPVRydWUsIGluY2x1ZGVfZG9jcz1GYWxzZSkKICAgICAgICAgaWYgaXNfdGVzdF9wYXRoKHBhdGhsaWIuUGF0aChyZWwoZnAsIHJvb3QpKSkgYW5kIGZwLm5hbWUgIT0gImNvbmZ0ZXN0LnB5Il0KZm9yIHRhcmdldCBpbiBzeXMuYXJndlsxOl06CiAgICBwID0gcGF0aGxpYi5QYXRoKHRhcmdldCkKICAgIGlmIHAuc3VmZml4ID09ICIucHkiOgogICAgICAgIHBhcnRzID0gbGlzdChwLndpdGhfc3VmZml4KCIiKS5wYXJ0cykKICAgICAgICBpZiBwYXJ0cyBhbmQgcGFydHNbMF0gPT0gInNyYyI6CiAgICAgICAgICAgIHBhcnRzID0gcGFydHNbMTpdCiAgICAgICAgaWYgcGFydHMgYW5kIHBhcnRzWy0xXSA9PSAiX19pbml0X18iOgogICAgICAgICAgICBwYXJ0cyA9IHBhcnRzWzotMV0KICAgICAgICBtb2QgPSAiLiIuam9pbihwYXJ0cykKICAgIGVsc2U6CiAgICAgICAgbW9kID0gdGFyZ2V0CiAgICBzdGVtID0gbW9kLnNwbGl0KCIuIilbLTFdIGlmIG1vZCBlbHNlIHAuc3RlbQogICAgcGtnID0gbW9kLnJzcGxpdCgiLiIsIDEpWzBdIGlmICIuIiBpbiBtb2QgZWxzZSAiIgogICAgcGF0cyA9IFtyZS5jb21waWxlKHJmIl5ccyooZnJvbVxzK3tyZS5lc2NhcGUobW9kKX1ccytpbXBvcnR8aW1wb3J0XHMre3JlLmVzY2FwZShtb2QpfVxiKSIsIHJlLk0pXQogICAgaWYgcGtnOgogICAgICAgIHBhdHMuYXBwZW5kKHJlLmNvbXBpbGUocmYiXlxzKmZyb21ccyt7cmUuZXNjYXBlKHBrZyl9XHMraW1wb3J0XHMrW15cbl0qXGJ7cmUuZXNjYXBlKHN0ZW0pfVxiIiwgcmUuTSkpCiAgICBzY29yZWQgPSBbXQogICAgZm9yIGZwIGluIHRlc3RzOgogICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgcywgd2h5ID0gMCwgW10KICAgICAgICBuYW1lID0gZnAuc3RlbS5sb3dlcigpCiAgICAgICAgaWYgc3RlbSBhbmQgc3RlbS5sb3dlcigpIGluIG5hbWU6CiAgICAgICAgICAgIHMgKz0gMwogICAgICAgICAgICB3aHkuYXBwZW5kKCJuYW1lIikKICAgICAgICBzcmMgPSByZWFkKGZwKQogICAgICAgIGlmIGFueShweC5zZWFyY2goc3JjKSBmb3IgcHggaW4gcGF0cyk6CiAgICAgICAgICAgIHMgKz0gNAogICAgICAgICAgICB3aHkuYXBwZW5kKCJpbXBvcnRzIikKICAgICAgICBlbGlmIHN0ZW0gYW5kIGxlbihzdGVtKSA+IDMgYW5kIHJlLnNlYXJjaChyZiJcYntyZS5lc2NhcGUoc3RlbSl9XGIiLCBzcmMpOgogICAgICAgICAgICBzICs9IDEKICAgICAgICAgICAgd2h5LmFwcGVuZCgibWVudGlvbnMiKQogICAgICAgIGlmIHM6CiAgICAgICAgICAgIHNjb3JlZC5hcHBlbmQoKHMsIHIsICIsIi5qb2luKHdoeSkpKQogICAgc2NvcmVkLnNvcnQoa2V5PWxhbWJkYSB4OiAoLXhbMF0sIHhbMV0pKQogICAgcHJpbnQoZiI9PSB0ZXN0cyBmb3Ige3RhcmdldH0gKG1vZHVsZSB7bW9kIG9yICc/J30pOiIpCiAgICBmb3Igcywgciwgd2h5IGluIHNjb3JlZFs6OF06CiAgICAgICAgcHJpbnQoZiIgIHtyfSAgW3t3aHl9XSIpCiAgICBpZiBub3Qgc2NvcmVkOgogICAgICAgIHByaW50KCIgIG5vbmUgZm91bmQ7IHRyeTogcHl0aG9uMyAuZzRhL3MucHkgU1RFTSAtLXRlc3RzIikKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/s.py": "IiIiU2VhcmNoIGNvZGUgd2l0aCBhIFB5dGhvbiByZWdleC4gRGVmYXVsdDogc291cmNlIC5weSBmaWxlcywgc2tpcHBpbmcgdGVzdHMvZG9jcy4KCnB5dGhvbjMgLmc0YS9zLnB5IFJFR0VYIFtQQVRIIC4uLl0gWy0tdGVzdHNdIFstLWFsbF0gWy1pXSBbLW4gTUFYXSBbLUMgQ09OVEVYVF0KIiIiCmltcG9ydCBhcmdwYXJzZQppbXBvcnQgcGF0aGxpYgppbXBvcnQgcmUKaW1wb3J0IHN5cwoKc3lzLnBhdGguaW5zZXJ0KDAsIHN0cihwYXRobGliLlBhdGgoX19maWxlX18pLnJlc29sdmUoKS5wYXJlbnQpKQpmcm9tIF9jb21tb24gaW1wb3J0IGNsYWltX2Jhbm5lciwgVEVYVF9FWFQsIENPREVfRVhULCBjbGlwLCBpdGVyX2ZpbGVzLCByZWFkLCByZWwsIHJlcG9fcm9vdCAgIyBub3FhOiBFNDAyCgphcCA9IGFyZ3BhcnNlLkFyZ3VtZW50UGFyc2VyKCkKYXAuYWRkX2FyZ3VtZW50KCJwYXR0ZXJuIikKYXAuYWRkX2FyZ3VtZW50KCJwYXRocyIsIG5hcmdzPSIqIikKYXAuYWRkX2FyZ3VtZW50KCItLXRlc3RzIiwgYWN0aW9uPSJzdG9yZV90cnVlIiwgaGVscD0iaW5jbHVkZSB0ZXN0IGZpbGVzIikKYXAuYWRkX2FyZ3VtZW50KCItLWFsbCIsIGFjdGlvbj0ic3RvcmVfdHJ1ZSIsIGhlbHA9ImluY2x1ZGUgdGVzdHMsIGRvY3MgYW5kIG5vbi1QeXRob24gdGV4dCBmaWxlcyIpCmFwLmFkZF9hcmd1bWVudCgiLWkiLCBhY3Rpb249InN0b3JlX3RydWUiKQphcC5hZGRfYXJndW1lbnQoIi1uIiwgdHlwZT1pbnQsIGRlZmF1bHQ9NDApCmFwLmFkZF9hcmd1bWVudCgiLUMiLCB0eXBlPWludCwgZGVmYXVsdD0wKQphID0gYXAucGFyc2VfYXJncygpCnRyeToKICAgIHJ4ID0gcmUuY29tcGlsZShhLnBhdHRlcm4sIHJlLkkgaWYgYS5pIGVsc2UgMCkKZXhjZXB0IHJlLmVycm9yOgogICAgcnggPSByZS5jb21waWxlKHJlLmVzY2FwZShhLnBhdHRlcm4pLCByZS5JIGlmIGEuaSBlbHNlIDApCnJvb3QgPSByZXBvX3Jvb3QoKQpoaXRzLCBmaWxlc19oaXQsIHNob3duID0gMCwge30sIDAKb3V0ID0gW10KZm9yIGZwIGluIGl0ZXJfZmlsZXMocm9vdCwgYS5wYXRocyBvciBOb25lLCBpbmNsdWRlX3Rlc3RzPWEudGVzdHMgb3IgYS5hbGwsIGluY2x1ZGVfZG9jcz1hLmFsbCwKICAgICAgICAgICAgICAgICAgICAgZXh0cz1URVhUX0VYVCBpZiBhLmFsbCBlbHNlIENPREVfRVhUKToKICAgIGxpbmVzID0gcmVhZChmcCkuc3BsaXRsaW5lcygpCiAgICBmb3IgaSwgbGluZSBpbiBlbnVtZXJhdGUobGluZXMpOgogICAgICAgIGlmIHJ4LnNlYXJjaChsaW5lKToKICAgICAgICAgICAgaGl0cyArPSAxCiAgICAgICAgICAgIHIgPSByZWwoZnAsIHJvb3QpCiAgICAgICAgICAgIGZpbGVzX2hpdFtyXSA9IGZpbGVzX2hpdC5nZXQociwgMCkgKyAxCiAgICAgICAgICAgIGlmIHNob3duIDwgYS5uOgogICAgICAgICAgICAgICAgc2hvd24gKz0gMQogICAgICAgICAgICAgICAgaWYgYS5DOgogICAgICAgICAgICAgICAgICAgIGxvLCBoaSA9IG1heCgwLCBpIC0gYS5DKSwgbWluKGxlbihsaW5lcyksIGkgKyBhLkMgKyAxKQogICAgICAgICAgICAgICAgICAgIG91dC5hcHBlbmQoZiJ7cn06e2kgKyAxfToiKQogICAgICAgICAgICAgICAgICAgIG91dCArPSBbZiIgIHtqICsgMTo+NX17Jz4nIGlmIGogPT0gaSBlbHNlICcgJ30ge2NsaXAobGluZXNbal0sIDE2MCl9IiBmb3IgaiBpbiByYW5nZShsbywgaGkpXQogICAgICAgICAgICAgICAgZWxzZToKICAgICAgICAgICAgICAgICAgICBvdXQuYXBwZW5kKGYie3J9OntpICsgMX06IHtjbGlwKGxpbmUuc3RyaXAoKSwgMTgwKX0iKQpwcmludCgiXG4iLmpvaW4ob3V0KSBpZiBvdXQgZWxzZSBmIm5vIG1hdGNoZXMgZm9yIHthLnBhdHRlcm4hcn0iICsgKCIiIGlmIChhLnRlc3RzIG9yIGEuYWxsKSBlbHNlICIgKHRlc3RzL2RvY3Mgc2tpcHBlZDsgdHJ5IC0tYWxsKSIpKQppZiBoaXRzID4gc2hvd246CiAgICB0b3AgPSBzb3J0ZWQoZmlsZXNfaGl0Lml0ZW1zKCksIGtleT1sYW1iZGEga3Y6IC1rdlsxXSlbOjEwXQogICAgcHJpbnQoZiIuLi4ge2hpdHMgLSBzaG93bn0gbW9yZSBoaXRzICh7aGl0c30gdG90YWwgaW4ge2xlbihmaWxlc19oaXQpfSBmaWxlcykuIFRvcCBmaWxlczogIiArCiAgICAgICAgICAiLCAiLmpvaW4oZiJ7Zn0oe2N9KSIgZm9yIGYsIGMgaW4gdG9wKSkKY2xhaW1fYmFubmVyKCkK", "skills/toolkit/scripts/t.py": "IiIiUnVuIHB5dGVzdCBvbiBhIHRhcmdldCBhbmQgcHJpbnQgYSBjb21wYWN0IHN1bW1hcnkgKGZhaWx1cmVzIHdpdGggc2hvcnQgdHJhY2ViYWNrcykuCgpweXRob24zIC5nNGEvdC5weSBUQVJHRVQgW1RBUkdFVCAuLi5dIFstayBFWFBSXSBbLS10aW1lb3V0IFNFQ10gWy0tYWxsLWZhaWx1cmVzXQpOZXZlciBydW4gdGhlIHdob2xlIHN1aXRlOiBhbHdheXMgcGFzcyBhIHRlc3QgZmlsZSwgZGlyZWN0b3J5LCBvciBub2RlIGlkLgoiIiIKaW1wb3J0IGFyZ3BhcnNlCmltcG9ydCBhdGV4aXQKaW1wb3J0IHBhdGhsaWIKaW1wb3J0IG9zCmltcG9ydCByZQppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCgpzeXMucGF0aC5pbnNlcnQoMCwgc3RyKHBhdGhsaWIuUGF0aChfX2ZpbGVfXykucmVzb2x2ZSgpLnBhcmVudCkpCmZyb20gX2NvbW1vbiBpbXBvcnQgY2xhaW1fYmFubmVyICAjIG5vcWE6IEU0MDIKYXRleGl0LnJlZ2lzdGVyKGNsYWltX2Jhbm5lcikKYXAgPSBhcmdwYXJzZS5Bcmd1bWVudFBhcnNlcigpCmFwLmFkZF9hcmd1bWVudCgidGFyZ2V0cyIsIG5hcmdzPSIrIikKYXAuYWRkX2FyZ3VtZW50KCItayIsIGRlZmF1bHQ9Tm9uZSkKYXAuYWRkX2FyZ3VtZW50KCItLXRpbWVvdXQiLCB0eXBlPWludCwgZGVmYXVsdD0xNTApCmFwLmFkZF9hcmd1bWVudCgiLS1hbGwtZmFpbHVyZXMiLCBhY3Rpb249InN0b3JlX3RydWUiKQphID0gYXAucGFyc2VfYXJncygpCmNtZCA9IFtzeXMuZXhlY3V0YWJsZSwgIi1tIiwgInB5dGVzdCIsICphLnRhcmdldHMsICItcSIsICItLXRiPXNob3J0IiwgIi1wIiwgIm5vOmNhY2hlcHJvdmlkZXIiLCAiLS1tYXhmYWlsPTEwIiwKICAgICAgICItcmZFIiwgIi0tY29sb3I9bm8iXQppZiBhLms6CiAgICBjbWQgKz0gWyItayIsIGEua10KZW52ID0gZGljdChvcy5lbnZpcm9uLCBQWVRIT05ET05UV1JJVEVCWVRFQ09ERT0iMSIpCiMgSW5zaWRlIGEgc29sdmVyIHdvcmt0cmVlICgvd29ya3NwYWNlLy53TikgbWFrZSB0aGF0IGNvcHkgb2YgdGhlIHBhY2thZ2Ugd2luIG92ZXIgdGhlIGVkaXRhYmxlIGluc3RhbGwgb2YgdGhlIHJvb3QuCmN3ZCA9IG9zLnBhdGgucmVhbHBhdGgob3MuZ2V0Y3dkKCkpCnJvb3QgPSBjd2QKd2hpbGUgcm9vdCAhPSAiLyIgYW5kIG5vdCBvcy5wYXRoLmV4aXN0cyhvcy5wYXRoLmpvaW4ocm9vdCwgIi5naXQiKSk6CiAgICByb290ID0gb3MucGF0aC5kaXJuYW1lKHJvb3QpCmlmIG9zLnBhdGguaXNmaWxlKG9zLnBhdGguam9pbihyb290LCAiLmdpdCIpKTogICAjIGEgZ2l0IHdvcmt0cmVlIGhhcyBhIC5naXQgKmZpbGUqCiAgICBleHRyYSA9IFtwIGZvciBwIGluIChvcy5wYXRoLmpvaW4ocm9vdCwgInNyYyIpLCByb290KSBpZiBvcy5wYXRoLmlzZGlyKHApXQogICAgZW52WyJQWVRIT05QQVRIIl0gPSBvcy5wYXRoc2VwLmpvaW4oZXh0cmEgKyAoW2VudlsiUFlUSE9OUEFUSCJdXSBpZiBlbnYuZ2V0KCJQWVRIT05QQVRIIikgZWxzZSBbXSkpCnRyeToKICAgIHAgPSBzdWJwcm9jZXNzLnJ1bihjbWQsIGNhcHR1cmVfb3V0cHV0PVRydWUsIHRleHQ9VHJ1ZSwgdGltZW91dD1hLnRpbWVvdXQsIGVudj1lbnYpCiAgICBvdXQsIGNvZGUgPSBwLnN0ZG91dCArICgiXG4iICsgcC5zdGRlcnIgaWYgcC5zdGRlcnIuc3RyaXAoKSBlbHNlICIiKSwgcC5yZXR1cm5jb2RlCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkIGFzIGU6CiAgICBvdXQgPSAoZS5zdGRvdXQgb3IgYiIiKS5kZWNvZGUoZXJyb3JzPSJyZXBsYWNlIikgaWYgaXNpbnN0YW5jZShlLnN0ZG91dCwgYnl0ZXMpIGVsc2UgKGUuc3Rkb3V0IG9yICIiKQogICAgcHJpbnQoZiJUSU1FT1VUIGFmdGVyIHthLnRpbWVvdXR9cyAobmFycm93IHRoZSB0YXJnZXQgd2l0aCAtayBvciBhIG5vZGUgaWQpLiBQYXJ0aWFsIG91dHB1dCB0YWlsOiIpCiAgICBwcmludCgiXG4iLmpvaW4ob3V0LnNwbGl0bGluZXMoKVstMjU6XSkpCiAgICBzeXMuZXhpdCgxMjQpCmxpbmVzID0gb3V0LnNwbGl0bGluZXMoKQpzdW1tYXJ5ID0gW2xuIGZvciBsbiBpbiBsaW5lcyBpZiByZS5zZWFyY2gociJcYihwYXNzZWR8ZmFpbGVkfGVycm9yfGVycm9yc3xubyB0ZXN0cyByYW58c2tpcHBlZClcYiIsIGxuKQogICAgICAgICAgIGFuZCBsbi5zdHJpcCgpLnN0YXJ0c3dpdGgoKCI9IiwgIkZBSUxFRCIsICJFUlJPUiIpKSBpcyBGYWxzZV0KdGFpbCA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgcmUubWF0Y2gociJePSsgLioocGFzc2VkfGZhaWxlZHxlcnJvcnxubyB0ZXN0cyByYW4pLiogPSskIiwgbG4pXQpmYWlscyA9IFtsbiBmb3IgbG4gaW4gbGluZXMgaWYgbG4uc3RhcnRzd2l0aCgoIkZBSUxFRCAiLCAiRVJST1IgIikpXQpwcmludChmImV4aXQ9e2NvZGV9IHwgIiArICh0YWlsWy0xXS5zdHJpcCgiPSAiKSBpZiB0YWlsIGVsc2UgKHN1bW1hcnlbLTFdIGlmIHN1bW1hcnkgZWxzZSAibm8gc3VtbWFyeSBsaW5lIikpKQppZiBjb2RlIGluICgwLCA1KToKICAgIGlmIGNvZGUgPT0gNToKICAgICAgICBwcmludCgibm8gdGVzdHMgY29sbGVjdGVkOiBjaGVjayB0aGUgdGFyZ2V0IHBhdGggLyAtayBleHByZXNzaW9uIikKICAgIHN5cy5leGl0KGNvZGUpCmZvciBmIGluIGZhaWxzWzoxNV06CiAgICBwcmludChmWzoyMjBdKQojIHNob3J0IHRyYWNlYmFja3M6IHRoZSAnX19fIHRlc3RfbmFtZSBfX18nIHNlY3Rpb25zLCBjYXBwZWQKYmxvY2tzLCBjdXIgPSBbXSwgW10KZm9yIGxuIGluIGxpbmVzOgogICAgaWYgcmUubWF0Y2gociJeX3szLH0gLisgX3szLH0kIiwgbG4pOgogICAgICAgIGlmIGN1cjoKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgY3VyID0gW2xuXQogICAgZWxpZiBjdXI6CiAgICAgICAgaWYgcmUubWF0Y2gociJeKD0rIHNob3J0IHRlc3Qgc3VtbWFyeXw9KyB3YXJuaW5ncyBzdW1tYXJ5KSIsIGxuKToKICAgICAgICAgICAgYmxvY2tzLmFwcGVuZChjdXIpCiAgICAgICAgICAgIGN1ciA9IFtdCiAgICAgICAgZWxzZToKICAgICAgICAgICAgY3VyLmFwcGVuZChsbikKaWYgY3VyOgogICAgYmxvY2tzLmFwcGVuZChjdXIpCmxpbWl0ID0gNiBpZiBhLmFsbF9mYWlsdXJlcyBlbHNlIDIKZm9yIGIgaW4gYmxvY2tzWzpsaW1pdF06CiAgICBib2R5ID0gW3ggZm9yIHggaW4gYiBpZiB4LnN0cmlwKCldCiAgICBpZiBsZW4oYm9keSkgPiAyODoKICAgICAgICBib2R5ID0gYm9keVs6Nl0gKyBbIiAgICAuLi4iXSArIGJvZHlbLTIxOl0KICAgIHByaW50KCJcbiIuam9pbih4WzoyMDBdIGZvciB4IGluIGJvZHkpKQppZiBsZW4oYmxvY2tzKSA+IGxpbWl0OgogICAgcHJpbnQoZiIuLi4ge2xlbihibG9ja3MpIC0gbGltaXR9IG1vcmUgZmFpbHVyZSBibG9ja3MgKHVzZSAtLWFsbC1mYWlsdXJlcyBvciAtaykiKQppZiBub3QgYmxvY2tzIGFuZCBjb2RlIG5vdCBpbiAoMCwgNSk6CiAgICBwcmludCgiXG4iLmpvaW4obGluZXNbLTMwOl0pKQpzeXMuZXhpdChjb2RlKQo=", "sub_agents/main.yaml": "bmFtZTogY29kZXIKbW9kZWw6IGdlbW1hLTQtMzFiLWl0LXFhdC13NGExNi1jdAppbnN0cnVjdGlvbjogIWluY2x1ZGUgLi4vcHJvbXB0cy9zeXN0ZW0ubWQKZGlzYWxsb3dfdHJhbnNmZXJfdG9fcGFyZW50OiB0cnVlCmRpc2FsbG93X3RyYW5zZmVyX3RvX3BlZXJzOiB0cnVlCnRvb2xzOgogIC0gcnVuX2NvbW1hbmQKICAtIHJlYWRfZmlsZQogIC0gZ2V0X3N0YXR1cwpnZW5lcmF0ZV9jb250ZW50X2NvbmZpZzogIWluY2x1ZGUgLi4vY29uZmlncy9zYW1wbGluZy55YW1sCg==", "sub_agents/reviewer.yaml": "bmFtZTogcmV2aWV3ZXIKbW9kZWw6IGdlbW1hLTQtMzFiLWl0LXFhdC13NGExNi1jdAppbnN0cnVjdGlvbjogIWluY2x1ZGUgLi4vcHJvbXB0cy9yZXZpZXdlci5tZApkaXNhbGxvd190cmFuc2Zlcl90b19wYXJlbnQ6IHRydWUKZGlzYWxsb3dfdHJhbnNmZXJfdG9fcGVlcnM6IHRydWUKdG9vbHM6CiAgLSBydW5fY29tbWFuZAogIC0gcmVhZF9maWxlCiAgLSBnZXRfc3RhdHVzCiAgLSBzdWJtaXRfcGF0Y2gKZ2VuZXJhdGVfY29udGVudF9jb25maWc6ICFpbmNsdWRlIC4uL2NvbmZpZ3MvcmV2aWV3ZXJfc2FtcGxpbmcueWFtbAo=", "sub_agents/setup.yaml": "bmFtZTogc2V0dXAKbW9kZWw6IGdlbW1hLTQtMzFiLWl0LXFhdC13NGExNi1jdAppbnN0cnVjdGlvbjogIWluY2x1ZGUgLi4vcHJvbXB0cy9zZXR1cC5tZApkaXNhbGxvd190cmFuc2Zlcl90b19wYXJlbnQ6IHRydWUKZGlzYWxsb3dfdHJhbnNmZXJfdG9fcGVlcnM6IHRydWUKc2tpbGxzOgogIC0gc2tpbGxzL3Rvb2xraXQKZ2VuZXJhdGVfY29udGVudF9jb25maWc6ICFpbmNsdWRlIC4uL2NvbmZpZ3Mvc2V0dXBfc2FtcGxpbmcueWFtbAo="}}')

if __name__ == '__main__':
    main(RUN_CONFIG, BUNDLES)
