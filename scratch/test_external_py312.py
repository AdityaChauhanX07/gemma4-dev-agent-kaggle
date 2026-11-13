"""External-server mode: run_all against an already running OpenAI-compatible server (the mock model)."""
import asyncio
import base64
import json
import pathlib
import sys

ROOT = pathlib.Path("/home/user/gemma4-agent")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import mock_llm  # noqa: E402
from g4a import eval_runner as R  # noqa: E402

mock_llm.serve(8021, policy="roles", tasks="/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl",
               script=str(ROOT / "tests/script_l1r_ed.json"), delay=0.0)
R.init_sandbox_support()
R.PYTHONS["cp313"] = pathlib.Path("/usr/local/bin/python3.13")   # local rig: no real 3.13 tarball
p = ROOT / "bundles/l1r_31b_t512_m6_ed2"
bundles = {"ext": {f.relative_to(p).as_posix(): base64.b64encode(f.read_bytes()).decode() for f in sorted(p.rglob("*")) if f.is_file()}}
cfg = {"model": "gemma-4-31b-it-qat-w4a16-ct", "tasks": {"ids": ["httpx_3672"]}, "concurrency": 1, "time_scale": 1.0,
       "max_hours": 1.0, "external_server": {"url": "http://127.0.0.1:8021/v1", "served": "mock"}}
out = R.OUT / "results.jsonl"
if out.exists():
    out.unlink()
asyncio.run(R.run_all(cfg, R.materialize_bundles(bundles)))
rows = [json.loads(x) for x in open(out)]
print({k: rows[0].get(k) for k in ("bundle", "instance_id", "resolved", "tool_calls", "error")})
assert rows[0]["resolved"], rows[0]
print("external-server mode OK")
