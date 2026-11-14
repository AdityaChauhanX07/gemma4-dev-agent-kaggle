"""Local smoke run of the Budget-Fit variants through the official harness with the gold mock (CPU, dev task)."""
import asyncio, base64, json, pathlib, sys
ROOT = pathlib.Path("/home/user/gemma4-agent")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
import mock_llm  # noqa: E402
from g4a import eval_runner as R  # noqa: E402
mock_llm.serve(8031, policy="gold", tasks="/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl", delay=0.0)
R.init_sandbox_support()
bundles = {}
for name in ("calib", "bf_c36", "bf_think", "bf_reg", "bf_plus"):
    p = ROOT / "bundles" / ("calib_budgetfit" if name == "calib" else name)
    bundles[name] = {f.relative_to(p).as_posix(): base64.b64encode(f.read_bytes()).decode() for f in sorted(p.rglob("*")) if f.is_file()}
cfg = {"model": "gemma-4-31b-it-qat-w4a16-ct", "tasks": {"ids": ["httpx_3672"]}, "concurrency": 2, "time_scale": 1.0,
       "max_hours": 1.0, "external_server": {"url": "http://127.0.0.1:8031/v1", "served": "mock"}}
out = R.OUT / "results.jsonl"
if out.exists(): out.unlink()
asyncio.run(R.run_all(cfg, R.materialize_bundles(bundles)))
rows = [json.loads(x) for x in open(out)]
for r in rows:
    print({k: r.get(k) for k in ("bundle", "instance_id", "resolved", "tool_calls", "error")})
assert len(rows) == 5 and all(r["resolved"] for r in rows), rows
print("Budget-Fit variants smoke OK")
