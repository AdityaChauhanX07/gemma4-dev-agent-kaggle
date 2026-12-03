"""CPU smoke test: run g4a/eval_runner.py end to end against the mock model (no GPU, no vLLM).

python tests/smoke_runner.py --policy gold --ids httpx_3672,requests_7433 --bundle submissions/01_budgetfit
Requires the competition data at /kaggle/input/competitions/gemma-4-developer-agent (a Kaggle notebook, or a local copy
at the same path).
"""

import argparse
import asyncio
import base64
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import mock_llm  # noqa: E402
from g4a import eval_runner as R  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="gold")
    ap.add_argument("--script", default=None)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--bundle", action="append", required=True, help="name=path or path")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--model", default="gemma-4-31b-it-qat-w4a16-ct")
    args = ap.parse_args()

    tasks_path = "/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl"
    mock_llm.serve(args.port, policy=args.policy, tasks=tasks_path, script=args.script, delay=args.delay)

    def fake_server(model_name, bundle_dirs):
        from adk_submission import ModelRegistry
        from google.adk.models.lite_llm import LiteLlm
        reg = ModelRegistry()
        reg.register(model_name, LiteLlm(model="openai/mock", api_base=f"http://127.0.0.1:{args.port}/v1",
                                         api_key="EMPTY"))

        class _S:
            def stop(self):
                pass
        return _S(), reg, None

    R.start_server = fake_server
    R.init_sandbox_support()
    bundles = {}
    for spec in args.bundle:
        name, path = spec.split("=", 1) if "=" in spec else (pathlib.Path(spec).name, spec)
        p = ROOT / path
        bundles[name] = {f.relative_to(p).as_posix(): base64.b64encode(f.read_bytes()).decode()
                         for f in sorted(p.rglob("*")) if f.is_file()}
    run_config = {"model": args.model, "tasks": {"ids": args.ids.split(",")},
                  "concurrency": args.concurrency, "time_scale": 1.0, "max_hours": 1.0}
    out = R.OUT / "results.jsonl"
    if out.exists():
        out.unlink()
    dirs = R.materialize_bundles(bundles)
    asyncio.run(R.run_all(run_config, dirs))
    R.summarize()
    if args.policy == "roles":
        print("MOCK LOG:")
        t0 = mock_llm.LOG[0]["t"] if mock_llm.LOG else 0
        for e in mock_llm.LOG:
            print(f"  +{e['t'] - t0:5.2f}s {e['role']:8s} turn={e['turn']} -> {e['reply']}")
    for line in open(out):
        r = json.loads(line)
        print({k: r.get(k) for k in ("bundle", "instance_id", "resolved", "test_exit_code", "tool_calls", "wall_s", "error")})


if __name__ == "__main__":
    main()
