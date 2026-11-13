import importlib.util, json, sys
sys.path.insert(0, "/home/user/gemma4-agent/tools")
import mock_llm
mock_llm.serve(8000, policy="roles", tasks="/kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl",
               script="/home/user/gemma4-agent/tests/script_l1r_ed.json", delay=0.0)
spec = importlib.util.spec_from_file_location("k", "/home/user/gemma4-agent/kaggle/g4a-tpu-dry/run.py")
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
scale = k.calibrate(k.CONCURRENCY)
k.run_eval(scale)
k.save()
print("CAL", json.dumps(k.RES["stages"].get("calibration")))
rows = [json.loads(x) for x in open("/kaggle/working/results.jsonl")]
print("ROWS", [(r["bundle"], r["instance_id"], r["resolved"], r.get("tool_calls"), r.get("error")) for r in rows])
