"""When the first compaction hits relative to the first source edit, and reads per run, by run outcome.

python3 scratch/tools/compaction_timing.py   (run from the repo root)
"""
import json, glob, os, re, collections, sys, io, contextlib, statistics
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from patch_agree import src_lines
RUNS = [("runs/g4a-tpu-31b-q1", "calib"), ("runs/g4a-eval-31b-x1", "calib"), ("runs/g4a-tpu-31b-ed1", "calib"), ("runs/g4a-tpu-31b-ed1", "bf_ed")]
TEST = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$")
rows = collections.defaultdict(list)
for run, arm in RUNS:
    res = {}
    for l in open(run + "/results.jsonl"):
        r = json.loads(l)
        if r["bundle"] == arm: res[r["instance_id"].replace("fresh:", "")] = bool(r["resolved"])
    for p in glob.glob(f"{run}/traces/{arm}/trace_*.json"):
        tid = os.path.basename(p)[6:-5]; ok = res.get(tid, False)
        t = json.load(open(p)); prev = None; first_comp = None; n = 0; first_edit = None; whole = 0; reads = 0
        for s in t["steps"]:
            if s.get("source") != "agent": continue
            pt = (s.get("metrics") or {}).get("prompt_tokens")
            if pt is not None and prev is not None and pt < prev * 0.8 and first_comp is None: first_comp = n
            if pt is not None: prev = pt
            obs = str((s.get("observation") or {}).get("content", ""))
            for tc in s.get("tool_calls") or []:
                n += 1; f = tc["function_name"]; a = tc.get("arguments", {})
                if f == "read_file":
                    reads += 1; whole += a.get("start_line") is None and a.get("end_line") is None
                if first_edit is None and f in ("edit_file", "write_file") and '"status": "ok"' in obs and not TEST.search(str(a.get("filepath", ""))) and not re.search(r"repro|verify|debug", str(a.get("filepath", ""))):
                    first_edit = n
        nosrc = not src_lines(f"{run}/patches/{arm}/{tid}.diff")
        cls = "solved" if ok else ("no source change" if nosrc else "wrong patch")
        rows[cls].append(dict(fc=first_comp, fe=first_edit, whole=whole, reads=reads))
for cls, rs in rows.items():
    fc = [r["fc"] for r in rs if r["fc"] is not None]
    before_edit = sum(1 for r in rs if r["fc"] is not None and (r["fe"] is None or r["fc"] < r["fe"]))
    print(f"{cls:17s} runs {len(rs):3d}: first compaction at call p50 {statistics.median(fc) if fc else '-'}; compaction before first source edit in {before_edit} runs ({before_edit/len(rs):.0%}); "
          f"reads/run {sum(r['reads'] for r in rs)/len(rs):.1f}, whole-file reads/run {sum(r['whole'] for r in rs)/len(rs):.1f}")
