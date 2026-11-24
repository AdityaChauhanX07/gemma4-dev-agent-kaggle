"""Per-task readout of a new arm against all earlier runs of the same tasks, with the reference-fix category.

python3 scratch/tools/r3_vs_history.py PATH/TO/freshswe/tasks.jsonl runs/g4a-eval-31b-r3:bf_pres
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vs_reference as vr  # noqa: E402  (module-level analysis prints are guarded below)

HIST = [("runs/g4a-tpu-31b-ec1", a) for a in ("calib", "bf_ec", "bf_t10ec")] + [
    ("runs/g4a-tpu-31b-ed1", "calib"), ("runs/g4a-tpu-31b-ed1", "bf_ed"), ("runs/g4a-tpu-31b-q1", "calib"),
    ("runs/g4a-tpu-31b-q1", "bf_plus"), ("runs/g4a-eval-31b-x1", "calib"), ("runs/g4a-eval-31b-r2", "bf_ecgr")]


def outcome(run, arm, tid, gold):
    res = {}
    for line in open(os.path.join(run, "results.jsonl")):
        r = json.loads(line)
        if r["bundle"] == arm:
            res[r["instance_id"].replace("fresh:", "")] = r
    r = res.get(tid)
    p = os.path.join(run, "patches", arm, f"{tid}.diff")
    if r is None or not os.path.exists(p):
        return None
    if r["resolved"]:
        return "SOLVED"
    gh, ah = vr.src_hunks(gold["patch"]), vr.src_hunks(open(p, errors="replace").read())
    if not ah:
        return "no source change"
    if not (set(gh) & set(ah)):
        return "wrong file"
    ov = any(a0 <= g1 + 3 and g0 <= a1 + 3 for f in set(gh) & set(ah) for (a0, a1) in ah[f] for (g0, g1) in gh[f])
    return "right region, wrong logic" if ov else "right file, other region"


def main():
    gold = {}
    for line in open(sys.argv[1]):
        r = json.loads(line)
        gold[r["instance_id"]] = r
    run, arm = sys.argv[2].rsplit(":", 1)
    new = {}
    for line in open(os.path.join(run, "results.jsonl")):
        r = json.loads(line)
        if r["bundle"] == arm:
            new[r["instance_id"].replace("fresh:", "")] = r
    tot = collections.Counter()
    for tid in sorted(new):
        hist = [outcome(r, a, tid, gold[tid]) for r, a in HIST]
        hist = [h for h in hist if h]
        k = sum(h == "SOLVED" for h in hist)
        o = outcome(run, arm, tid, gold[tid])
        flag = "  <== NEW SOLVE" if o == "SOLVED" and k == 0 else ("  <== LOST" if o != "SOLVED" and k == len(hist) else "")
        print(f"{tid:22s} history solved {k}/{len(hist)}  new: {o}{flag}   ({new[tid].get('wall_s', 0):.0f} s, {new[tid].get('tool_calls')} calls, err={new[tid].get('error')})")
        tot["new_solved"] += o == "SOLVED"
        tot["expected"] += k / max(len(hist), 1)
    print(f"new arm solved {tot['new_solved']} of {len(new)}; history's average on the same tasks {tot['expected']:.1f}")


if __name__ == "__main__":
    main()
