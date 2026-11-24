"""Classify every failed run on the hidden-like tasks against the reference fix (FreshSWE tasks.jsonl): no source
change, wrong file, right file but different region, right region with wrong logic, right region but missed files.

python3 scratch/tools/vs_reference.py PATH/TO/freshswe/tasks.jsonl   (run from the repo root; tasks.jsonl from the
moshegolderson/freshswe-py dataset, not stored in this repo)
"""
import json, os, re, sys, glob, collections, ast, io, contextlib
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from patch_agree import src_lines
gold = {}
if __name__ == "__main__":
    for line in open(sys.argv[1]):
        r = json.loads(line); gold[r["instance_id"]] = r
def hunks(diff, only_files=None):
    """{file: [(start,end) old-line ranges touched]}"""
    out = collections.defaultdict(list); f = None
    for line in diff.splitlines():
        if line.startswith("+++ "): f = line[6:] if line.startswith("+++ b/") else None
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", line)
        if m and f:
            s = int(m.group(1)); n = int(m.group(2) or 1)
            out[f].append((s, s + max(n, 1) - 1))
    return out
TEST = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$")
SCRATCH = re.compile(r"(^|/)(repro|reproduce|reproduction|verify|debug|check_|test_fix|tmp)[^/]*\.py$")
def src_hunks(diff):
    h = hunks(diff)
    return {f: v for f, v in h.items() if not TEST.search(f) and not SCRATCH.search(f) and f.endswith(".py")}
def main() -> None:
    global TASKS
    RUNS = [("runs/g4a-tpu-31b-ec1", a) for a in ("calib", "bf_ec", "bf_t10ec")] + [("runs/g4a-tpu-31b-ed1", "calib"), ("runs/g4a-tpu-31b-ed1", "bf_ed"), ("runs/g4a-tpu-31b-q1", "calib"), ("runs/g4a-tpu-31b-q1", "bf_plus"), ("runs/g4a-eval-31b-x1", "calib"), ("runs/g4a-eval-31b-r2", "bf_ecgr")]
    cat = collections.Counter(); per_task = collections.defaultdict(collections.Counter); examples = collections.defaultdict(list)
    for run, arm in RUNS:
        res = {}
        for l in open(run + "/results.jsonl"):
            r = json.loads(l)
            if r["bundle"] == arm: res[r["instance_id"].replace("fresh:", "")] = r
        for tid, r in res.items():
            if tid not in gold: continue
            p = f"{run}/patches/{arm}/{tid}.diff"
            if not os.path.exists(p): continue
            g = gold[tid]; gh = src_hunks(g["patch"]); ah = src_hunks(open(p, errors="replace").read())
            gf, af = set(gh), set(ah)
            if r["resolved"]:
                k = "SOLVED"
            elif not af:
                k = "no source change"
            elif not (gf & af):
                k = "wrong file(s) only"
            else:
                overlap = any(a0 <= g1 + 3 and g0 <= a1 + 3 for f in gf & af for (a0, a1) in ah[f] for (g0, g1) in gh[f])
                missed = gf - af
                if not overlap: k = "right file, different region"
                elif missed: k = "right region, but missed other gold file(s)"
                else: k = "right region, wrong/incomplete logic"
            cat[k] += 1; per_task[tid][k] += 1
            if k.startswith("right region"): examples[tid].append(f"{run.split('/')[-1]}:{arm}")
    print("all runs on hidden-like tasks:", sum(cat.values()))
    for k, v in cat.most_common(): print(f"  {v:4d}  {k}")
    fails = sum(v for k, v in cat.items() if k != "SOLVED")
    print(f"failures {fails}; of those right-region {sum(v for k, v in cat.items() if k.startswith('right region'))}")
    print("\ngold size of tasks never solved vs sometimes solved:")
    for tid, c in sorted(per_task.items(), key=lambda x: -x[1]["SOLVED"]):
        g = gold[tid]
        print(f"  {tid:22s} solved {c['SOLVED']}/{sum(c.values())}  gold files {len(src_hunks(g['patch']))} lines {str(g['src_lines_changed']):>4s}  f2p {str(g['f2p_count']):>3s}  | " + ", ".join(f"{k[:22]}={v}" for k, v in c.items() if k != 'SOLVED'))


if __name__ == "__main__":
    main()
