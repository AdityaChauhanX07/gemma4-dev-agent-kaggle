"""Simulate two attempts per task from six real runs: keep attempt 1 unless it changed no source.

python3 scratch/tools/sim_two_attempts.py   (run from the repo root)
"""
import json, os, sys, itertools, collections, io, contextlib
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from patch_agree import src_lines
RUNS = {"q1:calib": ("runs/g4a-tpu-31b-q1", "calib"), "x1:calib": ("runs/g4a-eval-31b-x1", "calib"),
        "ed1:calib": ("runs/g4a-tpu-31b-ed1", "calib"), "q1:bf_plus": ("runs/g4a-tpu-31b-q1", "bf_plus"),
        "x1:bfx2": ("runs/g4a-eval-31b-x1", "bfx2"), "ed1:bf_ed": ("runs/g4a-tpu-31b-ed1", "bf_ed")}
ok, has = {}, {}
tasks = set()
for a, (run, b) in RUNS.items():
    for l in open(run + "/results.jsonl"):
        r = json.loads(l)
        if r["bundle"] != b: continue
        t = r["instance_id"].replace("fresh:", "")
        ok[a, t] = bool(r["resolved"])
        p = src_lines(f"{run}/patches/{b}/{t}.diff")
        has[a, t] = bool(p)
        tasks.add(t)
q1t = sorted(t for t in tasks if ("q1:calib", t) in ok)
def single(a): return sum(ok[a, t] for t in q1t)
def pick(a, b):  # attempt 1 = a; use b only if a changed no source
    return sum((ok[a, t] if has[a, t] else ok[b, t]) for t in q1t)
def oracle(a, b): return sum(ok[a, t] or ok[b, t] for t in q1t)
cal = ["q1:calib", "x1:calib", "ed1:calib"]
print(f"{len(q1t)} tasks")
for grp, arms in (("calib x calib", cal), ("all 6 runs", list(RUNS))):
    pairs = list(itertools.permutations(arms, 2))
    s1 = sum(single(a) for a, b in pairs) / len(pairs)
    sp = sum(pick(a, b) for a, b in pairs) / len(pairs)
    so = sum(oracle(a, b) for a, b in pairs) / len(pairs)
    print(f"{grp:14s}: single {s1:.2f}  | 2 attempts, 'empty -> other' rule {sp:.2f} (+{sp-s1:.2f}) | perfect pick {so:.2f} (+{so-s1:.2f})  [{len(pairs)} ordered pairs]")
# per-task view of where the rule helps
gain = collections.Counter()
for a, b in itertools.permutations(list(RUNS), 2):
    for t in q1t:
        if not has[a, t] and ok[b, t]: gain[t] += 1
print("tasks rescued by the rule (count over 30 ordered pairs):", dict(gain))
print("no-source runs per arm:", {a: sum(not has[a, t] for t in q1t) for a in RUNS})
