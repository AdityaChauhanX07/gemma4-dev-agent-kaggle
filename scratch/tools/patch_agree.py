"""Per-task agreement of source-only patches across six runs of the 25 q1 tasks (right vs wrong patches).

python3 scratch/tools/patch_agree.py   (run from the repo root)
"""
import json, os, re, itertools, collections
RUNS = {"q1:calib": "runs/g4a-tpu-31b-q1/patches/calib", "x1:calib": "runs/g4a-eval-31b-x1/patches/calib",
        "ed1:calib": "runs/g4a-tpu-31b-ed1/patches/calib", "q1:bf_plus": "runs/g4a-tpu-31b-q1/patches/bf_plus",
        "x1:bfx2": "runs/g4a-eval-31b-x1/patches/bfx2", "ed1:bf_ed": "runs/g4a-tpu-31b-ed1/patches/bf_ed"}
RES = {"q1": "runs/g4a-tpu-31b-q1", "x1": "runs/g4a-eval-31b-x1", "ed1": "runs/g4a-tpu-31b-ed1"}
res = {}
for rn, p in RES.items():
    for l in open(p + "/results.jsonl"):
        r = json.loads(l); res[(f"{rn}:{r['bundle']}", r["instance_id"].replace("fresh:", ""))] = bool(r["resolved"])
JUNK = re.compile(r"(^|/)(repro|reproduce|reproduction|verify|test_|debug|check_|tmp|scratch)[^/]*\.py$|(^|/)tests?/")
def src_lines(path):
    if not os.path.exists(path): return None
    s = open(path, errors="replace").read()
    out, f, new = set(), None, False
    for line in s.splitlines():
        if line.startswith("diff --git"): f, new = None, False; continue
        if line.startswith("new file mode"): new = True; continue
        if line.startswith("+++ "):
            f = line[6:] if line.startswith("+++ b/") else None
            if f and (JUNK.search(f) or (new and not f.endswith(".py"))): f = None
            continue
        if line.startswith("--- "): continue
        if f and line[:1] in "+-" and line[1:].strip():
            out.add((f, line[0], re.sub(r"\s+", " ", line[1:].strip())))
    return out
def jac(a, b): return len(a & b) / max(1, len(a | b))


def main() -> None:
    tasks = sorted(    {t for (_, t) in res if t in {os.path.basename(x)[:-5] for x in os.listdir(RUNS["q1:calib"])}})
    summ = collections.Counter()
    for t in tasks:
        pats = {a: src_lines(f"{d}/{t}.diff") for a, d in RUNS.items()}
        ok = {a: res.get((a, t)) for a in RUNS}
        n_ok = sum(1 for a in RUNS if ok[a])
        if n_ok in (0, 6): continue
        files = {a: sorted({f for f, _, _ in (pats[a] or set())}) for a in RUNS}
        print(f"== {t}  solved {n_ok}/6")
        for a in RUNS:
            p = pats[a]
            print(f"   {a:11s} {'OK ' if ok[a] else 'bad'} src_lines={len(p) if p is not None else 'NA':>4} files={files[a]}")
        R = [a for a in RUNS if ok[a] and pats[a]]; W = [a for a in RUNS if not ok[a] and pats[a]]
        rr = [jac(pats[a], pats[b]) for a, b in itertools.combinations(R, 2)]
        ww = [jac(pats[a], pats[b]) for a, b in itertools.combinations(W, 2)]
        rw = [jac(pats[a], pats[b]) for a in R for b in W]
        f = lambda v: f"{sum(v)/len(v):.2f}" if v else " -- "
        print(f"   mean Jaccard right-right {f(rr)}  wrong-wrong {f(ww)}  right-wrong {f(rw)}")


if __name__ == "__main__":
    main()
