"""Offline selection study on an eval run with several bundles per task. Usage: offline_sel.py RUN_DIR [bundles...]"""
import itertools, json, pathlib, re, sys, collections
run = pathlib.Path(sys.argv[1]); bundles = sys.argv[2:] or None
rows = [json.loads(l) for l in open(run / "results.jsonl")]
by = collections.defaultdict(dict)
for r in rows:
    if r.get("rerun"): continue
    by[r["instance_id"]][r["bundle"]] = r
bundles = bundles or sorted({r["bundle"] for r in rows})

def parse(diff):
    files, added, removed = set(), set(), set()
    cur = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            cur = line[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
            files.add(cur)
        elif line.startswith("+") and not line.startswith("+++"):
            s = re.sub(r"\s+", " ", line[1:]).strip()
            if s: added.add((cur, s))
        elif line.startswith("-") and not line.startswith("---"):
            s = re.sub(r"\s+", " ", line[1:]).strip()
            if s: removed.add((cur, s))
    return files, added, removed

def sim(a, b):
    (fa, aa, ra), (fb, ab, rb) = a, b
    if not fa or not fb: return 0.0
    if aa or ab:
        u = aa | ab
        return len(aa & ab) / len(u) if u else 0.0
    u = ra | rb
    return len(ra & rb) / len(u) if u else 0.0

tasks = sorted(t for t in by if all(b in by[t] for b in bundles))
cand = {}
for t in tasks:
    for b in bundles:
        p = run / "patches" / b / f"{t}.diff"
        d = p.read_text(errors="replace") if p.exists() else ""
        cand[t, b] = parse(d)
res = lambda t, b: bool(by[t][b]["resolved"])
print(f"{len(tasks)} tasks, bundles {bundles}")
for b in bundles:
    print(f"  single {b}: {sum(res(t,b) for t in tasks)}")
print(f"  oracle: {sum(any(res(t,b) for b in bundles) for t in tasks)}")
# medoid (consensus) selection: highest mean similarity to the other non-empty candidates; ties -> bundle order
def medoid(t, order):
    ne = [b for b in order if cand[t, b][0]]
    if not ne: return order[0]
    if len(ne) == 1: return ne[0]
    score = {b: sum(sim(cand[t, b], cand[t, o]) for o in ne if o != b) / (len(ne) - 1) for b in ne}
    best = max(score.values())
    return [b for b in ne if score[b] == best][0]
for order in itertools.permutations(bundles):
    print(f"  medoid (ties {order[0]}): {sum(res(t, medoid(t, list(order))) for t in tasks)}")
# smallest non-empty patch
def smallest(t):
    ne = [b for b in bundles if cand[t, b][0]]
    return min(ne, key=lambda b: len(cand[t, b][1]) + len(cand[t, b][2])) if ne else bundles[0]
print(f"  smallest non-empty: {sum(res(t, smallest(t)) for t in tasks)}")
# agreement analysis
print("\n per task: resolved flags, pairwise similarity, files")
agree_res, agree_unres = [], []
for t in tasks:
    flags = "".join("R" if res(t, b) else ("." if cand[t, b][0] else "0") for b in bundles)
    sims = [f"{sim(cand[t,a],cand[t,b]):.2f}" for a, b in itertools.combinations(bundles, 2)]
    print(f"  {t:28s} {flags}  sims {' '.join(sims)}  files {[len(cand[t,b][0]) for b in bundles]}  medoid={medoid(t, bundles)}")
