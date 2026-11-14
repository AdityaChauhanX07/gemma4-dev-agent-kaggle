"""Classify the reference agent's unresolved issue-split tasks: empty patch / wrong file / partial / right files."""
import json, re, glob, os, collections, sys
S = "/tmp/g4a-scratch/"
issue = set(json.load(open(S + "extra/fresh/splits.json"))["issue"])
gold = {}
with open(S + "extra/fresh/tasks.jsonl") as fh:
    for l in fh:
        r = json.loads(l)
        if r["instance_id"] in issue:
            gold[r["instance_id"]] = (set(re.findall(r"^diff --git a/(\S+)", r["patch"], re.M)), r.get("src_lines_changed"))
rows = {}
for n in ("sample_fresh_lite_s1", "sample_fresh_rest_s1"):
    for l in open(S + f"fsbase/baselines/baselines/{n}.jsonl"):
        r = json.loads(l); rows[r["instance_id"]] = r
def files_of(diff):
    fs = set(re.findall(r"^diff --git a/(\S+)", diff, re.M))
    return {f for f in fs if f.endswith(".py") and not re.search(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$", f)}
cat = collections.Counter(); size = collections.defaultdict(list)
for i in sorted(issue):
    r = rows.get(i)
    if not r or r["resolved"]: continue
    g, lines = gold[i]
    p = glob.glob(S + f"fsbase/p/**/{i}.diff", recursive=True)
    diff = open(p[0]).read() if p else ""
    a = files_of(diff) - {f for f in files_of(diff) if "/" not in f and re.match(r"(repro|reproduce|verify|check|debug|scratch)", f)}
    if not diff.strip() or not a: c = "empty_or_scratch_only"
    elif not (a & g): c = "wrong_file"
    elif not g <= a: c = "partial_files"
    else: c = "right_files_wrong_fix"
    cat[c] += 1; size[c].append(lines or 0)
print("unresolved reference-agent issue tasks:", sum(cat.values()))
for c, n in cat.most_common():
    xs = sorted(size[c]); print(f"  {c:22s} {n:3d}  gold lines changed p50={xs[len(xs)//2]}")
