"""Runs where a destructive git command (restore/checkout/stash/reset/clean) followed an edit, and whether the final
submission shrank.  python3 scratch/tools/self_revert.py   (run from the repo root)
"""
import json, glob, os, re, collections
DESTRUCT = re.compile(r"git\s+(restore\s+(?!--staged\s+\S+\s*$)|checkout\s+(--\s+)?\.|checkout\s+--\s|stash(?!\s+list)|reset\s+--hard|reset\s+HEAD\s+--hard|clean\s+-\w*f)")
RUNS = sorted({(os.path.dirname(os.path.dirname(os.path.dirname(p))), p.split("/")[-2]) for p in glob.glob("runs/g4a-*31b*/traces/*/trace_*.json")})
T = collections.Counter(); lost = []; byarm = collections.Counter()
for run, arm in RUNS:
    res = {}
    rp = run + "/results.jsonl"
    if not os.path.exists(rp): continue
    for l in open(rp):
        r = json.loads(l)
        if r["bundle"] == arm: res[r["instance_id"].replace("fresh:", "")] = bool(r["resolved"])
    for p in glob.glob(f"{run}/traces/{arm}/trace_*.json"):
        tid = os.path.basename(p)[6:-5]
        t = json.load(open(p)); seq = []
        for s in t["steps"]:
            if s.get("source") != "agent": continue
            obs = str((s.get("observation") or {}).get("content", ""))
            for tc in s.get("tool_calls") or []:
                seq.append((tc["function_name"], tc.get("arguments", {}), obs))
        T["runs"] += 1
        sizes = [int(m.group(1)) for f, a, o in seq if f == "submit_patch" for m in [re.search(r'"patch_size": (\d+)', o)] if m]
        d_idx = [i for i, (f, a, o) in enumerate(seq) if f == "run_command" and DESTRUCT.search(str(a.get("command", "")))]
        if d_idx:
            T["runs_with_destructive_git"] += 1; byarm[f"{run.split('/')[-1]}:{arm}"] += 1
            first_edit = next((i for i, (f, a, o) in enumerate(seq) if f in ("edit_file", "write_file") and '"status": "ok"' in o), None)
            after_edit = first_edit is not None and any(i > first_edit for i in d_idx)
            if after_edit: T["destructive_after_an_edit"] += 1
            if sizes and max(sizes) > 0 and sizes[-1] < max(sizes) * 0.5 and after_edit:
                T["final_submit_shrank_after_destructive"] += 1
                lost.append((run.split("/")[-1], arm, tid, "resolved" if res.get(tid) else "FAILED", f"max submit {max(sizes)} -> final {sizes[-1]}",
                             [str(seq[i][1].get('command', ''))[:50] for i in d_idx][:2]))
print(dict(T))
print("runs with destructive git per run:arm:", dict(byarm))
print("\nfinal submission shrank after a destructive git command:")
for x in lost: print("  ", x)
