"""Side-by-side mechanism readout for agent arms on the same tasks (e.g. GPU r2 bf_ecgr vs x1 calib).

python3 scratch/tools/arm_compare.py runs/g4a-eval-31b-x1:calib runs/g4a-eval-31b-r2:bf_ecgr [more run:arm ...]

Per arm: solved, no-source failures, mean wall and tool calls, compactions per run, share of runs whose first
compaction came before any source edit, re-reads after compaction, reads (whole-file) per run, runs where a
budget_warning with <= 5 calls left arrived before any source edit (and whether an edit followed), and paired wins
against the first arm on shared tasks.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_agree import src_lines  # noqa: E402

TEST = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$")
SCRATCH = re.compile(r"repro|verify|debug|check_")


def is_src_edit(f: str, a: dict, obs: str) -> bool:
    if f in ("edit_file", "write_file"):
        p = str(a.get("filepath", ""))
        return '"status": "ok"' in obs and not TEST.search(p) and not SCRATCH.search(p)
    if f == "run_command":
        c = str(a.get("command", ""))
        return "replace(old, new)" in c and '"exit_code": 0' in obs
    return False


def trace_stats(path: str) -> dict:
    t = json.load(open(path))
    prev = None
    n = 0
    first_comp = None
    comps = 0
    first_edit = None
    reads = whole = rereads = 0
    seen = set()
    warn5_before_edit = None
    for s in t["steps"]:
        if s.get("source") != "agent":
            continue
        pt = (s.get("metrics") or {}).get("prompt_tokens")
        if pt is not None and prev is not None and pt < prev * 0.8:
            comps += 1
            if first_comp is None:
                first_comp = n
        if pt is not None:
            prev = pt
        obs = str((s.get("observation") or {}).get("content", ""))
        for tc in s.get("tool_calls") or []:
            n += 1
            f, a = tc["function_name"], tc.get("arguments", {})
            if f == "read_file":
                reads += 1
                whole += a.get("start_line") is None and a.get("end_line") is None
                k = (str(a.get("filepath")), a.get("start_line"), a.get("end_line"))
                if comps and k in seen:
                    rereads += 1
                seen.add(k)
            if first_edit is None and is_src_edit(f, a, obs):
                first_edit = n
            m = re.search(r"Only (\d+) tool call\(s\) remaining", obs)
            if m and int(m.group(1)) <= 5 and first_edit is None and warn5_before_edit is None:
                warn5_before_edit = n
    return dict(calls=n, comps=comps, comp_before_edit=first_comp is not None and (first_edit is None or first_comp < first_edit),
                reads=reads, whole=whole, rereads=rereads, first_edit=first_edit, warn5=warn5_before_edit)


def arm_rows(run: str, arm: str) -> dict:
    res = {}
    for line in open(os.path.join(run, "results.jsonl")):
        r = json.loads(line)
        if r["bundle"] == arm:
            res[r["instance_id"].replace("fresh:", "")] = r
    rows = {}
    for p in glob.glob(os.path.join(run, "traces", arm, "trace_*.json")):
        tid = os.path.basename(p)[6:-5]
        r = res.get(tid, {})
        st = trace_stats(p)
        st.update(ok=bool(r.get("resolved")), wall=float(r.get("wall_s") or 0), err=r.get("error"),
                  nosrc=not src_lines(os.path.join(run, "patches", arm, f"{tid}.diff")))
        rows[tid] = st
    return rows


def main() -> None:
    specs = [a.rsplit(":", 1) for a in sys.argv[1:]]
    data = {f"{os.path.basename(r)}:{a}": arm_rows(r, a) for r, a in specs}
    shared = sorted(set.intersection(*(set(v) for v in data.values())))
    print(f"{len(shared)} shared tasks")
    hdr = ("arm", "solved", "no-src", "wall", "calls", "comps/run", "comp<edit", "rereads", "reads", "whole", "warn5<edit", "->edit")
    print("{:24s} {:>6s} {:>6s} {:>6s} {:>6s} {:>9s} {:>9s} {:>7s} {:>6s} {:>6s} {:>10s} {:>6s}".format(*hdr))
    for name, rows in data.items():
        rs = [rows[t] for t in shared]
        k = len(rs) or 1
        w5 = [r for r in rs if r["warn5"] is not None]
        print("{:24s} {:6d} {:6d} {:6.0f} {:6.1f} {:9.2f} {:8.0%} {:7.2f} {:6.1f} {:6.1f} {:10d} {:6d}".format(
            name, sum(r["ok"] for r in rs), sum((not r["ok"]) and r["nosrc"] for r in rs), sum(r["wall"] for r in rs) / k,
            sum(r["calls"] for r in rs) / k, sum(r["comps"] for r in rs) / k, sum(r["comp_before_edit"] for r in rs) / k,
            sum(r["rereads"] for r in rs) / k, sum(r["reads"] for r in rs) / k, sum(r["whole"] for r in rs) / k,
            len(w5), sum(1 for r in w5 if r["first_edit"] is not None)))
    names = list(data)
    base = data[names[0]]
    for name in names[1:]:
        other = data[name]
        a_only = [t for t in shared if base[t]["ok"] and not other[t]["ok"]]
        b_only = [t for t in shared if other[t]["ok"] and not base[t]["ok"]]
        print(f"paired {names[0]} only {a_only}; {name} only {b_only}")
        errs = {t: other[t]["err"] for t in shared if other[t]["err"]}
        if errs:
            print(f"  {name} errors: {errs}")


if __name__ == "__main__":
    main()
