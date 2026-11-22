#!/usr/bin/env python3
"""Readout for the bf_ed test: garbled edit_file/write_file episodes and the run_command fallback, per arm.

python3 scratch/tools/ed1_report.py runs/g4a-tpu-31b-ed1 [armA armB]

A garbled call is one ADK rejects with "mandatory input parameters are not present" (the parser dropped an argument).
An episode is a run of consecutive garbled calls; it "recovers" when a later call edits the file (edit_file or
write_file ok, or a run_command whose output shows the fallback script's "edited" or a cat heredoc to a source file).
"""

from __future__ import annotations

import collections
import glob
import json
import os
import sys

MAL = "mandatory input parameters are not present"


def load_results(run: str) -> dict:
    res = {}
    for line in open(os.path.join(run, "results.jsonl")):
        r = json.loads(line)
        res[(r["bundle"], r["instance_id"])] = r
    return res


def calls_of(path: str) -> list[dict]:
    t = json.load(open(path))
    out = []
    for s in t["steps"]:
        if s.get("source") != "agent":
            continue
        obs = str((s.get("observation") or {}).get("content", ""))
        for tc in s.get("tool_calls") or []:
            args = tc.get("arguments", {})
            out.append(dict(fn=tc["function_name"], key=json.dumps(args, sort_keys=True), args=args, obs=obs,
                            garbled=MAL in obs))
    return out


def is_fallback(c: dict) -> bool:
    cmd = str(c["args"].get("command", "")) if c["fn"] == "run_command" else ""
    return ("pathlib" in cmd and "replace(old, new)" in cmd) or ("cat >" in cmd and "<<'EOF'" in cmd)


def is_py_edit(c: dict) -> bool:
    """The rule's python3 replace script (a source edit), as opposed to a cat heredoc (mostly repro scripts)."""
    return c["fn"] == "run_command" and "replace(old, new)" in str(c["args"].get("command", ""))


def edit_ok(c: dict) -> bool:
    if c["fn"] in ("edit_file", "write_file"):
        return '"status": "ok"' in c["obs"]
    if c["fn"] == "run_command" and is_fallback(c):
        return '"exit_code": 0' in c["obs"] or "edited" in c["obs"]
    return False


def main() -> None:
    run = sys.argv[1]
    res = load_results(run)
    arms = sys.argv[2:] or sorted({b for b, _ in res})
    per = {}
    for arm in arms:
        rows = []
        for p in sorted(glob.glob(os.path.join(run, "traces", arm, "trace_*.json"))):
            tid = os.path.basename(p)[6:-5]
            cs = calls_of(p)
            eps = []
            i = 0
            while i < len(cs):
                if cs[i]["garbled"]:
                    j = i
                    while j + 1 < len(cs) and cs[j + 1]["garbled"]:
                        j += 1
                    rest = cs[j + 1:]
                    nxt = rest[0] if rest else None
                    eps.append(dict(start=i, length=j - i + 1,
                                    identical=sum(1 for k in range(i + 1, j + 1) if cs[k]["key"] == cs[i]["key"]),
                                    next_fn=(nxt["fn"] + (" (fallback)" if is_fallback(nxt) else "")) if nxt else "END",
                                    fallback_ok=any(is_fallback(c) and edit_ok(c) for c in rest[:3]),
                                    recovered=any(edit_ok(c) for c in rest)))
                    i = j + 1
                else:
                    i += 1
            r = res.get((arm, tid), {})
            rows.append(dict(tid=tid, res=bool(r.get("resolved")), err=r.get("error"), wall=r.get("wall_s", 0.0),
                             calls=r.get("tool_calls", 0), steps=len(cs), eps=eps,
                             fallbacks=sum(1 for c in cs if is_fallback(c)),
                             fallback_ok=sum(1 for c in cs if is_fallback(c) and edit_ok(c)),
                             py_edits=sum(1 for c in cs if is_py_edit(c)),
                             py_ok=sum(1 for c in cs if is_py_edit(c) and edit_ok(c)),
                             ends_in_loop=bool(cs) and cs[-1]["garbled"]))
        per[arm] = {x["tid"]: x for x in rows}
        n = len(rows)
        e_tasks = [x for x in rows if x["eps"]]
        all_eps = [e for x in rows for e in x["eps"]]
        print(f"== {arm}: n={n} solved={sum(x['res'] for x in rows)} mean_wall={sum(x['wall'] for x in rows) / max(n, 1):.0f}s "
              f"errors={collections.Counter(str(x['err'])[:40] for x in rows if x['err'])}")
        print(f"   tasks with garbled episodes {len(e_tasks)}; episodes {len(all_eps)}; garbled calls "
              f"{sum(e['length'] for e in all_eps)}; identical resends {sum(e['identical'] for e in all_eps)}; "
              f"longest {max([e['length'] for e in all_eps] or [0])}; episodes recovered {sum(e['recovered'] for e in all_eps)}; "
              f"runs ending in a garbled loop {sum(x['ends_in_loop'] for x in rows)}")
        print(f"   fallback-style scripts run {sum(x['fallbacks'] for x in rows)} (ok {sum(x['fallback_ok'] for x in rows)}); "
              f"of these python edit scripts {sum(x['py_edits'] for x in rows)} (ok {sum(x['py_ok'] for x in rows)}), "
              f"used in tasks without a garbled episode: {[x['tid'] for x in rows if x['py_edits'] and not x['eps']]}; "
              f"the rest are cat heredocs (mostly repro scripts; a nonzero exit there is the bug reproducing)")
        for x in e_tasks:
            print(f"     {x['tid']:24s} res={int(x['res'])} " + "; ".join(
                f"len={e['length']} same={e['identical']} -> {e['next_fn']}{' fb_ok' if e['fallback_ok'] else ''}"
                f"{'' if e['recovered'] else ' NOT_RECOVERED'}" for e in x["eps"]))
    if len(arms) == 2:
        a, b = arms
        shared = sorted(set(per[a]) & set(per[b]))
        aw = [t for t in shared if per[a][t]["res"] and not per[b][t]["res"]]
        bw = [t for t in shared if per[b][t]["res"] and not per[a][t]["res"]]
        print(f"paired on {len(shared)}: {a} only {aw}; {b} only {bw}; both {sum(per[a][t]['res'] and per[b][t]['res'] for t in shared)}")


if __name__ == "__main__":
    main()
