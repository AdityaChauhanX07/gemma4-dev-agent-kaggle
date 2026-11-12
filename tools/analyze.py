#!/usr/bin/env python3
"""Fetch and analyze eval-kernel outputs.

python3 tools/analyze.py fetch SLUG            download kernel output into runs/SLUG/
python3 tools/analyze.py report SLUG [--scale S] [--tasks 120] [--startup-min 15] [--setup-s 35]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import pathlib
import statistics as st
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def fetch(slug: str) -> pathlib.Path:
    d = RUNS / slug
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, KAGGLE_API_TOKEN="dummy")
    r = subprocess.run(["kaggle", "kernels", "output", f"adityachauhanx/{slug}", "-p", str(d), "-o"],
                       capture_output=True, text=True, env=env)
    print((r.stdout + r.stderr).strip()[-400:])
    return d


def category(err: str | None, resolved: bool) -> str:
    if resolved:
        return "resolved"
    e = (err or "").lower()
    if not e:
        return "wrong_patch"
    for key, cat in (("session timeout", "timeout"), ("without calling submit_patch", "no_patch"),
                     ("tool call budget", "tool_budget"), ("turns budget", "turn_budget"),
                     ("failed to apply", "patch_apply_fail"), ("contextwindow", "context_overflow"),
                     ("runner:", "runner_error"), ("sandbox execution error", "sandbox_error")):
        if key in e:
            return cat
    return "other_error"


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


def report(slug: str, scale: float, n_tasks: int, startup_min: float, setup_s: float) -> None:
    d = RUNS / slug
    rows = [json.loads(x) for x in open(d / "results.jsonl")] if (d / "results.jsonl").exists() else []
    if not rows:
        print("no results.jsonl")
        return
    cfg = json.loads((d / "run_config.json").read_text()) if (d / "run_config.json").exists() else {}
    scale = scale or float(cfg.get("time_scale", 1.0))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["bundle"]].append(r)
    tok = {}
    for tr in glob.glob(str(d / "traces" / "*" / "*.json")):
        b = pathlib.Path(tr).parts[-2]
        try:
            j = json.load(open(tr))
        except Exception:  # noqa: BLE001
            continue
        fm = j.get("final_metrics") or {}
        iid = pathlib.Path(tr).stem.replace("trace_", "")
        tok[(b, iid)] = (fm.get("total_completion_tokens") or 0, fm.get("total_prompt_tokens") or 0,
                         sum(1 for s in j.get("steps", []) if s.get("source") == "agent"))
    print(f"run {slug}: {len(rows)} results | config {cfg.get('concurrency')} concurrent, time_scale {scale}")
    print(f"{'bundle':16s} {'n':>3s} {'solved':>6s} {'rate':>6s} {'wall_mean':>9s} {'wall_p90':>8s} "
          f"{'~seq_mean':>9s} {'~120task_h':>10s} {'out_tok':>8s} {'llm_steps':>9s}  failures")
    for b, rs in by.items():
        n = len(rs)
        solved = sum(1 for r in rs if r.get("resolved"))
        walls = [float(r.get("wall_s") or 0) for r in rs]
        seq = [w / scale for w in walls]   # rough sequential-equivalent agent time
        hours = (startup_min * 60 + n_tasks * (st.mean(seq) + setup_s)) / 3600 if seq else 0
        cats = collections.Counter(category(r.get("error"), bool(r.get("resolved"))) for r in rs)
        toks = [tok[(b, r["instance_id"])] for r in rs if (b, r["instance_id"]) in tok]
        out_tok = st.mean(t[0] for t in toks) if toks else 0
        steps = st.mean(t[2] for t in toks) if toks else 0
        print(f"{b:16s} {n:3d} {solved:6d} {solved / max(1, n):6.1%} {st.mean(walls):9.0f} {pct(walls, .9):8.0f} "
              f"{st.mean(seq):9.0f} {hours:10.1f} {out_tok:8.0f} {steps:9.1f}  "
              + ", ".join(f"{k}={v}" for k, v in cats.most_common() if k != "resolved"))
    bundles = list(by)
    res = {(r["bundle"], r["instance_id"]): bool(r.get("resolved")) for r in rows}
    tasks = sorted({r["instance_id"] for r in rows})
    if len(bundles) > 1:
        print("\npaired (row beats column / column beats row) on shared tasks:")
        for a in bundles:
            for b in bundles:
                if a < b:
                    shared = [t for t in tasks if (a, t) in res and (b, t) in res]
                    aw = sum(1 for t in shared if res[(a, t)] and not res[(b, t)])
                    bw = sum(1 for t in shared if res[(b, t)] and not res[(a, t)])
                    both = sum(1 for t in shared if res[(a, t)] and res[(b, t)])
                    print(f"  {a} vs {b}: {aw} / {bw}  (both {both}, shared {len(shared)})")
        union = sum(1 for t in tasks if any(res.get((b, t)) for b in bundles))
        print(f"  oracle union of all bundles: {union}/{len(tasks)}")
    print("\nper task:", " ".join(f"{t}:" + "".join("X" if res.get((b, t)) else "." for b in bundles) for t in tasks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "report"])
    ap.add_argument("slug")
    ap.add_argument("--scale", type=float, default=0.0)
    ap.add_argument("--tasks", type=int, default=120)
    ap.add_argument("--startup-min", type=float, default=15)
    ap.add_argument("--setup-s", type=float, default=35)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.slug)
    else:
        report(a.slug, a.scale, a.tasks, a.startup_min, a.setup_s)
