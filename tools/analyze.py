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
    rows = list({(r["bundle"], r["instance_id"]): r for r in rows}.values())   # a freeze re-run replaces its row
    hangs = json.loads((d / "hangs.json").read_text()) if (d / "hangs.json").exists() else []
    if hangs:
        print(f"vLLM freezes: {hangs}")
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


def behavior(slug: str) -> None:
    """Per-bundle behavior stats from traces: toolkit install, whole-suite pytest, tokens/step, edits, patch size."""
    import re
    base = RUNS / slug
    rows = {(r["bundle"], r["instance_id"]): r for r in map(json.loads, open(base / "results.jsonl"))}
    for bdir in sorted((base / "traces").iterdir()):
        stats = collections.defaultdict(list)
        for f in sorted(bdir.glob("trace_*.json")):
            task = f.stem[len("trace_"):]
            d = json.loads(f.read_text())
            calls = [tc for s_ in d["steps"] for tc in (s_.get("tool_calls") or [])]
            names = [c["function_name"] for c in calls]
            cmds = [str((c.get("arguments") or {}).get("command", "")) for c in calls if c["function_name"] == "run_command"]
            outs = [(s_.get("metrics") or {}).get("completion_tokens") or 0 for s_ in d["steps"] if s_["source"] == "agent"]
            outs = [o for o in outs if o]
            stats["install"].append(any(n == "run_skill_script" for n in names))
            stats["suite"].append(any(re.search(r"pytest(\s+-\S+)*\s*($|\||;|&)", c) or re.search(r"pytest\s+tests/?\s*($|\|)", c)
                                      for c in cmds))
            stats["edits"].append(sum(1 for n in names if n in ("edit_file", "write_file")))
            stats["calls"].append(len(names))
            stats["out_per_step"].append(sum(outs) / max(1, len(outs)))
            stats["max_out"].append(max(outs or [0]))
            r = rows.get((bdir.name, task), {})
            stats["patch"].append(r.get("patch_chars") or 0)
            stats["solved"].append(bool(r.get("resolved")))
            stats["by_author"].append(collections.Counter((s_.get("extra") or {}).get("author", "?") for s_ in d["steps"]
                                                          if s_["source"] == "agent"))
        n = len(stats["calls"])
        if not n:
            continue
        auth = sum(stats["by_author"], collections.Counter())
        print(f"{bdir.name:16s} n={n} install={sum(stats['install'])}/{n} suite_runs={sum(stats['suite'])}/{n} "
              f"calls={st.mean(stats['calls']):.1f} edits={st.mean(stats['edits']):.1f} "
              f"out/step={st.mean(stats['out_per_step']):.0f} max_out={max(stats['max_out'])} "
              f"patch_med={st.median(stats['patch']):.0f} patch_max={max(stats['patch'])} "
              f"no_edit={sum(1 for e in stats['edits'] if e == 0)} steps_by_author={dict(auth)}")


def _clip(x, n):
    x = x if isinstance(x, str) else json.dumps(x)
    return x if len(x) <= n else x[: n // 2] + f" ...[{len(x) - n} chars]... " + x[-n // 2:]


def traj(slug: str, bundle: str, task: str, width: int = 400) -> None:
    """Compact trajectory: time, author, tokens, model text, tool calls and clipped outputs."""
    f = RUNS / slug / "traces" / bundle / f"trace_{task}.json"
    d = json.loads(f.read_text())
    steps = d["steps"]
    t0 = next((s["extra"]["timestamp"] - s["extra"].get("elapsed_s", 0) for s in steps
               if s.get("extra", {}).get("timestamp")), 0)
    for s in steps:
        ex = s.get("extra") or {}
        if s["source"] in ("system", "user"):
            print(f"[{s['source']}] {_clip(s.get('message', ''), 300)}")
            continue
        m = s.get("metrics") or {}
        ts = (ex.get("timestamp") or t0) - t0
        head = f"+{ts:6.1f}s {ex.get('author', '?')[:14]:14s} in={m.get('prompt_tokens', '-')} out={m.get('completion_tokens', '-')}"
        if s.get("reasoning_content"):
            print(f"{head} THINK: {_clip(s['reasoning_content'], width)}")
        if s.get("message"):
            print(f"{head} SAY: {_clip(s['message'], width)}")
        for tc in s.get("tool_calls") or []:
            print(f"{head} CALL {tc['function_name']}: {_clip(tc.get('arguments'), width)}")
        obs = s.get("observation")
        if obs:
            c = obs.get("content") if isinstance(obs, dict) else obs
            if isinstance(c, list):
                c = " | ".join(_clip(x.get("content", x), width) if isinstance(x, dict) else str(x) for x in c)
            print(f"{'':>10}  -> {_clip(c, width)}")
    print("final:", d.get("final_metrics"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "report", "traj", "behavior"])
    ap.add_argument("slug")
    ap.add_argument("bundle", nargs="?")
    ap.add_argument("task", nargs="?")
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--scale", type=float, default=0.0)
    ap.add_argument("--tasks", type=int, default=120)
    ap.add_argument("--startup-min", type=float, default=15)
    ap.add_argument("--setup-s", type=float, default=35)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.slug)
    elif a.cmd == "behavior":
        behavior(a.slug)
    elif a.cmd == "traj":
        traj(a.slug, a.bundle, a.task, a.width)
    else:
        report(a.slug, a.scale, a.tasks, a.startup_min, a.setup_s)
