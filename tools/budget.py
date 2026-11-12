"""Scorer-runtime estimate with uncertainty from per-task wall times of a scorer-timing (concurrency 1) eval run.

python3 tools/budget.py RUN_SLUG [BUNDLE ...] [--n 120] [--startup-min 15] [--scale S]
wall_s already includes sandbox setup and verification. For runs at concurrency > 1 pass --scale (the run's
time_scale) to convert walls to single-stream time (rough). Prints mean-based hours, a bootstrap 90% interval and
the bootstrap probability of exceeding the 12-hour wall (and an 11-hour safety line).
"""
import argparse
import json
import pathlib
import random
import statistics as st

RUNS = pathlib.Path(__file__).resolve().parents[1] / "runs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("bundles", nargs="*")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--startup-min", type=float, default=15)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=20000)
    a = ap.parse_args()
    rows = {}
    for line in open(RUNS / a.slug / "results.jsonl"):
        r = json.loads(line)
        rows[(r["bundle"], r["instance_id"])] = r
    by: dict = {}
    for (b, _), r in rows.items():
        by.setdefault(b, []).append(float(r.get("wall_s") or 0) / a.scale)
    rnd = random.Random(0)
    for b, walls in by.items():
        if a.bundles and b not in a.bundles:
            continue
        hours = lambda xs: (a.startup_min * 60 + a.n * st.mean(xs)) / 3600  # noqa: E731
        boots = sorted(hours([rnd.choice(walls) for _ in walls]) for _ in range(a.boot))
        lo, hi = boots[int(0.05 * a.boot)], boots[int(0.95 * a.boot)]
        p12 = sum(h > 12 for h in boots) / a.boot
        p11 = sum(h > 11 for h in boots) / a.boot
        print(f"{b:20s} n={len(walls):3d} mean_wall={st.mean(walls):6.0f}s max={max(walls):5.0f}s  "
              f"est={hours(walls):5.2f}h  90%=[{lo:5.2f}, {hi:5.2f}]h  P(>11h)={p11:5.1%}  P(>12h)={p12:5.1%}")


if __name__ == "__main__":
    main()
