"""Estimate per-task scorer time from ATIF traces: model time re-priced at the measured 4xL4 speed + tool time.

python3 tools/scorer_time.py runs/SLUG/traces/BUNDLE
Speed model (FreshSWE scorer_speed.json): decode ~34 tok/s at 8-16K context, cached TTFT ~0.5 s, prefill ~1,400 tok/s.
"""
import json, sys, glob, os, statistics as st
d = sys.argv[1]
SCORER_TPS = 34.0      # decode tok/s on the scorer at 8-16K context (scorer_speed.json: 35.6-34.3)
CACHED_TTFT = 0.5      # s, prefix-cached prompt (scorer_speed.json prefix_cached ~0.4 s)
PREFILL_TPS = 1400.0   # uncached prefill tok/s (ttft 5.5 s at 8K)
rows = []
for f in sorted(glob.glob(os.path.join(d, "trace_*.json"))):
    t = json.load(open(f)); steps = t["steps"]
    llm = tool = 0.0; ctoks = 0; ncalls = 0; prev_obs = None; prev_prompt = 0; est = 0.0
    for s in steps:
        ex = s.get("extra") or {}
        if s["source"] != "agent":
            prev_obs = ex.get("elapsed_s", prev_obs); continue
        tcs = s.get("tool_calls") or []
        m = s.get("metrics") or {}
        ct, pt = m.get("completion_tokens", 0), m.get("prompt_tokens", 0)
        ctoks += ct; ncalls += 1
        t_call = tcs[0]["extra"]["elapsed_s"] if tcs else ex.get("elapsed_s")
        if prev_obs is not None and t_call is not None:
            llm += max(0.0, t_call - prev_obs)
        est += CACHED_TTFT + max(0, pt - prev_prompt) / PREFILL_TPS + ct / SCORER_TPS
        prev_prompt = pt
        ob = s.get("observation") if isinstance(s.get("observation"), dict) else {}
        oex = ob.get("extra") or {}
        if tcs and oex.get("elapsed_s") is not None and t_call is not None:
            tool += max(0.0, oex["elapsed_s"] - t_call)
            prev_obs = oex["elapsed_s"]
        else:
            prev_obs = ex.get("elapsed_s", t_call)
    span = steps[-1].get("extra", {}).get("elapsed_s", 0) - steps[0].get("extra", {}).get("elapsed_s", 0)
    rows.append(dict(id=os.path.basename(f)[6:-5], span=span, llm=llm, tool=tool, ctoks=ctoks, calls=ncalls,
                     est_scorer=est + tool))
import sys as _s
if "--rows" in _s.argv:
    [print(r["id"], round(r["est_scorer"]), r["calls"]) for r in rows]
for k in ("span", "llm", "tool", "ctoks", "calls", "est_scorer"):
    xs = [r[k] for r in rows]
    print(f"{k:11s} mean {st.mean(xs):8.1f}  p50 {st.median(xs):8.1f}  max {max(xs):8.1f}")
print("observed decode in this run (tok/s over model time):", round(sum(r['ctoks'] for r in rows) / max(1, sum(r['llm'] for r in rows)), 1))
