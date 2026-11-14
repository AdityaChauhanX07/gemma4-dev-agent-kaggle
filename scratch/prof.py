"""Per-step time profile of ATIF traces: LLM time vs tool time, completion tokens, long steps."""
import json, sys, glob, os, statistics as st
d = sys.argv[1]; verbose = len(sys.argv) > 2
tot_llm = tot_tool = 0; rows = []
for f in sorted(glob.glob(os.path.join(d, "trace_*.json"))):
    t = json.load(open(f)); steps = t["steps"]
    prev_end = None; llm = tool = 0; ctoks = 0; longest = []
    start = steps[0]["extra"]["elapsed_s"]
    for s in steps:
        if s["source"] != "agent":
            prev_end = s.get("extra", {}).get("elapsed_s", prev_end); continue
        tcs = s.get("tool_calls") or []
        t_call = tcs[0]["extra"]["elapsed_s"] if tcs else s.get("extra", {}).get("elapsed_s")
        t_obs = s.get("observation") and s["extra"].get("elapsed_s")
        # observation timestamp: per-observation extra is not always present; use step extra elapsed as call time
        m = s.get("metrics") or {}
        ct = m.get("completion_tokens", 0); ctoks += ct
        gen = (t_call - prev_end) if (prev_end is not None and t_call is not None) else 0
        llm += max(gen, 0)
        obs_t = None
        ob = s.get("observation")
        if isinstance(ob, dict):
            obs_t = (ob.get("extra") or {}).get("elapsed_s")
        # tool time unknown if no obs timestamp; approximate from next step
        name = tcs[0]["function_name"] if tcs else "-"
        args = json.dumps(tcs[0]["arguments"])[:90] if tcs else ""
        longest.append((round(gen), ct, name, args))
        prev_end = t_call
    end = steps[-1].get("extra", {}).get("elapsed_s", 0)
    rows.append((os.path.basename(f)[6:-5], round(end - start), round(llm), ctoks, len(steps), sorted(longest, reverse=True)[:3]))
for r in rows:
    print(f"{r[0]:24s} span={r[1]:4d}s gen+tool={r[2]:4d}s ctoks={r[3]:6d} steps={r[4]:3d}")
    if verbose:
        for x in r[5]: print("      ", x)
