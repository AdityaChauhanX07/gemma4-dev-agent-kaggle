"""Per-solver behavior in P-K traces. Usage: pk_trace.py TRACE_DIR"""
import collections, glob, json, re, sys
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    t = json.load(open(f))
    tid = f.split("trace_")[1][:-5]
    st = collections.defaultdict(lambda: dict(calls=0, edits=0, edit_err=0, nopfx=0, claims=0, last=None, textcmd=0,
                                              first_t=None, last_t=None))
    for s in t["steps"]:
        for tc in s.get("tool_calls") or []:
            ex = tc.get("extra", {}); a = ex.get("author", "?"); d = st[a]
            d["calls"] += 1; d["last"] = "tool:" + tc.get("function_name", "")
            ts = ex.get("timestamp"); d["first_t"] = d["first_t"] or ts; d["last_t"] = ts
            args = tc.get("arguments") or {}
            fp = args.get("filepath") or args.get("file_path") or ""
            if tc.get("function_name") in ("read_file", "edit_file", "write_file") and a.startswith("solver") \
                    and not re.match(r"\.?/?(workspace/)?\.w\d/", fp):
                d["nopfx"] += 1
            if tc.get("function_name") == "edit_file":
                d["edits"] += 1
            cmd = args.get("command", "")
            if "pk.py claim" in cmd:
                d["claims"] += 1
        o = s.get("observation")
        if isinstance(o, dict):
            a = o.get("extra", {}).get("author", "?")
            c = str(o.get("content", ""))
            if '"error_type": "FileEditError"' in c or "old_string not found" in c:
                st[a]["edit_err"] += 1
        m = s.get("message")
        if m and s.get("source") == "agent" and not s.get("tool_calls"):
            # text-only turn: who? (author not on messages; infer from the step's extra if present)
            a = (s.get("extra") or {}).get("author", "?")
            looks_cmd = bool(re.search(r"(<\|tool_call>|^cd \.w\d|python3 \.g4a/|^echo )", m.strip()))
            st[a]["last"] = "text:" + m.strip()[:60].replace("\n", " ")
            if looks_cmd:
                st[a]["textcmd"] += 1
    print(f"== {tid}")
    for a in sorted(st):
        d = st[a]
        dur = (d["last_t"] - d["first_t"]) if d["first_t"] and d["last_t"] else 0
        print(f"   {a:9s} calls={d['calls']:3d} edits={d['edits']:2d} edit_err={d['edit_err']:2d} no_wt_prefix={d['nopfx']:2d} "
              f"claims={d['claims']} text_cmds={d['textcmd']} span={dur:5.0f}s last={d['last']}")
