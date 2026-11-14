"""Tool-call profile of ATIF traces: call types, errors, first-edit index, test runs."""
import json, sys, glob, os, re, collections
d = sys.argv[1]; show = sys.argv[2:] 
agg = collections.Counter(); errs = collections.Counter(); first_edit = []; n_tr = 0
for f in sorted(glob.glob(os.path.join(d, "trace_*.json"))):
    tid = os.path.basename(f)[6:-5]
    t = json.load(open(f)); calls = []
    for s in t["steps"]:
        for tc in (s.get("tool_calls") or []):
            ob = (s.get("observation") or {}).get("content", "")
            try: obj = json.loads(ob) if isinstance(ob, str) else ob
            except Exception: obj = {}
            status = obj.get("status") if isinstance(obj, dict) else None
            name = tc["function_name"]; a = tc.get("arguments") or {}
            kind = name
            if name == "run_command":
                c = a.get("command", "")
                if re.search(r"\bpytest\b|unittest", c): kind = "rc:pytest"
                elif re.search(r"\bgrep\b|\bfind\b|\bls\b|\brg\b", c): kind = "rc:search"
                elif re.search(r"\bcat\b <<|> *\S+\.py", c): kind = "rc:write"
                elif re.search(r"python3? ", c): kind = "rc:python"
                elif re.search(r"\bsed -n|\bcat\b|\bhead\b|\btail\b", c): kind = "rc:read"
                else: kind = "rc:other"
            calls.append((kind, status, a, obj))
    n_tr += 1
    for i, (k, stt, a, obj) in enumerate(calls):
        agg[k] += 1
        if stt == "error": errs[k] += 1
    fe = next((i + 1 for i, c in enumerate(calls) if c[0] in ("edit_file", "write_file") and not re.search(r"(test|repro|verify|check)", json.dumps(c[2].get("filepath", c[2].get("file_path", "")))) ), None)
    first_edit.append(fe)
    if tid in show:
        print("=====", tid)
        for i, (k, stt, a, obj) in enumerate(calls, 1):
            msg = ""
            if stt == "error": msg = (obj.get("error_message") or "")[:120].replace("\n", " ")
            print(f"  {i:2d} {k:12s} {stt or '':6s} {json.dumps(a)[:110]} {msg}")
print("traces", n_tr)
for k, v in agg.most_common(): print(f"  {k:12s} {v:4d}  err {errs[k]:3d}  per-trace {v/n_tr:.1f}")
fe = [x for x in first_edit if x]
print("first source edit at call #: median", sorted(fe)[len(fe)//2], "min", min(fe), "max", max(fe), "none", first_edit.count(None))
