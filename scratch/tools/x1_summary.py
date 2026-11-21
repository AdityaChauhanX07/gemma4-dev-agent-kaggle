import json, sys, collections, glob, os
res = {}
for l in open('runs/g4a-eval-31b-x1/results.jsonl'):
    r = json.loads(l)
    if r['bundle'] == 'bfx2': res[r['instance_id']] = r
for p in sorted(glob.glob('runs/g4a-eval-31b-x1/traces/bfx2/trace_*.json')):
    tid = os.path.basename(p)[6:-5]
    t = json.load(open(p))
    cnt = collections.Counter(); first_edit = {}; t0 = None; last_ts = {}
    apply_out = None; budget_hit = None; maxrep = collections.Counter(); prev = {}; rep = collections.Counter()
    for s in t['steps']:
        if s.get('source') != 'agent': continue
        obs = str((s.get('observation') or {}).get('content', ''))
        for tc in (s.get('tool_calls') or []):
            ex = tc.get('extra', {}); a = ex.get('author'); ts = ex.get('timestamp')
            if t0 is None and ts: t0 = ts
            cnt[a] += 1
            fn = tc['function_name']; args = tc.get('arguments', {})
            cmd = json.dumps(args, sort_keys=True)
            if prev.get(a) == cmd:
                rep[a] += 1; maxrep[a] = max(maxrep[a], rep[a])
            else:
                rep[a] = 0
            prev[a] = cmd
            if ts: last_ts[a] = ts - t0
            is_edit = fn in ('edit_file', 'write_file') or ('ed.py' in args.get('command', '') and 'OK' in obs[:200])
            if is_edit and a not in first_edit: first_edit[a] = cnt[a]
            if a == 'lead' and 'pk.py apply' in args.get('command', ''):
                apply_out = obs
            if 'BudgetExceeded' in obs and budget_hit is None:
                budget_hit = (a, cnt[a])
    r = res[tid]
    sel = ''
    if apply_out:
        import re
        m = re.search(r'stdout\": \"(.{0,160})', apply_out)
        sel = (m.group(1) if m else apply_out[:160]).replace('\\n', ' | ')
    print(f"{tid:22s} res={int(r['resolved'])} patch={r['patch_chars']:5d} calls={dict(cnt)} edit1st={first_edit} maxrep={dict(maxrep)} end={ {k: int(v) for k,v in last_ts.items()} } budget={budget_hit}")
    print(f"{'':22s} apply: {sel[:200]}")
