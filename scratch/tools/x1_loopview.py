import json, sys, collections
p, who = sys.argv[1], sys.argv[2]
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 999
t = json.load(open(p))
n = 0; t0 = None
for s in t['steps']:
    if s.get('source') != 'agent': continue
    for tc in (s.get('tool_calls') or []):
        ex = tc.get('extra', {})
        if t0 is None: t0 = ex.get('timestamp')
        if ex.get('author') != who: continue
        n += 1
        if lo <= n <= hi:
            obs = str((s.get('observation') or {}).get('content', ''))
            u = ex.get('usage', {})
            print(f"--- #{n} t={ex.get('timestamp',0)-t0:.0f}s prompt_tok={u.get('prompt_tokens')} compl={u.get('completion_tokens')} {tc['function_name']} {json.dumps(tc.get('arguments',{}))[:300]}")
            print("    OBS:", obs[:400])
    if s.get('message') and lo <= n <= hi and s.get('extra', {}).get('author', '') == who:
        print("    MSG:", str(s.get('message'))[:300])
