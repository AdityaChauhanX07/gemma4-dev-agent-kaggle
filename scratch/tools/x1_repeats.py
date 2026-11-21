import json, sys, collections, glob, os
# usage: rep.py <trace_dir> [results.jsonl bundle]
d = sys.argv[1]
res = {}
if len(sys.argv) > 3:
    for l in open(sys.argv[2]):
        r = json.loads(l)
        if r['bundle'] == sys.argv[3]: res[r['instance_id']] = r
tot = 0; loops = 0
for p in sorted(glob.glob(os.path.join(d, 'trace_*.json'))):
    tid = os.path.basename(p)[6:-5]
    t = json.load(open(p))
    cnt = collections.Counter(); prev = {}; rep = collections.Counter(); maxrep = collections.Counter(); dup_total = collections.Counter()
    seen = collections.defaultdict(set)
    for s in t['steps']:
        if s.get('source') != 'agent': continue
        for tc in (s.get('tool_calls') or []):
            a = tc.get('extra', {}).get('author')
            cmd = tc['function_name'] + json.dumps(tc.get('arguments', {}), sort_keys=True)
            cnt[a] += 1
            if cmd in seen[a]: dup_total[a] += 1
            seen[a].add(cmd)
            rep[a] = rep[a] + 1 if prev.get(a) == cmd else 0
            maxrep[a] = max(maxrep[a], rep[a]); prev[a] = cmd
    tot += 1
    m = max(maxrep.values()) if maxrep else 0
    if m >= 3: loops += 1
    r = res.get(tid, {})
    print(f"{tid:24s} res={int(r.get('resolved', 0))} calls={sum(cnt.values()):3d} maxrep={dict(maxrep)} dups={dict(dup_total)}")
print(f"tasks with >=3 consecutive identical calls: {loops}/{tot}")
