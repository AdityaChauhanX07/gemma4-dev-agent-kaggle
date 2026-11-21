import json, sys, collections, glob, os
# For every run dir with a calib/Budget-Fit-like bundle: per task, count malformed calls, repeats, budget errors.
rows = []
for run in sorted(glob.glob('runs/*/results.jsonl')):
    rd = os.path.dirname(run)
    res = {}
    for l in open(run):
        r = json.loads(l); res[(r['bundle'], r['instance_id'])] = r
    for tdir in glob.glob(os.path.join(rd, 'traces', '*')):
        b = os.path.basename(tdir)
        if b not in ('calib', 'bf_plus', 'bf_t10', 'bf'): continue
        for p in glob.glob(os.path.join(tdir, 'trace_*.json')):
            tid = os.path.basename(p)[6:-5]
            r = res.get((b, tid))
            if not r: continue
            try: t = json.load(open(p))
            except Exception: continue
            n = 0; mal = 0; rep = 0; prev = None; before_cap = 0; errs = collections.Counter()
            for s in t['steps']:
                if s.get('source') != 'agent': continue
                obs = str((s.get('observation') or {}).get('content', ''))
                for tc in (s.get('tool_calls') or []):
                    n += 1
                    cmd = tc['function_name'] + json.dumps(tc.get('arguments', {}), sort_keys=True)
                    capped = 'BudgetExceeded' in obs or 'budget exhausted' in obs.lower()
                    if 'mandatory input parameters are not present' in obs or 'is not a valid tool' in obs.lower() or 'not found in the available tools' in obs:
                        mal += 1; errs['malformed'] += 1
                    if cmd == prev and not capped:
                        rep += 1
                    prev = cmd
                    if not capped: before_cap += 1
            rows.append(dict(run=os.path.basename(rd), b=b, tid=tid, res=int(r['resolved']), calls=r['tool_calls'], mal=mal, rep=rep))
import itertools
by = collections.defaultdict(list)
for x in rows: by[(x['run'], x['b'])].append(x)
for k, xs in sorted(by.items()):
    n = len(xs); m = sum(1 for x in xs if x['mal'] > 0); rp = sum(1 for x in xs if x['rep'] >= 2)
    wasted = sum(x['mal'] + x['rep'] for x in xs)
    fail_waste = [x for x in xs if not x['res'] and (x['mal'] + x['rep']) >= 3]
    print(f"{k[0]:22s} {k[1]:8s} n={n:3d} solved={sum(x['res'] for x in xs):3d} tasks_w_malformed={m:3d} tasks_w_repeats>=2={rp:3d} wasted_calls={wasted:4d} failed_tasks_with>=3_wasted={len(fail_waste)}")
    for x in fail_waste: print(f"      {x['tid']:24s} calls={x['calls']} malformed={x['mal']} repeats={x['rep']}")
