"""Analyze harness continuation nudges in ATIF traces of a run, per bundle.

For each task with >= 1 nudge: nudge kinds, what the agent did right before (text-only reply, malformed
tool call text, truncation), whether edits happened after the first nudge, how it ended (submit or not),
and whether the task was resolved.
"""
import json, sys, os, glob, collections

run = sys.argv[1]
bundle = sys.argv[2]
res = {}
for line in open(os.path.join(run, 'results.jsonl')):
    r = json.loads(line)
    if r['bundle'] == bundle:
        res[r['instance_id']] = r

EDIT_TOOLS = {'edit_file', 'write_file'}
def is_edit(tc):
    fn = tc.get('function_name')
    if fn in EDIT_TOOLS:
        return True
    if fn == 'run_command':
        c = (tc.get('arguments') or {}).get('command', '')
        return 'ed.py' in c or 'sed -i' in c or ('cat >' in c and '/tmp' not in c)
    return False

rows = []
for f in sorted(glob.glob(os.path.join(run, 'traces', bundle, 'trace_*.json'))):
    iid = os.path.basename(f)[6:-5]
    t = json.load(open(f))
    steps = t['steps']
    nudges = []
    prev_agent = None
    first_nudge_idx = None
    for i, s in enumerate(steps):
        ex = s.get('extra') or {}
        if ex.get('event_type') == 'continuation_nudge':
            m = s.get('message') or ''
            kind = 'trunc_call' if 'cut off' in m else ('length' if 'token limit' in m else 'plain')
            before = ''
            if prev_agent is not None:
                before = (prev_agent.get('message') or '')[:160].replace('\n', ' ')
            nudges.append((kind, round(ex.get('elapsed_s', 0)), before))
            if first_nudge_idx is None:
                first_nudge_idx = i
        elif s.get('source') == 'agent' and (ex.get('author') not in ('setup',)):
            prev_agent = s
    if not nudges:
        rows.append((iid, 0, None, None, None, res.get(iid, {}).get('resolved')))
        continue
    edits_before = edits_after = calls_after = 0
    submitted = False
    for i, s in enumerate(steps):
        for tc in s.get('tool_calls') or []:
            if (tc.get('extra') or {}).get('author') == 'setup':
                continue
            if tc.get('function_name') == 'submit_patch':
                submitted = True
            if is_edit(tc):
                if i < first_nudge_idx:
                    edits_before += 1
                else:
                    edits_after += 1
            if i > first_nudge_idx:
                calls_after += 1
    r = res.get(iid, {})
    rows.append((iid, len(nudges), nudges, (edits_before, edits_after, calls_after), submitted, r.get('resolved')))

n_tasks = len(rows)
nudged = [r for r in rows if r[1]]
print(f'{bundle}: {n_tasks} tasks, resolved {sum(1 for r in rows if r[5])}, nudged {len(nudged)}, '
      f'nudged+resolved {sum(1 for r in nudged if r[5])}')
kinds = collections.Counter(k for r in nudged for (k, _, _) in r[2])
print('nudge kinds:', dict(kinds))
for iid, n, nd, ed, sub, resolved in nudged:
    print(f'- {iid}: resolved={resolved} nudges={n} edits(before,after)={ed[:2]} calls_after={ed[2]} submit={sub}')
    for k, el, before in nd:
        print(f'    [{k} @{el}s] before: {before!r}')
