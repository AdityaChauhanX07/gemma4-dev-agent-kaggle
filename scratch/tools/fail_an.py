"""Failure taxonomy for a run vs gold patches (OOD-45 tasks.jsonl).

usage: fail_an.py RUN_DIR BUNDLE GOLD_JSONL [--list]
Classes for unresolved tasks:
  no_patch      empty agent patch
  wrong_file    agent's source files and gold's source files do not overlap
  wrong_spot    same file(s), but no agent hunk within 15 lines of a gold hunk
  right_spot    an agent hunk overlaps a gold hunk (+-15 lines): right place, wrong/incomplete fix
  (+ partial_files flag when gold touches source files the agent did not)
"""
import json, os, re, sys, collections

run, bundle, gold_path = sys.argv[1:4]
show = '--list' in sys.argv
gold = {}
for line in open(gold_path, encoding='utf-8'):
    r = json.loads(line)
    gold[r['instance_id']] = r

def is_test(path):
    p = path.lower()
    b = os.path.basename(p)
    return ('/tests/' in '/' + p or p.startswith('test/') or '/test/' in p or b.startswith('test_')
            or b.endswith('_test.py') or b == 'conftest.py')

HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@')
def parse(diff):
    files = {}
    cur = None
    for ln in diff.splitlines():
        if ln.startswith('diff --git '):
            m = re.match(r'diff --git a/(\S+) b/(\S+)', ln)
            cur = m.group(2) if m else None
            if cur is not None:
                files.setdefault(cur, [])
        elif cur is not None:
            m = HUNK.match(ln)
            if m:
                a = int(m.group(1)); n = int(m.group(2) or 1)
                files[cur].append((a, a + max(n, 1) - 1))
    return {f: h for f, h in files.items() if f.endswith('.py') and not is_test(f)} , files

res = {}
for line in open(os.path.join(run, 'results.jsonl')):
    r = json.loads(line)
    if r['bundle'] == bundle:
        res[r['instance_id']] = r

cls = collections.Counter()
partial = 0
rows = []
for iid, r in sorted(res.items()):
    if iid not in gold:
        continue
    pfile = os.path.join(run, 'patches', bundle, iid + '.diff')
    agent = open(pfile, encoding='utf-8', errors='replace').read() if os.path.exists(pfile) else ''
    g_src, _ = parse(gold[iid]['patch'])
    a_src, a_all = parse(agent)
    err = (r.get('error') or '')[:40]
    if r['resolved']:
        c = 'RESOLVED'
    elif not agent.strip():
        c = 'no_patch'
    elif not set(a_src) & set(g_src):
        c = 'wrong_file'
    else:
        near = False
        for f in set(a_src) & set(g_src):
            for (a1, a2) in a_src[f]:
                for (g1, g2) in g_src[f]:
                    if a1 <= g2 + 15 and g1 <= a2 + 15:
                        near = True
        c = 'right_spot' if near else 'wrong_spot'
    pf = bool(set(g_src) - set(a_src)) and c not in ('RESOLVED', 'no_patch', 'wrong_file')
    partial += pf
    cls[c] += 1
    rows.append((iid, c, pf, len(g_src), len(a_src), round(r.get('duration_seconds') or 0), r.get('tool_calls'), err,
                 sorted(g_src), sorted(a_src)))

n = len(rows)
print(f'{run.rstrip("/").split("/")[-1]} / {bundle}: n={n} ' + ', '.join(f'{k} {v}' for k, v in cls.most_common()) +
      f' | partial-files among right-file fails: {partial}')
if show:
    for row in rows:
        if row[1] != 'RESOLVED':
            print(f'  {row[0]:28s} {row[1]:10s} partial={row[2]!s:5s} gold_files={row[8]} agent_files={row[9]} '
                  f'dur={row[5]}s calls={row[6]} err={row[7]!r}')
