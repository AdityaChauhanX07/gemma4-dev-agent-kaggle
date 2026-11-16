#!/bin/bash
# Synthetic v2 (anchor) selection tests. $1 = scenario a|b|c|d|e
PY=/home/user/gemma4-agent/.venv/bin/python
S=/tmp/g4a-scratch/pkt2; rm -rf $S; mkdir -p $S/repo/pkg $S/repo/tests $S/tmp; cd $S/repo
git init -q; git config user.email t@t; git config user.name t
: > pkg/__init__.py
printf 'def parse_size(s):\n    """Parse 10KB into bytes."""\n    units = {"B": 1, "KB": 1000}\n    for u in sorted(units, key=len, reverse=True):\n        if s.endswith(u):\n            return int(s[: -len(u)]) * units[u]\n    raise ValueError(s)\n' > pkg/mod.py
printf 'from pkg.mod import parse_size\ndef test_kb():\n    assert parse_size("2KB") == 2000\n' > tests/test_mod.py
git add -A; git commit -qm init
printf '__pycache__/\n*.pyc\n.pytest_cache/\n' >> .git/info/exclude
B=/home/user/gemma4-agent/bundles/pkb3v4_e4b/skills/toolkit/scripts
export TMPDIR=$S/tmp
PWD=$S/repo $PY $B/install.py --pk=3 parse_size | grep ready
ls -d .w* | tr '\n' ' '; echo "| active flag: $(ls $TMPDIR/pk/active 2>/dev/null && echo yes)"
RIGHT='s/"KB": 1000}/"KB": 1000, "MB": 1000000}/'
WRONG1='s/"KB": 1000}/"KB": 1000, "MB": 1024}/'
WRONG2='s/"KB": 1000}/"KB": 1, "MB": 1000000}/'      # breaks the existing KB test
printf 'from pkg.mod import parse_size\nassert parse_size("3MB") == 3000000\n' > /tmp/repro_valid.py
echo "--- guard: ed.py on the main tree while solvers run:"
printf '<<<<<<< SEARCH\n    units = {"B": 1, "KB": 1000}\n=======\n    units = {"B": 1}\n>>>>>>> REPLACE\n' | $PY .g4a/ed.py pkg/mod.py | head -1
echo "--- guard: ed.py inside .w3 (allowed; scenario d only edits a comment-free no-op? no: real edit, then reverted):"
(cd .w3 && printf '<<<<<<< SEARCH\n    raise ValueError(s)\n=======\n    raise ValueError(s)  # x\n>>>>>>> REPLACE\n' | $PY .g4a/ed.py pkg/mod.py | head -1; git checkout -q -- pkg/mod.py 2>/dev/null; [ "$1" = c ] || true)
case $1 in
 a) sed -i "$RIGHT" pkg/mod.py; sed -i "$WRONG1" .w2/pkg/mod.py; sed -i "$WRONG2" .w3/pkg/mod.py ;;   # anchor right
 b) sed -i "$WRONG1" pkg/mod.py; sed -i "$RIGHT" .w2/pkg/mod.py; sed -i "$RIGHT" .w3/pkg/mod.py ;;   # w2,w3 agree
 c) sed -i "$RIGHT" .w2/pkg/mod.py; mkdir -p $TMPDIR/pk; cp /tmp/repro_valid.py $TMPDIR/pk/repro_2.py ;;  # anchor empty
 d) : ;;                                                                                               # nothing
 e) sed -i "$WRONG2" pkg/mod.py; sed -i "$WRONG1" .w2/pkg/mod.py ;;   # anchor breaks the related test
 f) sed -i "$RIGHT" pkg/mod.py; sed -i "$WRONG1" .w2/pkg/mod.py; echo "--- claim in anchor mode:"; (cd .w2 && $PY .g4a/pk.py claim 2); echo "--- main tree after claim:"; git diff HEAD | grep '^[+-] ' ;;
 g) sed -i "$RIGHT" .w2/pkg/mod.py; mkdir -p $TMPDIR/pk
cat > $TMPDIR/pk/repro_2.py <<'PYEOF'
import os, pkg
from pkg.mod import parse_size
open(os.path.join(os.path.dirname(pkg.__file__), '__init__.py'), 'a').write('# mutated' + chr(10))
open('junk_written_by_repro.txt', 'w').write('x')
assert parse_size('3MB') == 3000000
PYEOF
 ;;
 h) sed -i "$RIGHT" pkg/mod.py; sed -i "$WRONG1" .w2/pkg/mod.py; mkdir -p $TMPDIR/pk
cat > $TMPDIR/pk/repro_2.py <<'PYEOF'
import os, pkg
from pkg.mod import parse_size
open(os.path.join(os.path.dirname(pkg.__file__), '__init__.py'), 'a').write('# mutated' + chr(10))
open('junk_written_by_repro.txt', 'w').write('x')
assert parse_size('3MB') == 3000000
PYEOF
 ;;
esac
[ "$1" = e ] && :
echo "--- lead: apply auto"
$PY .g4a/pk.py apply auto 2>&1 | sed 's/"files": \[[^]]*\], //' | cut -c1-230
echo "--- main tree now:"; git diff HEAD | grep '^[+-] ' || echo "(empty)"; echo "--- active flag after apply: $(ls $TMPDIR/pk/active 2>/dev/null || echo removed)"
