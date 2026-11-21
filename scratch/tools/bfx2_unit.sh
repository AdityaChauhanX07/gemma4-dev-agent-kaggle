#!/bin/bash
# k=2 anchor-mode selection scenarios for bfx2_31b. $1 = a|b|c|d|e|f
PY=/home/user/gemma4-agent/.venv/bin/python
W=$(mktemp -d); mkdir -p $W/repo/pkg $W/repo/tests $W/tmp; cd $W/repo
git init -q; git config user.email t@t; git config user.name t
: > pkg/__init__.py
printf 'def parse_size(s):\n    """Parse 10KB into bytes."""\n    units = {"B": 1, "KB": 1000}\n    for u in sorted(units, key=len, reverse=True):\n        if s.endswith(u):\n            return int(s[: -len(u)]) * units[u]\n    raise ValueError(s)\n' > pkg/mod.py
printf 'from pkg.mod import parse_size\ndef test_kb():\n    assert parse_size("2KB") == 2000\n' > tests/test_mod.py
git add -A; git commit -qm init; printf '__pycache__/\n*.pyc\n.pytest_cache/\n' >> .git/info/exclude
B=/home/user/gemma4-agent/bundles/bfx2_31b/skills/toolkit/scripts
export TMPDIR=$W/tmp
PWD=$W/repo $PY $B/install.py --pk=2 parse_size | grep -o "ready.*"
RIGHT='s/"KB": 1000}/"KB": 1000, "MB": 1000000}/'; WRONG1='s/"KB": 1000}/"KB": 1000, "MB": 1024}/'; WRONG2='s/"KB": 1000}/"KB": 1, "MB": 1000000}/'
mkdir -p $TMPDIR/pk; repro_ok='from pkg.mod import parse_size\nassert parse_size("3MB") == 3000000\n'; repro_bad='from pkg.mod import parse_size\nassert parse_size("3MB") == 3072\n'
case $1 in
 a) sed -i "$RIGHT" pkg/mod.py; sed -i "$WRONG1" .w2/pkg/mod.py; E="anchor right, engineer wrong, no repros -> 1" ;;
 b) sed -i "$WRONG1" pkg/mod.py; sed -i "$RIGHT" .w2/pkg/mod.py; printf "$repro_ok" > $TMPDIR/pk/repro_2.py; E="anchor wrong, engineer right + valid repro -> 2" ;;
 c) sed -i "$RIGHT" .w2/pkg/mod.py; E="anchor empty -> 2" ;;
 d) E="nothing -> NO FIX" ;;
 e) sed -i "$WRONG2" pkg/mod.py; sed -i "$WRONG1" .w2/pkg/mod.py; E="anchor breaks the related test -> 2" ;;
 f) sed -i "$RIGHT" pkg/mod.py; sed -i "$WRONG1" .w2/pkg/mod.py; printf "$repro_ok" > $TMPDIR/pk/repro_1.py; printf "$repro_bad" > $TMPDIR/pk/repro_2.py; E="conflicting repros (1 each) -> 1 (tie keeps anchor)" ;;
esac
echo "expect: $E"
$PY .g4a/pk.py apply auto 2>&1 | grep -E "RECOMMENDED|NO FIX|applied|kept|main tree" | cut -c1-160
echo "main tree now: $(grep -o '"MB": [0-9]*' pkg/mod.py || echo unchanged)"
rm -rf $W
