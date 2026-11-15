#!/bin/bash
# Synthetic P-K selection test. $1 = python to use, $2 = "harness" to add the harness's info/exclude rules
set -e
PY=$1; S=/tmp/g4a-scratch/pkt; rm -rf $S; mkdir -p $S/repo/pkg $S/repo/tests $S/tmp; cd $S/repo
git init -q; git config user.email t@t; git config user.name t
: > pkg/__init__.py
printf 'def parse_size(s):\n    """Parse 10KB into bytes."""\n    units = {"B": 1, "KB": 1000}\n    for u in sorted(units, key=len, reverse=True):\n        if s.endswith(u):\n            return int(s[: -len(u)]) * units[u]\n    raise ValueError(s)\n' > pkg/mod.py
printf 'from pkg.mod import parse_size\ndef test_kb():\n    assert parse_size("2KB") == 2000\n' > tests/test_mod.py
git add -A; git commit -qm init
[ "$2" = harness ] && printf '__pycache__/\n*.pyc\n.pytest_cache/\n' >> .git/info/exclude
B=/home/user/gemma4-agent/bundles/pkb3_e4b/skills/toolkit/scripts
export TMPDIR=$S/tmp
PWD=$S/repo $PY $B/install.py --pk=3 parse_size | grep ready
for n in 1 2; do sed -i 's/"KB": 1000}/"KB": 1000, "MB": 1000000}/' .w$n/pkg/mod.py; done
sed -i 's/"KB": 1000, "MB"/"KB": 1000,  "MB"/' .w2/pkg/mod.py
sed -i 's/"KB": 1000}/"KB": 1000, "MB": 1024}/' .w3/pkg/mod.py
mkdir -p $TMPDIR/pk
printf 'from pkg.mod import parse_size\nassert parse_size("3MB") == 3000000\n' > $TMPDIR/pk/repro_3.py
echo tests/test_mod.py > $TMPDIR/pk/tests_1.txt
(cd .w3 && $PY .g4a/pk.py claim 3)
$PY .g4a/pk.py apply auto
echo "--- main tree now:"; git diff HEAD | grep '^[+-] ' ; git status --porcelain | head
