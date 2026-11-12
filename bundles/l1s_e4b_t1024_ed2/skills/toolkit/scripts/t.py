"""Run pytest on a target and print a compact summary (failures with short tracebacks).

python3 .g4a/t.py TARGET [TARGET ...] [-k EXPR] [--timeout SEC] [--all-failures]
Never run the whole suite: always pass a test file, directory, or node id.
"""
import argparse
import atexit
import pathlib
import os
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import claim_banner  # noqa: E402
atexit.register(claim_banner)
ap = argparse.ArgumentParser()
ap.add_argument("targets", nargs="+")
ap.add_argument("-k", default=None)
ap.add_argument("--timeout", type=int, default=150)
ap.add_argument("--all-failures", action="store_true")
a = ap.parse_args()
cmd = [sys.executable, "-m", "pytest", *a.targets, "-q", "--tb=short", "-p", "no:cacheprovider", "--maxfail=10",
       "-rfE", "--color=no"]
if a.k:
    cmd += ["-k", a.k]
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
# Inside a solver worktree (/workspace/.wN) make that copy of the package win over the editable install of the root.
cwd = os.path.realpath(os.getcwd())
root = cwd
while root != "/" and not os.path.exists(os.path.join(root, ".git")):
    root = os.path.dirname(root)
if os.path.isfile(os.path.join(root, ".git")):   # a git worktree has a .git *file*
    extra = [p for p in (os.path.join(root, "src"), root) if os.path.isdir(p)]
    env["PYTHONPATH"] = os.pathsep.join(extra + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
try:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout, env=env)
    out, code = p.stdout + ("\n" + p.stderr if p.stderr.strip() else ""), p.returncode
except subprocess.TimeoutExpired as e:
    out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    print(f"TIMEOUT after {a.timeout}s (narrow the target with -k or a node id). Partial output tail:")
    print("\n".join(out.splitlines()[-25:]))
    sys.exit(124)
lines = out.splitlines()
summary = [ln for ln in lines if re.search(r"\b(passed|failed|error|errors|no tests ran|skipped)\b", ln)
           and ln.strip().startswith(("=", "FAILED", "ERROR")) is False]
tail = [ln for ln in lines if re.match(r"^=+ .*(passed|failed|error|no tests ran).* =+$", ln)]
fails = [ln for ln in lines if ln.startswith(("FAILED ", "ERROR "))]
print(f"exit={code} | " + (tail[-1].strip("= ") if tail else (summary[-1] if summary else "no summary line")))
if code in (0, 5):
    if code == 5:
        print("no tests collected: check the target path / -k expression")
    sys.exit(code)
for f in fails[:15]:
    print(f[:220])
# short tracebacks: the '___ test_name ___' sections, capped
blocks, cur = [], []
for ln in lines:
    if re.match(r"^_{3,} .+ _{3,}$", ln):
        if cur:
            blocks.append(cur)
        cur = [ln]
    elif cur:
        if re.match(r"^(=+ short test summary|=+ warnings summary)", ln):
            blocks.append(cur)
            cur = []
        else:
            cur.append(ln)
if cur:
    blocks.append(cur)
limit = 6 if a.all_failures else 2
for b in blocks[:limit]:
    body = [x for x in b if x.strip()]
    if len(body) > 28:
        body = body[:6] + ["    ..."] + body[-21:]
    print("\n".join(x[:200] for x in body))
if len(blocks) > limit:
    print(f"... {len(blocks) - limit} more failure blocks (use --all-failures or -k)")
if not blocks and code not in (0, 5):
    print("\n".join(lines[-30:]))
sys.exit(code)
