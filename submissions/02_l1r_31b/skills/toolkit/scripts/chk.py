"""Check your changes: compile changed Python files, flag patch hazards, show the diff.

python3 .g4a/chk.py [--full]
"""
import pathlib
import py_compile
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import claim_banner  # noqa: E402

full = "--full" in sys.argv


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout


subprocess.run(["git", "add", "-N", "."], capture_output=True)
status = [ln for ln in git("status", "--porcelain").splitlines() if ln.strip()]
changed = [ln[3:].strip() for ln in status]
problems = []
for f in changed:
    p = pathlib.Path(f)
    name = p.name
    if p.suffix == ".py" and p.exists():
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as e:
            problems.append(f"SYNTAX ERROR {f}: {str(e.msg).strip().splitlines()[-1][:200]}")
    if name.startswith("test_") or name.endswith("_test.py") or any(x in ("tests", "test", "testing") for x in p.parts):
        problems.append(f"note: {f} is a test file; test changes are discarded by the grader")
    if name in ("conftest.py", "pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"):
        problems.append(f"note: {f} is a runner/config file; changes to it are discarded by the grader")
    if re.search(r"(^|/)(repro|scratch|tmp|debug)[^/]*\.py$", f) or p.suffix in (".orig", ".rej", ".bak"):
        problems.append(f"WARNING {f} looks like a scratch file inside the repo; delete it or move it to /tmp")
print("changed files:", ", ".join(changed) if changed else "(none)")
for x in problems:
    print(x)
stat = git("diff", "--stat", "HEAD")
print(stat.strip().splitlines()[-1] if stat.strip() else "no diff vs HEAD")
diff = git("diff", "-U2", "HEAD")
lines = diff.splitlines()
cap = 400 if full else 120
print("\n".join(lines[:cap]))
if len(lines) > cap:
    print(f"... {len(lines) - cap} more diff lines (--full to see all)")
claim_banner()
