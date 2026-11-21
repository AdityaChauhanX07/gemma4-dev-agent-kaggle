"""Run a Python script against the repository copy you are in (worktree-aware imports).

python3 .g4a/py.py SCRIPT [ARGS ...]
Inside /workspace/.wN this makes `import pkg` load that copy (not the main tree). Exit code is the script's.
"""
import os
import subprocess
import sys

cwd = os.path.realpath(os.getcwd())
root = cwd
while root != "/" and not os.path.exists(os.path.join(root, ".git")):
    root = os.path.dirname(root)
if root == "/":
    root = cwd
paths = [p for p in (os.path.join(root, "src"), root) if os.path.isdir(p)]
env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
           PYTHONDONTWRITEBYTECODE="1")
try:
    r = subprocess.run([sys.executable, *sys.argv[1:]], env=env, timeout=120)
    code = r.returncode
except subprocess.TimeoutExpired:
    print("TIMEOUT after 120s")
    code = 124
print(f"[exit code {code}]")
try:   # time banner for P-K solvers (no-op elsewhere)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _common import claim_banner
    claim_banner()
except Exception:  # noqa: BLE001
    pass
sys.exit(code)
