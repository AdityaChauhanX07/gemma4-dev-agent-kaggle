"""Install the g4a helper commands into <workspace>/.g4a (git-excluded) and print a short orientation.

Usage (via run_skill_script): args = optional keywords to search for right away, e.g. ["parse_size", "KB"].
Works in both the Docker sandbox (/workspace) and the subprocess sandbox (real path differs).
"""
import os
import pathlib
import re
import shutil
import subprocess
import sys


def find_workspace() -> pathlib.Path:
    for a in getattr(sys, "orig_argv", [])[1:]:
        if a.endswith(".py") and ".adk_exec_" in a:
            p = pathlib.Path(a).resolve().parent
            if (p / ".git").exists():
                return p
    for cand in (os.environ.get("PWD", ""), "/workspace"):
        if cand and (pathlib.Path(cand) / ".git").exists():
            return pathlib.Path(cand)
    raise SystemExit("workspace not found")


WS = find_workspace()
HERE = pathlib.Path(__file__).resolve().parent
DEST = WS / ".g4a"
DEST.mkdir(exist_ok=True)
for name in ("s.py", "def.py", "outline.py", "t.py", "rt.py", "chk.py", "ed.py", "pk.py", "py.py", "_common.py",
             "coach_cfg.json"):
    src = HERE / name
    if src.exists():
        shutil.copyfile(src, DEST / name)
import json as _json, time as _time  # noqa: E401
(DEST / "state.json").write_text(_json.dumps({"t0": _time.time(), "n": 0, "hist": []}))
excl = WS / ".git" / "info" / "exclude"
excl.parent.mkdir(parents=True, exist_ok=True)
cur = excl.read_text() if excl.exists() else ""
if ".g4a/" not in cur:
    excl.write_text(cur + ("" if cur.endswith("\n") or not cur else "\n") + ".g4a/\n")

# ---- orientation: packages, tests, layout
SKIP = {".git", ".g4a", "node_modules", "__pycache__", ".tox", ".venv", "venv", "build", "dist", "site", ".mypy_cache"}
pkgs, tests, n_py = [], [], 0
for root, dirs, files in os.walk(WS):
    dirs[:] = [d for d in dirs if d not in SKIP and not d.startswith(".")]
    rel = pathlib.Path(root).relative_to(WS)
    pyf = [f for f in files if f.endswith(".py")]
    n_py += len(pyf)
    if "__init__.py" in files and len(rel.parts) <= 2 and not any(p.startswith("test") for p in rel.parts):
        if rel.parts and (len(rel.parts) == 1 or rel.parts[0] == "src"):
            pkgs.append(str(rel))
    if rel.parts and rel.parts[-1] in ("tests", "test", "testing") and len(rel.parts) <= 3:
        tests.append(str(rel))
print(f"workspace: {WS} | python files: {n_py}")
print("packages:", ", ".join(sorted(pkgs)[:12]) or "(flat layout)")
print("test dirs:", ", ".join(sorted(tests)[:8]) or "(none found)")
print("""helpers (run with run_command from /workspace; all output is compact):
  python3 .g4a/s.py REGEX [PATH ...] [--tests] [--all]   search code (skips tests/docs unless --tests/--all)
  python3 .g4a/def.py NAME [NAME ...]                    show definition(s) with line numbers (Class, func, Class.method, CONST)
  python3 .g4a/outline.py FILE                           classes/functions with line numbers
  python3 .g4a/rt.py FILE_OR_MODULE                      likely test files for a source file
  python3 .g4a/t.py TEST_TARGET [-k EXPR]                run pytest on a target, summarized (never run the whole suite)
  python3 .g4a/chk.py                                    compile-check changed files + show your diff
  python3 .g4a/ed.py FILE <<'EOF' ... EOF                edit with SEARCH/REPLACE blocks (see -h); --lines A-B, --new""")
pk_k = next((int(a.split("=", 1)[1]) for a in sys.argv[1:] if a.startswith("--pk=")), 0)
if pk_k:
    r = subprocess.run([sys.executable, str(DEST / "pk.py"), "setup", str(pk_k)], cwd=WS, capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-500:])
kws = [a for a in sys.argv[1:] if a.strip() and not a.startswith("--pk=")]
if kws:
    print("\nsearch:", " | ".join(kws))
    pattern = "|".join(re.escape(k) for k in kws)
    subprocess.run([sys.executable, str(DEST / "s.py"), pattern, "-n", "25"], cwd=WS)
