"""Shared helpers for the g4a toolkit (no third-party imports)."""
import os
import pathlib

SKIP_DIRS = {".git", ".g4a", "node_modules", "__pycache__", ".tox", ".nox", ".venv", "venv", "env", "build", "dist",
             "site", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".eggs", "htmlcov"}
DOC_DIRS = {"docs", "doc", "docs_src", "examples", "example", "benchmarks", "benchmark", "scripts", "tools"}
TEST_PARTS = {"tests", "test", "testing", "unittests"}
CODE_EXT = {".py", ".pyi"}
TEXT_EXT = CODE_EXT | {".toml", ".cfg", ".ini", ".txt", ".md", ".rst", ".yaml", ".yml", ".json", ".html", ".jinja",
                       ".j2", ".sql", ".sh", ".js", ".ts", ".css"}


def repo_root() -> pathlib.Path:
    p = pathlib.Path.cwd().resolve()
    for q in (p, *p.parents):
        if (q / ".git").exists():
            return q
    return p


def is_test_path(rel: pathlib.Path) -> bool:
    parts = rel.parts
    name = rel.name
    return (any(x in TEST_PARTS for x in parts[:-1]) or name.startswith("test_") or name.endswith("_test.py")
            or name == "conftest.py")


def is_doc_path(rel: pathlib.Path) -> bool:
    return bool(rel.parts) and rel.parts[0] in DOC_DIRS


def iter_files(root: pathlib.Path, paths=None, include_tests=False, include_docs=False, exts=CODE_EXT):
    bases = [root / p for p in paths] if paths else [root]
    for base in bases:
        if base.is_file():
            yield base
            continue
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for f in sorted(files):
                if f.startswith("."):
                    continue
                fp = pathlib.Path(dirpath) / f
                if fp.suffix not in exts:
                    continue
                try:
                    rel = fp.relative_to(root)
                except ValueError:
                    rel = fp
                if not paths:
                    if not include_tests and is_test_path(rel):
                        continue
                    if not include_docs and is_doc_path(rel):
                        continue
                try:
                    if fp.stat().st_size > 2_000_000:
                        continue
                except OSError:
                    continue
                yield fp


def read(fp: pathlib.Path) -> str:
    try:
        return fp.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def rel(fp: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return str(fp.relative_to(root))
    except ValueError:
        return str(fp)


def clip(s: str, n: int = 200) -> str:
    s = s.rstrip("\n")
    return s if len(s) <= n else s[: n - 3] + "..."


def coach_cfg() -> dict:
    try:
        import json
        p = pathlib.Path(__file__).resolve().parent / "coach_cfg.json"
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:  # noqa: BLE001
        return {}


def solver_id():
    here = pathlib.Path.cwd().resolve()
    return next((p.name[2:] for p in (here, *here.parents) if p.name.startswith(".w") and p.name[2:].isdigit()), None)


def claim_banner() -> None:
    """Inside a solver worktree, tell the solver when another solver already landed a verified fix
    (unless the bundle turned this early stop off: claim_stop=false keeps every attempt running for selection)."""
    coach()
    try:
        me = solver_id()
        if me is None or not coach_cfg().get("claim_stop", True):
            return
        pk = pathlib.Path(os.environ.get("TMPDIR") or "/tmp") / "pk" / "claimed_by"
        if pk.exists():
            who = pk.read_text().strip()
            if who and who != me:
                print(f"[NOTE] solver {who} already landed a verified fix. If your own fix is not verified yet, "
                      f"stop now: claim what you have (python3 .g4a/pk.py claim {me}) and reply DONE.")
    except Exception:  # noqa: BLE001
        pass


def coach() -> None:
    """In-band nudges: warn when the same helper command repeats, and when time/calls pass without any edit."""
    try:
        import json
        import subprocess
        import sys
        import time
        root = repo_root()
        st_path = root / ".g4a" / "state.json"
        st = json.loads(st_path.read_text()) if st_path.exists() else {}
        now = time.time()
        st.setdefault("t0", now)
        st["n"] = st.get("n", 0) + 1
        key = pathlib.Path(sys.argv[0]).name + " " + " ".join(sys.argv[1:])
        hist = st.get("hist", [])
        reps = hist.count(key)
        st["hist"] = (hist + [key])[-12:]
        if reps >= 2:
            print(f"[g4a] You have now run this exact command {reps + 1} times; its output will not change. "
                  "Use what you already learned and do something different.")
        r = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=20)
        edited = bool(r.stdout.strip())
        el = now - st["t0"]
        cfg = coach_cfg()
        dl = cfg.get("deadline_s")   # P-K: solvers must stop by then so the lead has time to select and submit
        me = solver_id()
        if dl is not None and me is not None and el >= float(dl):
            print(f"[g4a] TIME IS UP for solvers ({el:.0f}s elapsed). Stop now: make sure your best fix is in place, "
                  f"run `cd .w{me} && python3 .g4a/pk.py claim {me}`, then reply DONE. No other calls.")
        lim_s, lim_n = float(cfg.get("no_edit_s", 210)), int(cfg.get("no_edit_calls", 20))
        if (not edited and (st["n"] >= lim_n or el >= lim_s) and st.get("warned", 0) < 2
                and st["n"] - st.get("warned_at", -99) >= 4):
            st["warned"] = st.get("warned", 0) + 1
            st["warned_at"] = st["n"]
            print(f"[g4a] {el:.0f}s and {st['n']} helper calls without any edit. Stop exploring: make your best-guess "
                  "fix now, then verify and refine it. An unedited repository always fails.")
        st_path.write_text(json.dumps(st))
    except Exception:  # noqa: BLE001
        pass
