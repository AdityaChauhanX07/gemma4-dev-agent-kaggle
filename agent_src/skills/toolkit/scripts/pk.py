"""Parallel-attempt (P-K) helpers. Run from /workspace (the lead) or from a solver worktree /workspace/.wN.

python3 .g4a/pk.py setup K          create K git worktrees .w1..wK (git-excluded) with the toolkit copied in
python3 .g4a/pk.py claim N          solver N: if the main tree has no fix yet, apply worktree N's diff to it (atomic)
python3 .g4a/pk.py eval             lead: cross-evaluate all candidates and recommend one
python3 .g4a/pk.py apply N|auto     lead: make the main tree contain exactly candidate N's change
python3 .g4a/pk.py show N           print candidate N's diff
Solvers save: /tmp/pk/repro_N.py (exit 0 = expected behavior), /tmp/pk/tests_N.txt (pytest targets), /tmp/pk/summary_N.txt
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

PK = pathlib.Path(os.environ.get("TMPDIR") or "/tmp") / "pk"   # same dir shell commands reach as /tmp/pk (sandbox-aware)
TEST_RESULTS: dict = {}


def _cfg() -> dict:
    try:
        return json.loads((pathlib.Path(__file__).resolve().parent / "coach_cfg.json").read_text())
    except Exception:  # noqa: BLE001
        return {}


CFG = _cfg()
ANCHOR = bool(CFG.get("anchor"))          # candidate 1 is the main tree itself (anchor solver edits /workspace)
ANCHOR_BONUS = float(CFG.get("anchor_bonus", 1.0))


def main_root() -> pathlib.Path:
    p = pathlib.Path.cwd().resolve()
    for q in (p, *p.parents):
        g = q / ".git"
        if g.is_dir():
            return q
        if g.is_file():   # inside a worktree: the main tree is its parent directory
            return q.parent
    return p


ROOT = main_root()


def sh(cmd, cwd=None, env=None, timeout=120):
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
                           shell=isinstance(cmd, str))
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT"


def wt(n) -> pathlib.Path:
    return ROOT if (ANCHOR and int(n) == 1) else ROOT / f".w{n}"


def worktrees():
    out = sorted((int(p.name[2:]), p) for p in ROOT.glob(".w*") if p.name[2:].isdigit() and (p / ".git").exists())
    if ANCHOR:
        out = sorted([x for x in out if x[0] != 1] + [(1, ROOT)])
    return out


def cand_diff(path: pathlib.Path) -> str:
    sh(["git", "add", "-N", "."], cwd=path)
    return sh(["git", "diff", "HEAD", "--", ".", ":(exclude).g4a"], cwd=path)[1]


def is_testish(f: str) -> bool:
    n = pathlib.PurePosixPath(f)
    return (n.name.startswith("test_") or n.name.endswith("_test.py") or n.name == "conftest.py"
            or any(x in ("tests", "test", "testing") for x in n.parts[:-1]))


def source_only(diff: str) -> str:
    """Drop file sections touching tests/config (the grader discards them anyway), bytecode and binary files."""
    sections, cur = [], []
    for line in diff.splitlines(keepends=True):
        if line.startswith("diff --git ") and cur:
            sections.append(cur)
            cur = []
        cur.append(line)
    if cur:
        sections.append(cur)
    out = []
    for sec in sections:
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", sec[0])
        if m:
            f = m.group(2)
            if (is_testish(f) or pathlib.PurePosixPath(f).name in ("pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini")
                    or "__pycache__/" in f or f.endswith((".pyc", ".pyo"))
                    or any(ln.startswith(("GIT binary patch", "Binary files ")) for ln in sec)):
                continue
        out.extend(sec)
    return "".join(out)


def py_ok(path: pathlib.Path) -> bool:
    """Syntax check without writing bytecode into the repository."""
    try:
        compile(path.read_text(encoding="utf-8", errors="replace"), str(path), "exec", dont_inherit=True)
        return True
    except SyntaxError:
        return False
    except Exception:  # noqa: BLE001  (null bytes, odd encodings: not this check's business)
        return True


def env_for(path: pathlib.Path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    extra = [str(p) for p in (path / "src", path) if p.is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(extra + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return env


def root_dirty() -> bool:
    d = sh(["git", "diff", "HEAD", "--stat"], cwd=ROOT)[1].strip()
    u = [x for x in sh(["git", "status", "--porcelain"], cwd=ROOT)[1].splitlines() if x.startswith("??")]
    return bool(d or u)


def reset_root() -> None:
    sh(["git", "checkout", "--", "."], cwd=ROOT)
    sh(["git", "clean", "-fdq"], cwd=ROOT)   # excluded dirs (.wN, .g4a) survive: no -x


def git_apply(p: pathlib.Path):
    code, out = sh(["git", "apply", "--whitespace=nowarn", str(p)], cwd=ROOT)
    if code != 0:
        code, out = sh(["git", "apply", "--3way", "--whitespace=nowarn", str(p)], cwd=ROOT)
    return code, out


def snapshot(n: int):
    p = PK / f"snap_{int(n)}.diff"
    return p.read_text() if p.exists() else None


def apply_to_root(n: int) -> str:
    if ANCHOR and int(n) == 1:
        snap = snapshot(1)
        if snap is not None and source_only(cand_diff(ROOT)) != snap:   # restore exactly what the anchor made
            reset_root()
            PK.mkdir(exist_ok=True)
            (PK / "cand_1.diff").write_text(snap)
            if snap.strip():
                git_apply(PK / "cand_1.diff")
            return "kept the main tree's own fix (candidate 1, restored from its snapshot)"
        return "kept the main tree's own fix (candidate 1)"
    diff = snapshot(n)
    if diff is None:
        diff = source_only(cand_diff(wt(n)))
    if not diff.strip():
        return f"candidate {n} has no source changes"
    PK.mkdir(exist_ok=True)
    prev = PK / "root_before.diff"   # what the main tree holds now (restored if this apply fails)
    prev.write_text(source_only(cand_diff(ROOT)))
    reset_root()
    p = PK / f"cand_{n}.diff"
    p.write_text(diff)
    code, out = git_apply(p)
    if code != 0:
        reset_root()
        restored = prev.read_text().strip() and git_apply(prev)[0] == 0
        return f"FAILED to apply candidate {n}" + (" (main tree restored to its previous fix)" if restored else "") + \
            f": {out[-300:]}"
    stat = sh(["git", "diff", "HEAD", "--stat"], cwd=ROOT)[1].strip().splitlines()
    return f"applied candidate {n} to main tree: " + (stat[-1] if stat else "no diff")


def cmd_setup(k: int) -> None:
    PK.mkdir(exist_ok=True)
    excl = ROOT / ".git" / "info" / "exclude"
    cur = excl.read_text() if excl.exists() else ""
    add = [f".w{i}/" for i in range(0, k + 1) if f".w{i}/" not in cur] + ([".g4a/"] if ".g4a/" not in cur else [])
    if add:
        excl.write_text(cur + ("" if cur.endswith("\n") or not cur else "\n") + "\n".join(add) + "\n")
    if ANCHOR:
        (PK / "active").write_text("solvers running")
    for i in range(0, k + 1):   # .w0 = pristine baseline used only by `eval` to validate repros/tests
        if ANCHOR and i == 1:
            continue
        if not (wt(i) / ".git").exists():
            code, out = sh(["git", "worktree", "add", "--detach", "-f", str(wt(i)), "HEAD"], cwd=ROOT, timeout=300)
            if code != 0:
                print(f"worktree .w{i} failed: {out[-300:]}")
                continue
        if (ROOT / ".g4a").is_dir():
            shutil.copytree(ROOT / ".g4a", wt(i) / ".g4a", dirs_exist_ok=True)
    print(f"ready: {', '.join(f'.w{i}' for i, p in worktrees() if i > 0 and p != ROOT)} | shared notes dir /tmp/pk")


def cmd_claim(n: int) -> None:
    PK.mkdir(exist_ok=True)
    if ANCHOR:   # the main tree belongs to the anchor engineer: never reset it from a copy while solvers run
        print("nothing to claim: the lead compares every copy at the end. Reply with your one-line summary.")
        return
    d = source_only(cand_diff(wt(n)))
    if not d.strip():
        print(f"candidate {n}: no source changes to claim")
        return
    files = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", d, re.M)))
    if not all(py_ok(wt(n) / f) for f in files if f.endswith(".py") and (wt(n) / f).exists()):
        print(f"candidate {n} has a syntax error: fix it, then claim again")
        return
    if not semantic_change(n, files):   # only real code changes may become the main tree's fallback
        print(f"candidate {n} changes no code (comments/whitespace only); it stays in .w{n} for the lead to compare")
        return
    try:
        os.mkdir(PK / "claimed")
    except FileExistsError:
        who = (PK / "claimed_by").read_text().strip() if (PK / "claimed_by").exists() else "?"
        print(f"main tree already holds candidate {who}; your candidate stays in .w{n} for the lead to compare")
        return
    (PK / "claimed_by").write_text(str(n))
    print(apply_to_root(n))


def run_repro(script: pathlib.Path, path: pathlib.Path, timeout: float = 30) -> bool:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="pkrun_") as scratch:
        code, _ = sh([sys.executable, str(script)], cwd=scratch, env=env_for(path), timeout=timeout)
    return code == 0


def changed_lines(diff: str) -> set:
    """Whitespace-insensitive (file, sign, line) set of a diff's changed lines."""
    out, cur = set(), ""
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            cur = ln[6:] if ln.startswith("+++ b/") else ln[4:]
        elif ln[:1] in "+-" and ln[:3] not in ("+++", "---"):
            s = re.sub(r"\s+", "", ln[1:])
            if s:
                out.add((cur, ln[0], s))
    return out


def similarity(a: set, b: set) -> float:
    """Jaccard overlap of two candidates' changed lines (1.0 = same change)."""
    return len(a & b) / len(a | b) if (a or b) else 0.0


def semantic_change(n: int, files: list) -> bool:
    """False when every changed Python file parses to the same AST as the original (comment/whitespace-only edit)."""
    import ast
    base = wt(0)
    if not (base / ".git").exists():
        return True
    for f in files:
        a, b = base / f, wt(n) / f
        if not f.endswith(".py") or not a.exists() or not b.exists():
            return True
        try:
            if ast.dump(ast.parse(a.read_text(errors="replace"))) != ast.dump(ast.parse(b.read_text(errors="replace"))):
                return True
        except Exception:  # noqa: BLE001
            return True
    return False


def related_tests(base: pathlib.Path, files: list, limit: int = 2) -> list:
    """Top related existing test file per changed source file (toolkit rt.py heuristic), run in the pristine copy."""
    srcs = [f for f in files if f.endswith(".py") and not is_testish(f)]
    if not srcs or not (base / ".g4a" / "rt.py").exists():
        return []
    _, out = sh([sys.executable, str(base / ".g4a" / "rt.py"), *srcs[:4]], cwd=base, timeout=20)
    picks, take = [], False
    for ln in out.splitlines():
        if ln.startswith("== tests for"):
            take = True
            continue
        m = re.match(r"^\s+(\S+\.py)\s+\[([^\]]*)\]", ln)
        nm = pathlib.PurePosixPath(m.group(1)).name if m else ""
        if take and m and (nm.startswith("test_") or nm.endswith("_test.py")) and \
                ("imports" in m.group(2) or "name" in m.group(2)):   # test modules only (not tests/data/ inputs)
            if m.group(1) not in picks:
                picks.append(m.group(1))
            take = False   # top-1 per source file
    return picks[:limit]


def cmd_eval() -> None:
    import collections
    import time
    t_start = time.time()
    budget = float(os.environ.get("G4A_PK_EVAL_S") or CFG.get("eval_s", 80))   # well inside the tool-call timeout

    def left() -> float:
        return budget - (time.time() - t_start)
    cands = {}
    PK.mkdir(exist_ok=True)
    for old in PK.glob("snap_*.diff"):
        old.unlink()
    for n, p in worktrees():
        if n == 0:
            continue
        d = source_only(cand_diff(p))
        (PK / f"snap_{n}.diff").write_text(d)   # what apply uses, whatever the checks below do to the trees
        if d.strip():
            cands[n] = d
    if not cands:
        print("NO FIX: neither the main tree nor any solver copy has a source change. Do NOT call submit_patch yet: "
              "fix the issue yourself now in the main tree (find the code with `git grep -n NAME -- '*.py'`, read it, "
              "change it with edit_file), then call submit_patch.")
        return
    repros = {n: PK / f"repro_{n}.py" for n in range(1, 10) if (PK / f"repro_{n}.py").exists()}
    tests = {}
    for n in cands:
        f = PK / f"tests_{n}.txt"
        if f.exists():
            tests[n] = [t for t in f.read_text().split() if t.strip()][:3]
    lines = {n: changed_lines(d) for n, d in cands.items()}
    base = wt(0) if (wt(0) / ".git").exists() else None
    if base is not None:   # a repro only counts if it FAILS on the original code
        invalid = [m for m, sc in repros.items() if run_repro(sc, base, timeout=max(3.0, min(20.0, left() - 50)))]
        for m in invalid:
            repros.pop(m)
    else:
        invalid = []
    # at most 3 test targets (the ones most solvers chose), so the whole eval fits its time budget
    votes = collections.Counter(t for ts in tests.values() for t in dict.fromkeys(ts))
    test_targets = [t for t, _ in votes.most_common(3)]
    auto = []
    if base is not None and len(test_targets) < 2:   # no reliance on solvers: the related tests of the changed files
        changed = sorted({f for d in cands.values() for f in re.findall(r"^\+\+\+ b/(\S+)", d, re.M)})
        auto = [x for x in related_tests(base, changed) if x not in test_targets]
        test_targets += auto[: 2 - len(test_targets)]
    base_red, skipped = [], []
    if base is not None and test_targets:   # keep only targets that pass on the original code (regression guard)
        keep = []
        for t in test_targets:
            if left() < 35:
                skipped.append(t)
                continue
            code, _ = sh([sys.executable, "-m", "pytest", t, "-q", "-x", "-p", "no:cacheprovider"], cwd=base,
                         env=env_for(base), timeout=min(45.0, left() - 30))
            (keep if code == 0 else base_red).append(t)
        test_targets = keep
    global TEST_RESULTS
    TEST_RESULTS = {}
    if test_targets and left() > 20:   # run every candidate's worktree against the chosen tests, in parallel
        from concurrent.futures import ThreadPoolExecutor
        t_lim = min(45.0, left() - 15)

        def _t(n):
            code, _ = sh([sys.executable, "-m", "pytest", *test_targets, "-q", "-x", "-p", "no:cacheprovider"],
                         cwd=wt(n), env=env_for(wt(n)), timeout=t_lim)
            return n, (code == 0 if code != 124 else None)
        with ThreadPoolExecutor(max_workers=len(cands)) as ex:
            TEST_RESULTS = dict(ex.map(_t, list(cands)))
    rows = []
    for n, d in cands.items():
        files = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", d, re.M)))
        added = sum(1 for ln in d.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in d.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        syntax_ok = all(py_ok(wt(n) / f) for f in files if f.endswith(".py") and (wt(n) / f).exists())
        repro_pass = {m: run_repro(s, wt(n), timeout=max(2.0, min(15.0, left() / max(1, len(repros) * len(cands)))))
                      for m, s in repros.items()}
        tpass = TEST_RESULTS.get(n)
        # consensus: how much of this change the other candidates also made (independent attempts that agree are
        # more often right; exact duplicates count 1.0 each)
        agree = round(sum(similarity(lines[n], lines[m]) for m in cands if m != n), 2)
        summ = (PK / f"summary_{n}.txt").read_text().strip()[:200] if (PK / f"summary_{n}.txt").exists() else ""
        semantic = semantic_change(n, files)
        score = (3 * sum(repro_pass.values()) + (4 if tpass else 0) + 2 * agree + (2 if syntax_ok else -10)
                 + (0 if semantic else -6) - 0.01 * (added + removed)
                 + (ANCHOR_BONUS if (ANCHOR and n == 1) else 0))   # the anchor is replaced only on evidence
        rows.append(dict(n=n, files=files, size=f"+{added}/-{removed}", syntax_ok=syntax_ok, code_change=semantic,
                         repro={f"r{m}": int(v) for m, v in repro_pass.items()}, tests=tpass, agree=agree,
                         score=round(score, 2), summary=summ))
    rows.sort(key=lambda r: -r["score"])
    claimed = "1" if ANCHOR else ((PK / "claimed_by").read_text().strip() if (PK / "claimed_by").exists() else "none")
    print(f"main tree holds candidate: {claimed}{' (anchor)' if ANCHOR else ''} | valid repros (fail on original code): {sorted(repros) or 'none'}"
          f"{f' | ignored repros that already pass on original: {invalid}' if invalid else ''} | "
          f"regression tests (green on original): {test_targets or 'none'}{' (auto: ' + ', '.join(auto) + ')' if auto else ''}"
          f"{f' | ignored targets already failing on original: {base_red}' if base_red else ''}"
          f"{f' | skipped (time): {skipped}' if skipped else ''} | eval {time.time() - t_start:.0f}s")
    for r in rows:
        print(json.dumps(r))
    print(f"RECOMMENDED: candidate {rows[0]['n']} (run: python3 .g4a/pk.py apply {rows[0]['n']}"
          f"{'' if str(rows[0]['n']) != claimed else '; already in main tree'})")
    (PK / "recommended").write_text(str(rows[0]["n"]))


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    c = sys.argv[1]
    if c in ("eval", "apply"):   # the lead's phase: solvers are done, main-tree edits are allowed again
        try:
            (PK / "active").unlink()
        except OSError:
            pass
    if c == "setup":
        cmd_setup(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif c == "claim":
        cmd_claim(int(sys.argv[2]))
    elif c == "eval":
        cmd_eval()
    elif c == "apply":
        n = sys.argv[2]
        if n == "auto":
            n = (PK / "recommended").read_text().strip() if (PK / "recommended").exists() else ""
            if not n:
                cmd_eval()
                n = (PK / "recommended").read_text().strip() if (PK / "recommended").exists() else ""
        print(apply_to_root(int(n)) if n else "nothing to apply (see NO FIX above)")
    elif c == "show":
        d = source_only(cand_diff(wt(int(sys.argv[2]))))
        lines = d.splitlines()
        print("\n".join(lines[:150]) + (f"\n... {len(lines) - 150} more lines" if len(lines) > 150 else ""))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
