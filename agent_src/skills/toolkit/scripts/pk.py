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
    return ROOT / f".w{n}"


def worktrees():
    return sorted((int(p.name[2:]), p) for p in ROOT.glob(".w*") if p.name[2:].isdigit() and (p / ".git").exists())


def cand_diff(path: pathlib.Path) -> str:
    sh(["git", "add", "-N", "."], cwd=path)
    return sh(["git", "diff", "HEAD", "--", ".", ":(exclude).g4a"], cwd=path)[1]


def is_testish(f: str) -> bool:
    n = pathlib.PurePosixPath(f)
    return (n.name.startswith("test_") or n.name.endswith("_test.py") or n.name == "conftest.py"
            or any(x in ("tests", "test", "testing") for x in n.parts[:-1]))


def source_only(diff: str) -> str:
    """Drop file sections touching tests/config (the grader discards them anyway)."""
    out, keep = [], True
    for line in diff.splitlines(keepends=True):
        m = re.match(r"^diff --git a/(\S+) b/(\S+)", line)
        if m:
            f = m.group(2)
            keep = not (is_testish(f) or pathlib.PurePosixPath(f).name in
                        ("pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"))
        if keep:
            out.append(line)
    return "".join(out)


def env_for(path: pathlib.Path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    extra = [str(p) for p in (path / "src", path) if p.is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(extra + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return env


def root_dirty() -> bool:
    d = sh(["git", "diff", "HEAD", "--stat"], cwd=ROOT)[1].strip()
    u = [x for x in sh(["git", "status", "--porcelain"], cwd=ROOT)[1].splitlines() if x.startswith("??")]
    return bool(d or u)


def apply_to_root(n: int) -> str:
    diff = source_only(cand_diff(wt(n)))
    if not diff.strip():
        return f"candidate {n} has no source changes"
    sh(["git", "checkout", "--", "."], cwd=ROOT)
    sh(["git", "clean", "-fdq"], cwd=ROOT)   # excluded dirs (.wN, .g4a) survive: no -x
    p = PK / f"cand_{n}.diff"
    PK.mkdir(exist_ok=True)
    p.write_text(diff)
    code, out = sh(["git", "apply", "--whitespace=nowarn", str(p)], cwd=ROOT)
    if code != 0:
        code, out = sh(["git", "apply", "--3way", "--whitespace=nowarn", str(p)], cwd=ROOT)
    stat = sh(["git", "diff", "HEAD", "--stat"], cwd=ROOT)[1].strip().splitlines()
    return (f"applied candidate {n} to main tree: " + (stat[-1] if stat else "no diff")) if code == 0 else \
        f"FAILED to apply candidate {n}: {out[-400:]}"


def cmd_setup(k: int) -> None:
    PK.mkdir(exist_ok=True)
    excl = ROOT / ".git" / "info" / "exclude"
    cur = excl.read_text() if excl.exists() else ""
    add = [f".w{i}/" for i in range(0, k + 1) if f".w{i}/" not in cur] + ([".g4a/"] if ".g4a/" not in cur else [])
    if add:
        excl.write_text(cur + ("" if cur.endswith("\n") or not cur else "\n") + "\n".join(add) + "\n")
    for i in range(0, k + 1):   # .w0 = pristine baseline used only by `eval` to validate repros/tests
        if not (wt(i) / ".git").exists():
            code, out = sh(["git", "worktree", "add", "--detach", "-f", str(wt(i)), "HEAD"], cwd=ROOT, timeout=300)
            if code != 0:
                print(f"worktree .w{i} failed: {out[-300:]}")
                continue
        if (ROOT / ".g4a").is_dir():
            shutil.copytree(ROOT / ".g4a", wt(i) / ".g4a", dirs_exist_ok=True)
    print(f"ready: {', '.join(f'.w{i}' for i, _ in worktrees() if i > 0)} | shared notes dir /tmp/pk")


def cmd_claim(n: int) -> None:
    PK.mkdir(exist_ok=True)
    if not source_only(cand_diff(wt(n))).strip():
        print(f"candidate {n}: no source changes to claim")
        return
    try:
        os.mkdir(PK / "claimed")
    except FileExistsError:
        who = (PK / "claimed_by").read_text().strip() if (PK / "claimed_by").exists() else "?"
        print(f"main tree already holds candidate {who}; your candidate stays in .w{n} for the lead to compare")
        return
    (PK / "claimed_by").write_text(str(n))
    print(apply_to_root(n))


def run_repro(script: pathlib.Path, path: pathlib.Path) -> bool:
    code, _ = sh([sys.executable, str(script)], cwd=path, env=env_for(path), timeout=30)
    return code == 0


def cmd_eval() -> None:
    cands = {}
    for n, p in worktrees():
        if n == 0:
            continue
        d = source_only(cand_diff(p))
        if d.strip():
            cands[n] = d
    if not cands:
        print("no candidates with source changes; fix the issue yourself in the main tree")
        return
    repros = {n: PK / f"repro_{n}.py" for n in range(1, 10) if (PK / f"repro_{n}.py").exists()}
    tests = {}
    for n in cands:
        f = PK / f"tests_{n}.txt"
        if f.exists():
            tests[n] = [t for t in f.read_text().split() if t.strip()][:3]
    norm = {n: re.sub(r"\s+", "", "".join(ln for ln in d.splitlines() if ln[:1] in "+-" and ln[:3] not in ("+++", "---")))
            for n, d in cands.items()}
    base = wt(0) if (wt(0) / ".git").exists() else None
    if base is not None:   # a repro only counts if it FAILS on the original code
        invalid = [m for m, sc in repros.items() if run_repro(sc, base)]
        for m in invalid:
            repros.pop(m)
    else:
        invalid = []
    test_targets = sorted({t for ts in tests.values() for t in ts})
    base_red = []
    if base is not None and test_targets:   # keep only targets that pass on the original code (regression guard)
        keep = []
        for t in test_targets:
            code, _ = sh([sys.executable, "-m", "pytest", t, "-q", "-x", "-p", "no:cacheprovider"], cwd=base,
                         env=env_for(base), timeout=90)
            (keep if code == 0 else base_red).append(t)
        test_targets = keep
    global TEST_RESULTS
    TEST_RESULTS = {}
    if test_targets:   # run every candidate's worktree against the union of solver-chosen tests, in parallel
        from concurrent.futures import ThreadPoolExecutor

        def _t(n):
            code, _ = sh([sys.executable, "-m", "pytest", *test_targets, "-q", "-x", "-p", "no:cacheprovider"],
                         cwd=wt(n), env=env_for(wt(n)), timeout=90)
            return n, (code == 0 if code != 124 else None)
        with ThreadPoolExecutor(max_workers=len(cands)) as ex:
            TEST_RESULTS = dict(ex.map(_t, list(cands)))
    rows = []
    for n, d in cands.items():
        files = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", d, re.M)))
        added = sum(1 for ln in d.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in d.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        syntax_ok = all(sh([sys.executable, "-m", "py_compile", str(wt(n) / f)])[0] == 0 for f in files if f.endswith(".py")
                        and (wt(n) / f).exists())
        repro_pass = {m: run_repro(s, wt(n)) for m, s in repros.items()}
        tpass = TEST_RESULTS.get(n)
        agree = sum(1 for m in cands if m != n and norm[m] == norm[n])
        summ = (PK / f"summary_{n}.txt").read_text().strip()[:200] if (PK / f"summary_{n}.txt").exists() else ""
        score = (3 * sum(repro_pass.values()) + (4 if tpass else 0) + 2 * agree + (2 if syntax_ok else -10)
                 - 0.01 * (added + removed))
        rows.append(dict(n=n, files=files, size=f"+{added}/-{removed}", syntax_ok=syntax_ok,
                         repro={f"r{m}": int(v) for m, v in repro_pass.items()}, tests=tpass, agree=agree,
                         score=round(score, 2), summary=summ))
    rows.sort(key=lambda r: -r["score"])
    claimed = (PK / "claimed_by").read_text().strip() if (PK / "claimed_by").exists() else "none"
    print(f"main tree holds candidate: {claimed} | valid repros (fail on original code): {sorted(repros) or 'none'}"
          f"{f' | ignored repros that already pass on original: {invalid}' if invalid else ''} | "
          f"regression tests (green on original): {test_targets or 'none'}"
          f"{f' | ignored targets already failing on original: {base_red}' if base_red else ''}")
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
        print(apply_to_root(int(n)) if n else "nothing to apply")
    elif c == "show":
        d = source_only(cand_diff(wt(int(sys.argv[2]))))
        lines = d.splitlines()
        print("\n".join(lines[:150]) + (f"\n... {len(lines) - 150} more lines" if len(lines) > 150 else ""))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
