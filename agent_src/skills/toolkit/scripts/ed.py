"""Edit a file with SEARCH/REPLACE blocks read from stdin (use a quoted heredoc), or replace a line range.

  python3 .g4a/ed.py FILE <<'EOF'
  <<<<<<< SEARCH
  exact old lines (copy them from def.py / read output, without line-number prefixes)
  =======
  new lines
  >>>>>>> REPLACE
  EOF

  python3 .g4a/ed.py FILE --lines 120-135 <<'EOF'      replace lines 120..135 (inclusive) with stdin
  python3 .g4a/ed.py FILE --new <<'EOF'                create a NEW file with stdin as content

Several blocks may follow each other. SEARCH must match exactly one place; it is matched exactly, then ignoring
trailing whitespace, then ignoring a uniform indentation shift (the replacement is re-indented the same way).
The file is written only if every block applies and (for .py files) the result still compiles.
"""
import atexit
import difflib
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
try:
    from _common import claim_banner   # time banner for P-K solvers (no-op elsewhere)
    atexit.register(claim_banner)
except Exception:  # noqa: BLE001
    pass

PREFIX = re.compile(r"^\s*\d+(?:  |\| ?|\t)")
BLOCK = re.compile(r"^<{5,9} SEARCH[^\n]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} REPLACE[^\n]*$", re.S | re.M)


def die(msg: str) -> None:
    print(msg)
    sys.exit(1)


def indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def find(lines: list[str], search: list[str]) -> tuple[list[int], str, str]:
    """Return (start indices, mode, indent delta). Modes: exact, rstrip, indent."""
    n = len(search)
    if n == 0:
        return [], "empty", ""
    hits = [i for i in range(len(lines) - n + 1) if lines[i:i + n] == search]
    if hits:
        return hits, "exact", ""
    rs = [s.rstrip() for s in search]
    lr = [s.rstrip() for s in lines]
    hits = [i for i in range(len(lines) - n + 1) if lr[i:i + n] == rs]
    if hits:
        return hits, "rstrip", ""
    first = next((s for s in search if s.strip()), None)
    if first is None:
        return [], "none", ""
    hits, delta = [], None
    for i in range(len(lines) - n + 1):
        cand = lr[i:i + n]
        anchor = next((c for c, s in zip(cand, rs) if s.strip()), None)
        if anchor is None or anchor.strip() != first.strip():
            continue
        d_have, d_want = indent_of(anchor), indent_of(first)
        ok = True
        for c, s in zip(cand, rs):
            if not s.strip():
                if c.strip():
                    ok = False
                    break
                continue
            if d_have.startswith(d_want):
                want = d_have[len(d_want):] + s
            elif d_want.startswith(d_have):
                want = s[len(d_want) - len(d_have):] if s.startswith(d_want[: len(d_want) - len(d_have)]) else None
            else:
                want = None
            if want is None or c != want:
                ok = False
                break
        if ok:
            hits.append(i)
            delta = (d_want, d_have)
    if hits:
        return hits, "indent", repr(delta)
    return [], "none", ""


def reindent(repl: list[str], delta: str) -> list[str]:
    d_want, d_have = eval(delta)  # noqa: S307 (our own repr of two strings)
    out = []
    for s in repl:
        if not s.strip():
            out.append(s)
        elif s.startswith(d_want):
            out.append(d_have + s[len(d_want):])
        else:
            out.append(d_have + s.lstrip() if not d_want else s)
    return out


def near(lines: list[str], search: list[str]) -> str:
    n = max(1, len(search))
    key = "\n".join(s.strip() for s in search)
    scored = []
    for i in range(0, max(1, len(lines) - n + 1)):
        win = "\n".join(s.strip() for s in lines[i:i + n])
        scored.append((difflib.SequenceMatcher(None, key, win).quick_ratio(), i))
    scored.sort(reverse=True)
    best = []
    for _, i in scored[:40]:
        win = "\n".join(s.strip() for s in lines[i:i + n])
        best.append((difflib.SequenceMatcher(None, key, win).ratio(), i))
    best.sort(reverse=True)
    out, used = [], []
    for r, i in best:
        if any(abs(i - u) < n for u in used):
            continue
        used.append(i)
        out.append(f"--- closest match ({r:.0%}) at lines {i + 1}-{i + n}:")
        out += [f"{k + 1:5d}| {lines[k]}" for k in range(i, min(len(lines), i + n))]
        if len(used) == 2:
            break
    return "\n".join(out)


def check_py(path: pathlib.Path, text: str) -> str:
    if path.suffix != ".py":
        return ""
    try:
        compile(text, str(path), "exec")
    except SyntaxError as e:
        ls = text.splitlines()
        ln = e.lineno or 1
        ctx = "\n".join(f"{k:5d}| {ls[k - 1]}" for k in range(max(1, ln - 3), min(len(ls), ln + 2) + 1))
        return f"SyntaxError: {e.msg} (line {ln}); file NOT changed. Context after your edit:\n{ctx}"
    return ""


def guard(path: pathlib.Path) -> None:
    """While parallel solvers run next to an engineer who edits /workspace itself (P-K anchor mode), solvers may only
    edit inside their own copy .wN; refuse main-tree edits instead of silently overwriting that engineer's work."""
    import os
    flag = pathlib.Path(os.environ.get("TMPDIR") or "/tmp") / "pk" / "active"
    if not flag.exists():
        return
    full = path.resolve() if path.is_absolute() else (pathlib.Path.cwd() / path).resolve()
    if any(q.name.startswith(".w") and q.name[2:].isdigit() for q in (full, *full.parents)):
        return
    die(f"REFUSED: {path} is in the main tree, which another engineer is editing right now. Edit inside YOUR copy: "
        f"`cd .wN && python3 .g4a/ed.py {path} <<'EOF' ...` (N = your number). Nothing was changed.")


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        die(__doc__)
    path = pathlib.Path(args[0])
    guard(path)
    data = sys.stdin.read()
    if "--new" in args:
        if path.exists():
            die(f"{path} already exists; use SEARCH/REPLACE blocks or --lines to change it")
        err = check_py(path, data)
        if err:
            die(err)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if data.endswith("\n") else data + "\n")
        print(f"OK: created {path} ({len(data.splitlines())} lines)")
        return
    if not path.is_file():
        die(f"no such file: {path}")
    old_text = path.read_text()
    trailing_nl = old_text.endswith("\n")
    lines = old_text.splitlines()
    if "--lines" in args:
        spec = args[args.index("--lines") + 1] if args.index("--lines") + 1 < len(args) else ""
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", spec)
        if not m:
            die("--lines needs A-B, e.g. --lines 120-135")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if not (1 <= a <= b <= len(lines)):
            die(f"line range {a}-{b} outside 1-{len(lines)}")
        new_lines = lines[: a - 1] + data.rstrip("\n").split("\n") + lines[b:]
        applied = [f"lines {a}-{b}"]
    else:
        blocks = BLOCK.findall(data)
        if not blocks:
            die("no SEARCH/REPLACE block found. Format:\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE")
        new_lines, applied = lines, []
        for k, (s, r) in enumerate(blocks, 1):
            search = s.rstrip("\n").split("\n") if s.strip("\n") else []
            repl = r.rstrip("\n").split("\n") if r.strip("\n") else []
            hits, mode, delta = find(new_lines, search)
            if not hits and search and all(PREFIX.match(x) for x in search if x.strip()):
                search = [PREFIX.sub("", x, count=1) for x in search]   # pasted line-number prefixes
                if repl and all(PREFIX.match(x) for x in repl if x.strip()):
                    repl = [PREFIX.sub("", x, count=1) for x in repl]
                hits, mode, delta = find(new_lines, search)
                mode = mode if not hits else mode + ", line-number prefixes removed"
            if mode == "empty":
                die(f"block {k}: SEARCH is empty")
            if not hits:
                die(f"block {k}: SEARCH text not found in {path}; file NOT changed.\n" + near(new_lines, search))
            if len(hits) > 1:
                die(f"block {k}: SEARCH matches {len(hits)} places (lines {', '.join(str(h + 1) for h in hits[:8])}); "
                    "add surrounding lines to make it unique. File NOT changed.")
            i = hits[0]
            if mode.startswith("indent"):
                repl = reindent(repl, delta)
            new_lines = new_lines[:i] + repl + new_lines[i + len(search):]
            applied.append(f"block {k} at line {i + 1}" + ("" if mode == "exact" else f" ({mode} match)"))
    new_text = "\n".join(new_lines) + ("\n" if trailing_nl or not new_lines else "")
    err = check_py(path, new_text)
    if err:
        die(err)
    if new_text == old_text:
        die("the edit changes nothing (REPLACE equals SEARCH)")
    path.write_text(new_text)
    diff = list(difflib.unified_diff(old_text.splitlines(), new_text.splitlines(), str(path), str(path), n=1, lineterm=""))
    print(f"OK: {'; '.join(applied)}")
    print("\n".join(diff[2:62]) + ("\n... (diff truncated)" if len(diff) > 62 else ""))


if __name__ == "__main__":
    main()
