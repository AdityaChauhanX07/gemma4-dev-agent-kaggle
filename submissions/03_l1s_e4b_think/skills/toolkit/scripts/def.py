"""Show the source of definitions (functions, classes, methods, module constants) with line numbers.

python3 .g4a/def.py NAME [NAME ...] [--tests] [--max-lines N]
NAME forms: func, Class, Class.method, pkg.module.func, pkg.module.Class.method, CONSTANT
"""
import argparse
import ast
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import claim_banner, iter_files, read, rel, repo_root  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--tests", action="store_true")
ap.add_argument("--max-lines", type=int, default=120)
a = ap.parse_args()
root = repo_root()


def defs_in(tree):
    """Yield (qualname, node, kind) for defs; assignments at module/class level as constants."""
    stack = [(tree, "")]
    while stack:
        node, prefix = stack.pop()
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                q = f"{prefix}{ch.name}"
                yield q, ch, "class" if isinstance(ch, ast.ClassDef) else "def"
                if isinstance(ch, ast.ClassDef) or prefix == "":
                    stack.append((ch, q + "."))
            elif isinstance(ch, (ast.Assign, ast.AnnAssign)) and isinstance(node, (ast.Module, ast.ClassDef)):
                targets = ch.targets if isinstance(ch, ast.Assign) else [ch.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        yield f"{prefix}{t.id}", ch, "assign"


def module_of(fp: pathlib.Path) -> str:
    r = pathlib.Path(rel(fp, root)).with_suffix("")
    parts = list(r.parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


total_printed = 0
for name in a.names:
    last = name.split(".")[-1]
    rx = re.compile(rf"(def|class)\s+{re.escape(last)}\b|^\s*{re.escape(last)}\s*[:=]", re.M)
    matches = []
    for fp in iter_files(root, include_tests=a.tests):
        src = read(fp)
        if not rx.search(src):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        mod = module_of(fp)
        for q, node, kind in defs_in(tree):
            full = f"{mod}.{q}" if mod else q
            if q == name or full == name or full.endswith("." + name) or (q.split(".")[-1] == name):
                matches.append((fp, node, kind, q, src))
    if not matches:
        print(f"== {name}: no definition found" + ("" if a.tests else " outside tests (try --tests)"))
        continue
    exact = [m for m in matches if m[3] == name or m[3].endswith("." + name)]
    matches = exact or matches
    if len(matches) > 6:
        print(f"== {name}: {len(matches)} definitions; locations:")
        for fp, node, kind, q, _ in matches[:30]:
            print(f"  {rel(fp, root)}:{node.lineno} {kind} {q}")
        continue
    for fp, node, kind, q, src in matches:
        lines = src.splitlines()
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        end = getattr(node, "end_lineno", node.lineno) or node.lineno
        n = end - start + 1
        print(f"== {rel(fp, root)}:{start}-{end} {kind} {q} ({n} lines)")
        budget = a.max_lines if len(matches) == 1 else max(40, a.max_lines // len(matches))
        for i in range(start - 1, min(end, start - 1 + budget)):
            print(f"{i + 1:>5}  {lines[i]}")
        if n > budget:
            print(f"  ... {n - budget} more lines (read_file {rel(fp, root)} {start + budget} {end})")
        total_printed += min(n, budget)
claim_banner()
