"""Outline a Python file: classes, functions and methods with line ranges and signatures.

python3 .g4a/outline.py FILE [FILE ...]
"""
import ast
import pathlib
import sys

for arg in sys.argv[1:] or ["."]:
    fp = pathlib.Path(arg)
    if not fp.is_file():
        print(f"== {arg}: not a file")
        continue
    src = fp.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        print(f"== {arg}: syntax error line {e.lineno}: {e.msg}")
        continue
    print(f"== {arg} ({len(src.splitlines())} lines)")
    out = []

    def sig(fn) -> str:
        try:
            s = ast.unparse(fn.args)
        except Exception:  # noqa: BLE001
            s = "..."
        s = s if len(s) <= 90 else s[:87] + "..."
        return f"({s})"

    def walk(node, depth):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in ch.bases)[:60]
                out.append(f"{'  ' * depth}{ch.lineno}-{ch.end_lineno} class {ch.name}({bases})")
                walk(ch, depth + 1)
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pre = "async def" if isinstance(ch, ast.AsyncFunctionDef) else "def"
                out.append(f"{'  ' * depth}{ch.lineno}-{ch.end_lineno} {pre} {ch.name}{sig(ch)}")
    walk(tree, 0)
    if len(out) > 220:
        print("\n".join(out[:220]) + f"\n... {len(out) - 220} more")
    else:
        print("\n".join(out) or "(no classes or functions)")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
try:
    from _common import coach  # noqa: E402

    coach()
except Exception:  # noqa: BLE001
    pass
