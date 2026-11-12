"""Find test files most likely to exercise a source file or module.

python3 .g4a/rt.py SOURCE_FILE_OR_DOTTED_MODULE [...]
"""
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import claim_banner, is_test_path, iter_files, read, rel, repo_root  # noqa: E402

root = repo_root()
tests = [fp for fp in iter_files(root, include_tests=True, include_docs=False)
         if is_test_path(pathlib.Path(rel(fp, root))) and fp.name != "conftest.py"]
for target in sys.argv[1:]:
    p = pathlib.Path(target)
    if p.suffix == ".py":
        parts = list(p.with_suffix("").parts)
        if parts and parts[0] == "src":
            parts = parts[1:]
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        mod = ".".join(parts)
    else:
        mod = target
    stem = mod.split(".")[-1] if mod else p.stem
    pkg = mod.rsplit(".", 1)[0] if "." in mod else ""
    pats = [re.compile(rf"^\s*(from\s+{re.escape(mod)}\s+import|import\s+{re.escape(mod)}\b)", re.M)]
    if pkg:
        pats.append(re.compile(rf"^\s*from\s+{re.escape(pkg)}\s+import\s+[^\n]*\b{re.escape(stem)}\b", re.M))
    scored = []
    for fp in tests:
        r = rel(fp, root)
        s, why = 0, []
        name = fp.stem.lower()
        if stem and stem.lower() in name:
            s += 3
            why.append("name")
        src = read(fp)
        if any(px.search(src) for px in pats):
            s += 4
            why.append("imports")
        elif stem and len(stem) > 3 and re.search(rf"\b{re.escape(stem)}\b", src):
            s += 1
            why.append("mentions")
        if s:
            scored.append((s, r, ",".join(why)))
    scored.sort(key=lambda x: (-x[0], x[1]))
    print(f"== tests for {target} (module {mod or '?'}):")
    for s, r, why in scored[:8]:
        print(f"  {r}  [{why}]")
    if not scored:
        print("  none found; try: python3 .g4a/s.py STEM --tests")
claim_banner()
