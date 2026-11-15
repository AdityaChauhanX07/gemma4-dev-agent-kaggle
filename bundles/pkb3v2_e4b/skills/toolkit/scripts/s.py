"""Search code with a Python regex. Default: source .py files, skipping tests/docs.

python3 .g4a/s.py REGEX [PATH ...] [--tests] [--all] [-i] [-n MAX] [-C CONTEXT]
"""
import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _common import claim_banner, TEXT_EXT, CODE_EXT, clip, iter_files, read, rel, repo_root  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("pattern")
ap.add_argument("paths", nargs="*")
ap.add_argument("--tests", action="store_true", help="include test files")
ap.add_argument("--all", action="store_true", help="include tests, docs and non-Python text files")
ap.add_argument("-i", action="store_true")
ap.add_argument("-n", type=int, default=40)
ap.add_argument("-C", type=int, default=0)
a = ap.parse_args()
try:
    rx = re.compile(a.pattern, re.I if a.i else 0)
except re.error:
    rx = re.compile(re.escape(a.pattern), re.I if a.i else 0)
root = repo_root()
hits, files_hit, shown = 0, {}, 0
out = []
for fp in iter_files(root, a.paths or None, include_tests=a.tests or a.all, include_docs=a.all,
                     exts=TEXT_EXT if a.all else CODE_EXT):
    lines = read(fp).splitlines()
    for i, line in enumerate(lines):
        if rx.search(line):
            hits += 1
            r = rel(fp, root)
            files_hit[r] = files_hit.get(r, 0) + 1
            if shown < a.n:
                shown += 1
                if a.C:
                    lo, hi = max(0, i - a.C), min(len(lines), i + a.C + 1)
                    out.append(f"{r}:{i + 1}:")
                    out += [f"  {j + 1:>5}{'>' if j == i else ' '} {clip(lines[j], 160)}" for j in range(lo, hi)]
                else:
                    out.append(f"{r}:{i + 1}: {clip(line.strip(), 180)}")
print("\n".join(out) if out else f"no matches for {a.pattern!r}" + ("" if (a.tests or a.all) else " (tests/docs skipped; try --all)"))
if hits > shown:
    top = sorted(files_hit.items(), key=lambda kv: -kv[1])[:10]
    print(f"... {hits - shown} more hits ({hits} total in {len(files_hit)} files). Top files: " +
          ", ".join(f"{f}({c})" for f, c in top))
claim_banner()
