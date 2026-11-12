"""Local tests for the toolkit edit helper ed.py."""
import pathlib
import subprocess
import sys
import tempfile

ED = pathlib.Path(__file__).resolve().parents[1] / "agent_src/skills/toolkit/scripts/ed.py"
SRC = '''import os


def total_len(o):
    if hasattr(o, "__len__"):
        total_length = len(o)
    else:
        total_length = 0
    return total_length


class A:
    def f(self):
        return 1

    def g(self):
        return 1
'''


def run(tmp, args, stdin):
    r = subprocess.run([sys.executable, str(ED), *args], input=stdin, capture_output=True, text=True, cwd=tmp)
    return r.returncode, r.stdout


def fresh():
    tmp = pathlib.Path(tempfile.mkdtemp())
    (tmp / "m.py").write_text(SRC)
    return tmp


def blk(s, r):
    return f"<<<<<<< SEARCH\n{s}\n=======\n{r}\n>>>>>>> REPLACE\n"


# 1 exact, with quotes
t = fresh()
rc, out = run(t, ["m.py"], blk('    if hasattr(o, "__len__"):\n        total_length = len(o)',
                                 '    if isinstance(o, str):\n        total_length = len(o.encode("utf-8"))\n'
                                 '    elif hasattr(o, "__len__"):\n        total_length = len(o)'))
assert rc == 0 and "OK: block 1 at line 5" in out, out
assert 'len(o.encode("utf-8"))' in (t / "m.py").read_text()
# 2 two blocks + trailing-whitespace tolerance
t = fresh()
rc, out = run(t, ["m.py"], blk("import os   ", "import os\nimport re") + blk("        total_length = 0", "        total_length = -1"))
assert rc == 0 and "rstrip match" in out and "block 2" in out, out
# 3 indentation shift: SEARCH given without the method indentation; replacement re-indented
t = fresh()
rc, out = run(t, ["m.py"], blk("def g(self):\n    return 1", "def g(self):\n    return 2"))
assert rc == 0 and "indent match" in out, out
assert "    def g(self):\n        return 2" in (t / "m.py").read_text(), (t / "m.py").read_text()
# 4 ambiguous
t = fresh()
rc, out = run(t, ["m.py"], blk("        return 1", "        return 3"))
assert rc == 1 and "matches 2 places" in out, out
# 5 not found -> near miss shown, file unchanged
t = fresh()
rc, out = run(t, ["m.py"], blk('    if hasattr(o, "__length__"):', '    if True:'))
assert rc == 1 and "closest match" in out and "NOT changed" in out, out
assert (t / "m.py").read_text() == SRC
# 6 syntax error refused
t = fresh()
rc, out = run(t, ["m.py"], blk("    return total_length", "    return total_length)"))
assert rc == 1 and "SyntaxError" in out and (t / "m.py").read_text() == SRC, out
# 7 --lines
t = fresh()
rc, out = run(t, ["m.py", "--lines", "9-9"], "    return int(total_length)\n")
assert rc == 0 and "return int(total_length)" in (t / "m.py").read_text(), out
# 8 --new
t = fresh()
rc, out = run(t, ["pkg/new_mod.py", "--new"], "X = 1\n")
assert rc == 0 and (t / "pkg/new_mod.py").read_text() == "X = 1\n", out
rc, out = run(t, ["m.py", "--new"], "X = 1\n")
assert rc == 1 and "already exists" in out
# 9 no block
t = fresh()
rc, out = run(t, ["m.py"], "just text\n")
assert rc == 1 and "no SEARCH/REPLACE block" in out
# 10 non-python file, deletion (empty REPLACE)
t = fresh()
(t / "a.txt").write_text("a\nb\nc\n")
rc, out = run(t, ["a.txt"], "<<<<<<< SEARCH\nb\n=======\n>>>>>>> REPLACE\n")
assert rc == 0 and (t / "a.txt").read_text() == "a\nc\n", ((t / "a.txt").read_text(), out)
print("ed.py tests OK")
# 11 pasted def.py-style line-number prefixes in SEARCH and REPLACE
t = fresh()
rc, out = run(t, ["m.py"], blk('    5      if hasattr(o, "__len__"):\n    6          total_length = len(o)',
                                 '    5      if hasattr(o, "__len__") and o is not None:\n    6          total_length = len(o)'))
assert rc == 0 and "prefixes removed" in out, out
assert 'if hasattr(o, "__len__") and o is not None:\n        total_length = len(o)' in (t / "m.py").read_text()
# 12 ed.py-hint-style prefixes
t = fresh()
rc, out = run(t, ["m.py"], blk("    9| return total_length", "    9| return total_length or 0"))
assert rc == 0 and "return total_length or 0" in (t / "m.py").read_text(), out
print("ed.py prefix tests OK")
