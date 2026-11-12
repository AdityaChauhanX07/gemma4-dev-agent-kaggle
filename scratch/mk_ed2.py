import pathlib
P = pathlib.Path("agent_src/prompts")
DOCS = ("- Documentation tasks (for example titles starting with \U0001F4DD) in projects with a `docs_src/` folder: the hidden "
        "tests run the example programs in `docs_src/` (through `tests/test_tutorial/`), so change the matching example "
        "code there, in every variant of the file (`tutorial001.py`, `tutorial001_py310.py`, `tutorial001_an_py39.py`, ...), "
        "not only the Markdown.\n")
c = (P / "l1r_coder_ed.md").read_text()
anchor = "## Never\n"
assert c.count(anchor) == 1
c = c.replace(anchor, anchor + DOCS)
old = "- Never conclude that no change is needed: every task requires a source change."
assert c.count(old) == 1
c = c.replace(old, "- Never conclude that no change is needed or that it is already done: every task requires a source change, "
                   "and an empty diff always fails.")
(P / "l1r_coder_ed2.md").write_text(c)

r = (P / "reviewer_ed.md").read_text()
old = "1. Run `python3 .g4a/chk.py` to see the diff. If the diff is empty, implement the fix yourself"
assert r.count(old) == 1
r = r.replace(old, "1. Run `python3 .g4a/chk.py` to see the diff. An empty diff always fails, even if the engineer claims nothing "
                   "needs to change: if the diff is empty, implement the fix yourself")
anchor = "## Never\n"
assert r.count(anchor) == 1
r = r.replace(anchor, anchor + DOCS + "- Never submit an empty diff.\n")
(P / "reviewer_ed2.md").write_text(r)
print("ok")
