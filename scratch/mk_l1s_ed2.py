import pathlib
P = pathlib.Path("agent_src/prompts")
DOCS = ("- Documentation tasks (for example titles starting with \U0001F4DD) in projects with a `docs_src/` folder: the hidden "
        "tests run the example programs in `docs_src/` (through `tests/test_tutorial/`), so change the matching example "
        "code there, in every variant of the file (`tutorial001.py`, `tutorial001_py310.py`, `tutorial001_an_py39.py`, ...), "
        "not only the Markdown.\n")
c = (P / "l1s_ed.md").read_text()
anchor = "## Never\n"
assert c.count(anchor) == 1
c = c.replace(anchor, anchor + DOCS)
old = "- Never conclude that no change is needed: every task requires a source change."
assert c.count(old) == 1
c = c.replace(old, "- Never conclude that no change is needed or that it is already done: every task requires a source change, "
                   "and an empty diff always fails.")
(P / "l1s_ed2.md").write_text(c)
p = pathlib.Path("tools/build_bundles.py")
s = p.read_text()
old = '''    "l1p_31b_p2048": dict('''
new = '''    "l1s_e4b_t1024_ed2": dict(model="e4b", prompt="l1s_ed2.md", temperature=0.6, top_p=0.95, max_output_tokens=6144,
                              thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_E4B, setup=True, ed_only=True),
    "l1p_31b_p2048": dict('''
assert s.count(old) == 1; p.write_text(s.replace(old, new)); print("ok")
