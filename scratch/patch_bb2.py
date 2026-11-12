import pathlib
p = pathlib.Path("tools/build_bundles.py")
s = p.read_text()
old = '''    "l1s_e4b_t1024_ed": dict('''
new = '''    "l1r_31b_t512_m6_ed2": dict(model="31b", prompt="l1r_coder_ed2.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                                thinking_budget=512, include_thoughts=False, eval=L1R_EVAL_31B_M6, setup=True,
                                no_submit=True, ed_only=True,
                                reviewer=dict(prompt="reviewer_ed2.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                              thinking_budget=1024, include_thoughts=False)),
    "l1s_e4b_t1024_ed": dict('''
assert s.count(old) == 1; p.write_text(s.replace(old, new)); print("ok")
