import pathlib
p = pathlib.Path("tools/build_bundles.py")
s = p.read_text()
old = '''L1_EVAL_E4B = dict('''
new = '''L1R_EVAL_E4B = dict(timeout_seconds=180, max_tool_calls=56, max_time_minutes=6, max_turns=84)
L1_EVAL_E4B = dict('''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''    "l1p_31b_p2048": dict('''
new = '''    "l1r_e4b_t1024_ed2": dict(model="e4b", prompt="l1r_coder_ed2.md", temperature=0.6, top_p=0.95, max_output_tokens=6144,
                              thinking_budget=1024, include_thoughts=False, eval=L1R_EVAL_E4B, setup=True,
                              no_submit=True, ed_only=True,
                              reviewer=dict(prompt="reviewer_ed2.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                            thinking_budget=1024, include_thoughts=False)),
    "l1p_31b_p2048": dict('''
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s); print("ok")
