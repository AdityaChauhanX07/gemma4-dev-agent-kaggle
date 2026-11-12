import pathlib
p = pathlib.Path("tools/build_bundles.py")
s = p.read_text()
old = '''    tools = ["run_command", "read_file", "edit_file"] + ([] if v.get("no_write_file") else ["write_file"]) + \\
        ["get_status"] + ([] if v.get("no_submit") else ["submit_patch"])'''
new = '''    tools = ["run_command", "read_file"] + ([] if v.get("ed_only") else ["edit_file"]) + \\
        ([] if (v.get("no_write_file") or v.get("ed_only")) else ["write_file"]) + \\
        ["get_status"] + ([] if v.get("no_submit") else ["submit_patch"])'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''            "tools:\\n  - run_command\\n  - read_file\\n  - edit_file\\n  - get_status\\n  - submit_patch\\n"
            "generate_content_config: !include ../configs/reviewer_sampling.yaml\\n")'''
new = '''            "tools:\\n  - run_command\\n  - read_file\\n" + ("" if v.get("ed_only") else "  - edit_file\\n") +
            "  - get_status\\n  - submit_patch\\n"
            "generate_content_config: !include ../configs/reviewer_sampling.yaml\\n")'''
assert s.count(old) == 1, "reviewer tools"
s = s.replace(old, new)
old = '''    "l1p_31b_p2048": dict('''
new = '''    "l1r_31b_t512_m6_ed": dict(model="31b", prompt="l1r_coder_ed.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                               thinking_budget=512, include_thoughts=False, eval=L1R_EVAL_31B_M6, setup=True,
                               no_submit=True, ed_only=True,
                               reviewer=dict(prompt="reviewer_ed.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                             thinking_budget=1024, include_thoughts=False)),
    "l1s_e4b_t1024_ed": dict(model="e4b", prompt="l1s_ed.md", temperature=0.6, top_p=0.95, max_output_tokens=6144,
                             thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_E4B, setup=True, ed_only=True),
    "l1p_31b_p2048": dict('''
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s); print("ok")
