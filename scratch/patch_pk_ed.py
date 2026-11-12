import pathlib
p = pathlib.Path("tools/build_bundles.py")
s = p.read_text()
old = '''            f"instruction: !include ../prompts/solver_{i}.md\\n"
            "tools:\\n  - run_command\\n  - read_file\\n  - edit_file\\n  - write_file\\n  - get_status\\n"
            "generate_content_config: !include ../configs/solver_sampling.yaml\\n")'''
new = '''            f"instruction: !include ../prompts/solver_{i}.md\\n"
            "tools:\\n  - run_command\\n  - read_file\\n" + ("" if v.get("ed_only") else "  - edit_file\\n  - write_file\\n") +
            "  - get_status\\ngenerate_content_config: !include ../configs/solver_sampling.yaml\\n")'''
assert s.count(old) == 1, "solver tools"; s = s.replace(old, new)
old = '''    "l1r_31b_t0": dict('''
new = '''    "pks4_e4b_t1024_ed": dict(kind="pk", k=4, model="e4b", lead_prompt="pk_lead_s.md", solver_prompt="pk_solver_ed.md",
                              lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                              solver=dict(temperature=0.7, top_p=0.95, max_output_tokens=6144, thinking_budget=1024),
                              eval=PK_EVAL_E4B, setup=True, ed_only=True),
    "l1r_31b_t0": dict('''
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s)

P = pathlib.Path("agent_src/prompts")
t = (P / "pk_solver.md").read_text()
reps = [
 ("- Files: every `read_file`, `edit_file` and `write_file` path MUST start with `.w{{K}}/` (for example `.w{{K}}/src/pkg/module.py`).",
  "- Files: every `read_file` path MUST start with `.w{{K}}/` (for example `.w{{K}}/src/pkg/module.py`). You have no `edit_file` tool: edit with the helper (step 4) after `cd .w{{K}} &&`."),
 ("4. Fix: minimal complete change with `edit_file` (paths start with `.w{{K}}/`), copying `old_string` exactly. Edit source files only, never tests or config.",
  "4. Fix: minimal complete change with the edit helper, run inside your copy:\n"
  "```\ncd .w{{K}} && python3 .g4a/ed.py path/to/file.py <<'EOF'\n<<<<<<< SEARCH\nexact current lines (no line-number prefixes)\n=======\nthe new lines\n>>>>>>> REPLACE\nEOF\n```\n"
  "   Several blocks may follow each other. SEARCH must match one place (add 1 to 3 unchanged lines of context); if it does not match, the helper prints the closest lines to copy. It refuses edits that break Python syntax. Edit source files only, never tests or config."),
 ("- If a tool says a parameter is missing or invalid, your call was malformed. Resend it once with all required parameters and a shorter edit. If it fails again, split the change into several small `edit_file` calls.",
  "- If `ed.py` says SEARCH was not found, copy the closest lines it printed exactly; if it fails twice, use `--lines A-B` with the line numbers it showed."),
]
for a, b in reps:
    assert t.count(a) == 1, a[:50]
    t = t.replace(a, b)
assert "edit_file`" not in t.replace("You have no `edit_file` tool", "")
(P / "pk_solver_ed.md").write_text(t)
print("ok")
