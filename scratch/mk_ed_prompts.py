import pathlib
P = pathlib.Path("agent_src/prompts")
ED_STEP = """4. Edit: make the minimal complete fix with the edit helper (you have no `edit_file` tool):
```
python3 .g4a/ed.py path/to/file.py <<'EOF'
<<<<<<< SEARCH
exact current lines, copied from def.py/read_file output without the line-number prefixes
=======
the new lines
>>>>>>> REPLACE
EOF
```
   Several SEARCH/REPLACE blocks may follow each other in one call. SEARCH must match exactly one place: include 1 to 3 unchanged lines around the change. If SEARCH does not match, the helper prints the closest lines: copy them exactly and retry. It refuses edits that break Python syntax and shows where. `--lines A-B` replaces lines A..B with the heredoc; `--new` creates a new file. Edit source files only. Never rewrite a whole existing file; change only the lines that need to change."""
HELPER = "- `python3 .g4a/chk.py` compile-checks your changes and shows your diff."
HELPER_ED = HELPER + "\n- `python3 .g4a/ed.py FILE <<'EOF' ... EOF` edits a file with SEARCH/REPLACE blocks (see step 4)."
LOOP_OLD = "- If a tool says a parameter is missing or invalid, your call was malformed. Resend it once with all required parameters and a shorter edit. If it fails again, split the change into several small `edit_file` calls."
LOOP_NEW = "- If `ed.py` reports that SEARCH was not found, copy the closest lines it printed exactly; if it fails twice, use `--lines A-B` with the line numbers it showed."

for src, dst in [("l1r_coder.md", "l1r_coder_ed.md"), ("l1s_system.md", "l1s_ed.md")]:
    s = (P / src).read_text()
    step = [l for l in s.splitlines() if l.startswith("4. Edit:")]
    assert len(step) == 1, src
    for a, b in [(step[0], ED_STEP), (HELPER, HELPER_ED), (LOOP_OLD, LOOP_NEW)]:
        assert s.count(a) == 1, (src, a[:50])
        s = s.replace(a, b)
    assert "edit_file" not in s.replace("you have no `edit_file` tool", ""), src
    (P / dst).write_text(s)
    print("wrote", dst)

s = (P / "reviewer.md").read_text()
for a, b in [("implement the fix yourself (minimal, with `edit_file`)", "implement the fix yourself (minimal, with `python3 .g4a/ed.py`)"),
             ("fix it with `edit_file` and re-run the test",
              "fix it with `python3 .g4a/ed.py FILE <<'EOF'` SEARCH/REPLACE blocks (you have no `edit_file` tool) and re-run the test"),
             ("`python3 .g4a/t.py TEST_FILE [-k EXPR]` (run targeted tests, summarized).",
              "`python3 .g4a/t.py TEST_FILE [-k EXPR]` (run targeted tests, summarized), `python3 .g4a/ed.py FILE <<'EOF' ... EOF` "
              "(edit with SEARCH/REPLACE blocks: `<<<<<<< SEARCH`, exact old lines, `=======`, new lines, `>>>>>>> REPLACE`).")]:
    assert s.count(a) == 1, a[:40]
    s = s.replace(a, b)
(P / "reviewer_ed.md").write_text(s)
print("wrote reviewer_ed.md")
