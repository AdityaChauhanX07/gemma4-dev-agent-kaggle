---
name: toolkit
description: Fast, compact code-navigation and test helpers. Run scripts/install.py once at the very start (optionally with keyword args to search immediately); afterwards use the helpers through run_command.
---
# toolkit

Run once: `run_skill_script(skill_name="toolkit", file_path="scripts/install.py", args=["keyword", ...])`.
It installs helpers into `.g4a/` (excluded from your patch) and prints their usage.

Afterwards call them with `run_command` from `/workspace`:
- `python3 .g4a/s.py REGEX [PATH ...] [--tests] [--all]` search code
- `python3 .g4a/def.py NAME [NAME ...]` show definitions with line numbers
- `python3 .g4a/outline.py FILE` file outline
- `python3 .g4a/rt.py FILE_OR_MODULE` related test files
- `python3 .g4a/t.py TEST_TARGET [-k EXPR]` run targeted tests, summarized
- `python3 .g4a/chk.py` compile-check changed files and show the diff
- `python3 .g4a/ed.py FILE <<'EOF' ... EOF` edit with SEARCH/REPLACE blocks (`--lines A-B`, `--new`)
