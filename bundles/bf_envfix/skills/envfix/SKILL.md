---
name: envfix
description: Installs stand-ins for two test libraries (inline_snapshot, dirty_equals) that the task image lacks, so tests that import them can run. One call; skips when both already import.
---

# envfix

Run once at task start, before anything else:

`run_skill_script(skill_name="envfix", file_path="scripts/envfix.py", args={})`

- Writes two small stand-in modules into the interpreter's site-packages only when the real libraries are missing.
- Reports `ENVFIX_DONE`, `ENVFIX_SKIPPED` (already present) or `ENVFIX_FAILED`; either way, continue with the task.
- Do not run it twice.

Credits: stand-in modules from LocBench-129 (`test_deps_standins`) by muhammedidris28, Apache-2.0; packaging idea from
the public Kaggle notebook jnliang/gemma4-envfix-020x3. Only the two modules are installed (no other changes).
