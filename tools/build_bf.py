#!/usr/bin/env python3
"""Build Budget-Fit-derived 31B variants: submissions/01_budgetfit copied unchanged, then exact, asserted edits.

python3 tools/build_bf.py [variant ...]      (default: all)

Every edit is a literal replace that must match exactly once, so each variant's difference from the public
Budget-Fit bundle is explicit (see `diff -r submissions/01_budgetfit bundles/<variant>`).
Budget-Fit: public bundle by bliverrigpdoge (Apache 2.0), LB 0.22 by its author, 0.18 in our submission #1.
"""

from __future__ import annotations

import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_bundles import validate  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = ROOT / "submissions" / "01_budgetfit"
OUT = ROOT / "bundles"
SKILLS = ROOT / "agent_src" / "skills"

# --- edit sets -------------------------------------------------------------------------------------------------

# More tool calls for hard tasks: 28 -> 36, with Budget-Fit's own schedule scaled by the same factor (~1.3).
# Evidence: on FreshSWE's issue split, 25% of the reference agent's solved tasks used more than 28 calls.
C36_PROMPT = [
    ("## Budget: 28 tool calls, 8 minutes", "## Budget: 36 tool calls, 8 minutes"),
    ("- You have at most 28 tool calls and 8 minutes for this task.",
     "- You have at most 36 tool calls and 8 minutes for this task."),
    ("- Use at most about 10 tool calls to find and read the code.",
     "- Use at most about 13 tool calls to find and read the code."),
    ("- By your 12th tool call you must have edited a source file.",
     "- By your 15th tool call you must have edited a source file."),
    ("Runs that are still only reading after 12 calls almost never succeed",
     "Runs that are still only reading after 15 calls almost never succeed"),
    ("Do not start new exploration after your 20th tool call.",
     "Do not start new exploration after your 28th tool call."),
]
C36_EVAL = {"max_tool_calls": (28, 36)}

# Think before the first edit. Evidence: of the reference agent's 123 unresolved FreshSWE issue tasks, 54% edited
# the right files with a wrong fix and 20% missed some of the files the fix needed; only 8% picked a wrong file.
THINK_INSERT = [(
    "### 2. Implement the Solution Directly\n",
    "- Before your first edit, think it through once: the exact behavior the issue asks for (inputs, outputs, "
    "exception types and messages, the edge cases it mentions) and every code path that produces the wrong behavior "
    "(sibling methods, overloads, other branches and callers handling the same case), not just the first match. "
    "Then edit all of them.\n",
)]

# Regression check on the existing test file of the changed module. The scorer grades whole test FILES (targets are
# the files the reference test patch touches), so breaking another test in that file fails the task.
REG_INSERT = [(
    "instead of running the test runner across the repo.\n",
    "- **Regression check before submitting**: run the existing test file that covers the module you changed once, "
    "e.g. `python3 -m pytest tests/test_<module>.py -q 2>&1 | tail -15`. Graders run whole test files, so a failure "
    "caused by your change means the fix is wrong or incomplete: correct it. Failures unrelated to your change can be "
    "ignored.\n",
)]
REG_PROMPT = [
    ("- After your edit: one compile check or one targeted test, a correction if needed, then `submit_patch`.",
     "- After your edit: one targeted test or repro run, the regression check, a correction if needed, then "
     "`submit_patch`."),
    # Budget-Fit's step 4 says to submit "immediately" once the targeted test passes; keep the check before it
    ("- Once your targeted test passes:", "- Once your targeted test and the regression check pass:"),
]

# A 25% bigger budget, nothing else changed: 8 -> 10 minutes and 28 -> 35 tool calls, with Budget-Fit's own
# schedule scaled by the same factor. Evidence: at the scorer's decode speed, thinking agents lose solves to the
# clock (FreshSWE-Py paper); on FreshSWE-hard (c5) Budget-Fit hit its call cap in 10 of 25 tasks and its time cap in 2.
T10_PROMPT = [
    ("## Budget: 28 tool calls, 8 minutes", "## Budget: 35 tool calls, 10 minutes"),
    ("- You have at most 28 tool calls and 8 minutes for this task.",
     "- You have at most 35 tool calls and 10 minutes for this task."),
    ("- Use at most about 10 tool calls to find and read the code.",
     "- Use at most about 12 tool calls to find and read the code."),
    ("- By your 12th tool call you must have edited a source file.",
     "- By your 15th tool call you must have edited a source file."),
    ("Runs that are still only reading after 12 calls almost never succeed",
     "Runs that are still only reading after 15 calls almost never succeed"),
    ("Do not start new exploration after your 20th tool call.",
     "Do not start new exploration after your 25th tool call."),
]
T10_EVAL = {"max_tool_calls": (28, 35), "max_time_minutes": (8, 10)}

# Recovery from garbled edit calls. Evidence (c4, c5, x1, TPU q1 traces): 41 of 659 edit_file calls started an episode
# of calls that ADK rejects with "mandatory input parameters are not present": the model ends new_string with a
# backtick instead of the string delimiter, so the parser swallows old_string (write_file loses filepath the same
# way, 4 of 244). The model then often resends the identical call (up to 56 times), burning turns and time; 3 runs
# ended in such a loop without a fix. run_command (one string argument) never showed the slip in 1,686 calls, so
# the rule moves that one edit to a run_command script. It only applies after the error, so other runs are unchanged.
ED_INSERT = [(
    "- For documentation code tasks (e.g. FastAPI), edit executable code under `docs_src/`.\n",
    "- If `edit_file` or `write_file` answers that mandatory input parameters are not present, that call was garbled "
    "on its way (a string argument was cut off early) and sending it again fails the same way. Do not resend it: make "
    "that same edit with `run_command` instead, putting the exact current lines and the new lines between the triple "
    "quotes (the path and lines below are placeholders):\n"
    "```\n"
    "python3 - <<'EOF'\n"
    "import pathlib\n"
    "p = pathlib.Path(\"src/pkg/module.py\")\n"
    "s = p.read_text()\n"
    "old = r'''exact current lines'''\n"
    "new = r'''replacement lines'''\n"
    "assert s.count(old) == 1, s.count(old)\n"
    "p.write_text(s.replace(old, new))\n"
    "print(\"edited\")\n"
    "EOF\n"
    "```\n"
    "  For a new file, use `cat > path <<'EOF'` with the file text, then `EOF`.\n",
)]

# Commit before the budget runs out. Evidence (x1, TPU q1/ed1 traces): on hidden-like FreshSWE issue tasks, 15 of
# Budget-Fit's 55 failed runs (27%) changed no source file at all, nearly all because the 28 calls ran out while the
# agent was still reading (typer_1788: harness warnings "Only 10 ... Only 2 tool call(s) remaining" on calls 18-28,
# then an edit_file rejected at call 30; the fix other runs found was one line in a file it had read). The existing
# "edit by your 12th call" rule is a count the model does not track; this rule keys on the warning text it sees.
# Threshold 5, not the first warning (10 left): 20 of 101 solved runs made their first source edit after call 18
# (calls 19 to 27), so firing at the first warning would push those runs into an early guess.
# The anchor sentence is shared by Budget-Fit and bf_t10 (T10_PROMPT does not touch it).
COMMIT_INSERT = [(
    "so an edit made in time counts even if you never reach `submit_patch`.\n",
    "- Near the end of the budget the harness adds a `budget_warning` (\"Only N tool call(s) remaining\") to tool "
    "results. Once it says 5 or fewer remain and you have not yet changed a source file, stop reading at once: your "
    "very next call must be `edit_file` (or `write_file`) applying your best-guess fix in the most likely place, even "
    "if you are unsure. A tree with no source change always fails; a best guess sometimes passes.\n",
)]

# No tidying with git. Evidence (336 31B runs): 5 ran git restore/checkout/stash/reset/clean after editing, mostly to
# "clean up" the harness's conftest.py and pytest.ini that git status lists as new files; in packaging_1179 (TPU q1,
# solved by 5 of 6 other runs) `git restore . && git clean -fd` at call 29 erased a submitted 2.7 KB fix and the final
# submission was empty. Rare (about 0.2 task per 58) but free to prevent.
GIT_INSERT = [(
    "- **NEVER run full repository test suites** (e.g., bare `pytest` or `pytest .`) — always specify the exact test "
    "file path.\n",
    "- **NEVER tidy up with git**: do not run `git restore`, `git checkout`, `git stash`, `git reset` or `git clean`, "
    "and do not delete files to clean up before submitting. The `conftest.py` and `pytest.ini` that `git status` lists "
    "as new files belong to the harness: leave them. Leftover scratch scripts are harmless.\n",
)]

# Small reads, so the scorer's context compaction (token threshold 14,336) comes later. Evidence (110 hidden-like
# runs: TPU q1/ed1, x1): the first compaction lands at call ~12 in every outcome group, but it precedes the first
# source edit in 82% of no-source failures (1.86 compactions, 1.18 re-reads of already-read code per run, 12.9 reads
# of which 4.6 whole-file) vs 23% of solved runs (0.74 compactions, 0.29 re-reads, 6.3 reads, 2.3 whole-file).
# read_file without a range returns ~4.8K chars at the median, a ranged read ~2.2K. Association, not proven cause.
READ_INSERT = [(
    "- Read only the specific target files and lines using `read_file` or search tools. Do not wander across unrelated "
    "files.\n",
    "- Keep every tool result small: find the lines first (`git grep -n` or `grep -n`), then call `read_file` with "
    "`start_line` and `end_line` covering at most about 80 lines; never read a whole file, and pipe long command "
    "output through `| head -40` or `| tail -20`. When the conversation grows past about 14,000 tokens, earlier tool "
    "results are replaced by a short summary and the exact code you read is lost, so make your edit before that.\n",
)]

# Narrow and preserve. Evidence (reference fixes from the FreshSWE tasks file vs 250 runs on the 30 hidden-like tasks):
# 81 of 180 failures edit the right region with wrong or incomplete logic, and several tasks fail that way in 9 of 9
# runs. Two promptable kinds: (a) the change is broader than the issue and breaks existing behavior next to it
# (humanize_334: catches OverflowError for every input, the reference only for non-finite values so a too-large
# finite value still raises; click_3211: replaces the old fallback, the reference keeps it when the exception message
# is empty); (b) only part of a multi-part issue is fixed (w3lib_376: "accepts corrupt base64 silently but rejects
# merely unpadded base64", only the first half fixed). bf_think pushed the other way ("edit all code paths").
PRESERVE_INSERT = [(
    "- Strictly adhere to specified error strings, exception types, HTTP status codes, and API signatures.\n",
    "- Change only what the issue asks for. The hidden tests also check the existing behavior right next to your "
    "change, so keep it for every input the issue does not mention: narrow a new `except`, condition or branch to "
    "exactly the cases the issue describes, and keep the old code path (for example the old message or fallback) for "
    "everything else. If the issue states several requirements (watch for \"but\", \"and\", \"also\", \"instead "
    "of\"), satisfy each one.\n",
)]

# Missing test libraries on the scorer. Public notebook jnliang/gemma4-envfix-020x3 and the LocBench-129 census
# (muhammedidris28): the scoring image lacks inline_snapshot and dirty_equals, which many FastAPI test suites import,
# so those tasks fail at collection whatever the fix (21 of the 67 FastAPI public tasks' test patches import them; our
# local eval wheels ship both, which is why our gold check never showed it). The envfix skill writes strict stand-ins
# for the two modules into site-packages when they are missing (agent_src/skills/envfix: modules only, none of the
# notebook's extras). Public LB for their version: 0.20 three times vs a 9.41/58 mean without. The skill call counts
# against the call cap, so the cap goes from 28 to 29 to keep the agent's 28 working calls. No braces in the text.
ENVFIX_INSERT = [(
    "## Workflow\n",
    "\n### 0. One Setup Call First\n"
    "- Your very first tool call, before anything else: `run_skill_script` with `skill_name` \"envfix\" and "
    "`file_path` \"scripts/envfix.py\" (no args). Some test suites import `inline_snapshot` or `dirty_equals`, which "
    "this image does not ship, so their tests cannot even be collected; the skill installs small stand-ins, or skips "
    "if the libraries are present. This one call is the sanctioned exception to the rule about missing packages "
    "below, and it is extra: your 28-call budget is unchanged. Whatever it reports (ENVFIX_DONE, ENVFIX_SKIPPED or "
    "ENVFIX_FAILED), continue with the task and never run it again.\n",
)]
ENVFIX_EVAL = {"max_tool_calls": (28, 29)}
# bf_t10 + envfix: same setup step, the budget sentence names bf_t10's 35 calls, cap 35 -> 36 (on Budget-Fit's file:
# 28 -> 36), time 8 -> 10 minutes as in bf_t10.
ENVFIX_INSERT_T10 = [(ENVFIX_INSERT[0][0], ENVFIX_INSERT[0][1].replace("your 28-call budget", "your 35-call budget"))]
assert ENVFIX_INSERT_T10[0][1] != ENVFIX_INSERT[0][1]
ENVFIX_T10_EVAL = {"max_tool_calls": (28, 36), "max_time_minutes": (8, 10)}

VARIANTS: dict[str, dict] = {
    "bf_envfix": dict(insert_after=ENVFIX_INSERT, eval=ENVFIX_EVAL, skill="envfix"),
    "bf_t10envfix": dict(prompt=T10_PROMPT, insert_after=ENVFIX_INSERT_T10, eval=ENVFIX_T10_EVAL, skill="envfix"),
    "bf_pres": dict(insert_after=PRESERVE_INSERT),
    "bf_ecgr": dict(insert_after=READ_INSERT + ED_INSERT + COMMIT_INSERT + GIT_INSERT),
    "bf_ec": dict(insert_after=ED_INSERT + COMMIT_INSERT),
    "bf_t10ec": dict(prompt=T10_PROMPT, eval=T10_EVAL, insert_after=ED_INSERT + COMMIT_INSERT),
    "bf_ecg": dict(insert_after=ED_INSERT + COMMIT_INSERT + GIT_INSERT),
    "bf_t10ecg": dict(prompt=T10_PROMPT, eval=T10_EVAL, insert_after=ED_INSERT + COMMIT_INSERT + GIT_INSERT),
    "bf_ed": dict(insert_after=ED_INSERT),
    "bf_t10": dict(prompt=T10_PROMPT, eval=T10_EVAL),
    "bf_c36": dict(prompt=C36_PROMPT, eval=C36_EVAL),
    "bf_think": dict(insert_after=THINK_INSERT),
    "bf_reg": dict(prompt=REG_PROMPT, insert_after=REG_INSERT),
    # screening arm: all three changes (single-change arms are kept for ablation if it wins)
    "bf_plus": dict(prompt=C36_PROMPT + REG_PROMPT, insert_after=THINK_INSERT + REG_INSERT, eval=C36_EVAL),
}


def replace_once(text: str, old: str, new: str, where: str) -> str:
    n = text.count(old)
    assert n == 1, f"{where}: expected exactly one {old!r}, found {n}"
    return text.replace(old, new)


def build(name: str, v: dict) -> pathlib.Path:
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(BASE, d)
    sp = d / "prompts" / "system.md"
    t = sp.read_text()
    for old, new in v.get("prompt", []):
        t = replace_once(t, old, new, f"{name}/prompts/system.md")
    for anchor, block in v.get("insert_after", []):
        t = replace_once(t, anchor, anchor + block, f"{name}/prompts/system.md")
    sp.write_text(t)
    ep = d / "eval_config.yaml"
    e = ep.read_text()
    for key, (old, new) in v.get("eval", {}).items():
        e = replace_once(e, f"  {key}: {old}\n", f"  {key}: {new}\n", f"{name}/eval_config.yaml")
    ep.write_text(e)
    for key, (old, new) in v.get("sampling", {}).items():
        cp = d / "configs" / "sampling.yaml"
        cp.write_text(replace_once(cp.read_text(), f"{key}: {old}\n", f"{key}: {new}\n", f"{name}/sampling"))
    if v.get("skill"):
        shutil.copytree(SKILLS / v["skill"], d / "skills" / v["skill"],
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))
        ap = d / "agent.yaml"
        ap.write_text(replace_once(ap.read_text(), "generate_content_config:",
                                   f"skills:\n  - skills/{v['skill']}\ngenerate_content_config:", f"{name}/agent.yaml"))
    return d


if __name__ == "__main__":
    for n in sys.argv[1:] or list(VARIANTS):
        validate(build(n, VARIANTS[n]))
