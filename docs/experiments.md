# Experiments

A condensed record of what I tried, in roughly the order I tried it, with the numbers that decided each step.
"Dev" tasks are the competition's public tasks (FastAPI, Rich, Requests, HTTPX). "Held-out" tasks come from
repositories outside that set: OOD-45 and the FreshSWE-Py issue split. Per-task results for each run are in
`results/`.

## 1. Measuring the hardware (Nov 11 to 12)

Before building anything I measured the scorer's setup on a Kaggle 4x L4 machine, using the competition's own vLLM
0.19.1 build and launch settings.

| | Gemma 4 31B (w4a16) | Gemma 4 E4B (w4a16) |
|---|---|---|
| Server start | 345 s | 273 s |
| Decode, 1 stream | 36 tok/s | 96 to 101 tok/s |
| Decode per stream, 4 streams | about 26 tok/s | 57 to 80 tok/s |
| Prefill | about 1,480 tok/s | fast |
| LoRA overhead (rank 8, 1 stream) | -11% | -23% |

Both models emitted parallel tool calls reliably, and ADK sub-agents ran concurrently. LoRA adapters load and take
effect on the quantized base through the scorer's server path.

The scorer's 12-hour limit covers 116 tasks run one at a time, so a bundle has to average about 6 minutes per
task including setup. I wrote `tools/budget.py` to project the total from trace timings before submitting anything.

A vLLM stress test with the scorer's exact launch settings (`g4a/wedge_test.py`) ran 20 load patterns, including four
concurrent 20K-token prompts, without a single hang.

## 2. Own agents on dev tasks (Nov 12 to 13)

I built a lean single agent with a helper toolkit (`agent_src/skills/toolkit`): code search, file outlines, an edit
helper (`ed.py`) that avoids malformed `edit_file` calls, a test runner, and in-band nudges when the agent loops or
explores too long without editing. Variants added a separate coder and reviewer, and a lead agent with three parallel
solvers (P-K).

On dev tasks these looked strong (55 to 67% solved). The coder/reviewer variant became submission 2 and scored 0.10
public, well under the unchanged public Budget-Fit bundle (submission 1, 0.18).

The reason: the dev tasks are much easier than the hidden set, and my agents had been tuned on them. From then on, every
comparison used held-out tasks and kept Budget-Fit as a reference arm. A check on 33 OOD-45 tasks reproduced the
leaderboard order (Budget-Fit 26 vs submission 2's 23, with all six of Budget-Fit's paired wins coming from the other
bundle's 6-minute cap).

## 3. Small model track (Nov 12 to 16)

| Experiment | Result |
|---|---|
| E4B thinking on vs off (30 dev tasks) | 7/30 vs 2/30 |
| LoRA v1 trained on another model's agent trajectories | 1/30 and 0/30; it learned to fire calls fast and repeat them |
| E4B thinking vs Budget-Fit E4B (33 held-out tasks) | 14/33 vs 13/33 |
| Submission 3 (E4B thinking) | 0.06 public |
| Parallel-attempt E4B (anchor plus two solvers in git worktrees, cross-check) | 2 to 3 of 6 in smoke tests; 0.05 public as submission 5 |

The small model stayed far below the 31B one, and the multi-attempt designs never fit the call and time budget well
enough to pay off.

## 4. Budget-Fit variants on held-out tasks (Nov 14 to 18)

| Bundle | Change | Held-out result | Leaderboard |
|---|---|---|---|
| bf_plus | 36 calls, think before editing, regression check | 16/25 vs Budget-Fit 17/25 (FreshSWE); 7/25 vs 7/25 (TPU run) | 0.17 public |
| bf_t10 | 25% more time and calls (10 min, 35 calls) | Not run locally; projected at 9.6 to 10.1 h of the 12-hour limit | 0.18 public |

Budget-Fit hit its 28-call cap on about a third of the hard tasks, which is why bf_t10 tried a bigger budget. It
didn't change the score.

I also got the 31B model running on a TPU v5e-8 (about 73 tok/s decode, 11K tok/s prefill), which gave a second,
faster machine for quality comparisons. Timing does not carry over, so time limits were still checked on L4.

## 5. Why runs fail (Nov 21 to 24)

I classified 180 failed runs on held-out tasks against the reference fixes:

| Failure type | Share |
|---|---|
| Right place, wrong logic | 45% |
| No source change at all | 31% |
| Wrong file | 16% |
| Right file, different region | 6% |
| Missed one of several files | 3% |

Six runs of the same tasks produced nearly identical wrong patches under quite different prompts. The model's fix is
mostly decided by the task, not by the instructions around it.

The changes aimed at specific failure types:

| Bundle | Idea | Result |
|---|---|---|
| bfx2 | Two attempts in parallel (one in a git worktree); keep the patch that passes both attempts' repro scripts | 7/25 vs Budget-Fit 8/25 |
| bf_ed | Recover from malformed edits | 10/30 vs 10/30 |
| bf_ec, bf_t10ec | Commit to a best-guess edit when 5 or fewer calls remain | No gain; on TPU it caused repeated submit loops. 0.18 public as submission 7 |
| bf_ecgr | Small, ranged file reads to delay context compaction | Fewer compactions (1.32 to 0.96 per run), 6/25 vs 8/25 |
| bf_pres | Narrow and preserve existing behavior | 5/14, same as the historical average; identical patches on the target tasks |

A follow-up that would add a second attempt only when the first changed no source (worth one or two tasks in a
simulation over earlier runs) was dropped after reading the harness. ADK compaction summarizes events across all
parallel branches, so parallel attempts corrupt each other's context. Attempts run as AgentTool sub-agents get no
compaction at all, and a sequential version can't work because the first attempt's submit ends the run.

## 6. Missing test libraries (Nov 24 to 26)

A public notebook reported that the grading image lacks `inline_snapshot` and `dirty_equals`, which many FastAPI tests
import, and added a skill that installs stand-ins in the agent's sandbox. I submitted a version of it (submission 8,
0.15 public).

Reading the harness afterwards showed it cannot work. Grading runs in a fresh container built from the original
snapshot, and only the agent's patch is carried over. A CPU test with the official sandbox code confirmed it: the
stand-ins import in the agent's sandbox and are missing in a fresh one (`analysis/envfix_isolation.py`).

## 7. Noise and the final picks (Nov 27 to Dec 3)

I resubmitted the Budget-Fit bundle four times to see the spread. Across nine runs of Budget-Fit and its close variants:

- public: 11, 10, 11, 11, 9, 10, 10, 9, 10 of 58
- private: 7, 11, 9, 7, 9, 8, 8, 11, 9 of 58

Public and private scores of the same run were unrelated. The two runs that scored 11 privately had 10 and 9 publicly,
and the three runs at 11 publicly scored 7, 9 and 7 privately. My final picks were submissions 1 and 6, both 0.18
public. They scored 0.12 and 0.15 privately, so the final score was 0.15 (rank 2,371 of 7,238). A pick that drew 0.18
would have placed between 44th and 305th.

The private board ended with one team at 0.34, three at 0.22, 39 at 0.20 and 262 at 0.18.
