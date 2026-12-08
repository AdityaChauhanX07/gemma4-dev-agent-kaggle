# gemma4-dev-agent-kaggle

My entry for Kaggle's [Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)
(November to December 2026).

The competition asks for an agent that fixes real GitHub issues in Python repositories. The model is fixed: Gemma 4
(31B, or one of the small variants), served by vLLM on 4x NVIDIA L4. An entry is not code but a declarative bundle:
an ADK agent definition in YAML, prompts, optional skills, and sampling and budget settings. The scorer runs the bundle
on 116 hidden tasks within a 12-hour limit, and a task counts as solved when its hidden tests pass.

**Result:** 0.18 on the public leaderboard (11 of 58 tasks), 0.15 on the private leaderboard (9 of 58), final rank
2,323 of 7,142.

This repository has the agents I built, the evaluation setup I used to compare them, all eight bundles I submitted,
and the per-task results of the evaluation runs. A summary of every experiment and what came out of it is in
[docs/experiments.md](docs/experiments.md), and the full story is in the Kaggle writeup:
[12 submissions and a lot of noise: what I learned tuning a Gemma 4 coding agent](https://www.kaggle.com/competitions/gemma-4-developer-agent/writeups/12-submissions-and-a-lot-of-noise).

## Repository layout

| Path | What it is |
|---|---|
| `agent_src/` | Prompts and skills. `toolkit` holds helper scripts the agent runs as skill scripts (search, outline, edit, test runner). `envfix` is the test-library setup step used in submission 8. |
| `tools/build_bundles.py` | Builds the toolkit-based agents (single agent, coder/reviewer, parallel attempts) into `bundles/` and checks each one with the official validator. |
| `tools/build_bf.py` | Builds variants of the Budget-Fit baseline as small, asserted edits on top of it, so every change is easy to diff. |
| `submissions/` | The eight bundles I submitted, byte-identical to what was scored. |
| `g4a/eval_runner.py` | Evaluation runner for Kaggle notebooks. Uses the official `swegemma` Evaluator, the scorer's vLLM settings and scorer-like sandboxes, and runs several bundles on the same tasks so they can be compared task by task. |
| `tools/make_eval_kernel.py`, `tools/make_tpu_eval_kernel.py` | Generate a self-contained Kaggle notebook (GPU 4x L4 or TPU v5e-8) with the runner, the bundles and the task list embedded. |
| `tools/make_sub_notebook.py` | Generates the CPU notebook that writes `submission.zip` for a bundle. |
| `g4a/train_lora.py`, `g4a/sft_data.py`, `tools/make_train_kernel.py` | LoRA fine-tuning pipeline for Gemma 4 E4B (QLoRA, official chat template, loss on assistant turns only). |
| `g4a/wedge_test.py`, `g4a/tpu_spike.py` | A vLLM stress test with the scorer's launch settings, and the first run of the 31B model on a TPU v5e-8. |
| `tools/` (other) | Fetching and summarizing notebook output, 12-hour runtime projection, loop and edit statistics, and a mock OpenAI-compatible model server for CPU tests. |
| `analysis/` | Scripts behind the failure analysis in the experiments notes. They read full run outputs (traces and patches), which are not stored here because they contain third-party task code. |
| `results/` | Per-task outcome of each evaluation run: resolved or not, wall time, tool calls, patch size. |
| `tests/` | CPU tests, plus scripted mock-model scenarios that run the agents through the official harness. |
| `configs/` | Task set and training configs. |

## Setup

Python 3.13. The harness packages (`adk-submission`, `adk-eval-core`, `swegemma`) are not on PyPI; they come from the
competition's `metric/gemma-4-developer-agent-wheelhouse` dataset on Kaggle.

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install --no-index --find-links /path/to/wheelhouse adk-submission adk-eval-core swegemma
pip install -r requirements-venv.txt
```

The Kaggle CLI needs an API token for the notebook and submission commands.

## Workflow

Build and check the bundles, then run the CPU tests:

```bash
python tools/build_bundles.py
python tools/build_bf.py
python tests/test_ed.py && python tests/test_scale_coach.py && python tests/test_watchdog.py
```

Compare two bundles on held-out tasks on a Kaggle 4x L4 machine. FreshSWE-Py gives tasks from repositories the
model has not seen during development:

```bash
python tools/make_eval_kernel.py --slug g4a-eval-demo --model 31b \
    --bundle base=submissions/01_budgetfit --bundle t10=submissions/06_bf_t10 \
    --sets '[{"source": "fresh", "n": 25, "seed": 7}]' --extra-dataset moshegolderson/freshswe-py \
    --concurrency 4 --time-scale 1.35
kaggle kernels push -p kaggle/g4a-eval-demo
python tools/analyze.py fetch g4a-eval-demo
python tools/analyze.py report g4a-eval-demo
```

`--time-scale` stretches the per-task time cap to make up for running four tasks at once; the scorer runs one task at
a time.

Package a bundle for submission:

```bash
python tools/make_sub_notebook.py submissions/06_bf_t10 --slug g4a-sub-bf-t10 --title "G4A Sub BF T10"
kaggle kernels push -p kaggle/g4a-sub-bf-t10
```

## Submissions

| # | Bundle | Idea | Public | Private |
|---|---|---|---|---|
| 1 | `01_budgetfit` | Public Budget-Fit bundle, unchanged (baseline) | 0.18 | 0.12 |
| 2 | `02_l1r_31b` | Own coder and reviewer agents with the toolkit, 6-minute cap | 0.10 | 0.10 |
| 3 | `03_l1s_e4b_think` | Small model (E4B) with thinking on | 0.06 | 0.03 |
| 4 | `04_bf_plus` | Budget-Fit with 36 calls, think before editing, regression check | 0.17 | 0.18 |
| 5 | `05_pkb3v4_e4b` | E4B with two parallel solvers in git worktrees and a cross-check | 0.05 | 0.05 |
| 6 | `06_bf_t10` | Budget-Fit with a 25% bigger budget (10 min, 35 calls) | 0.18 | 0.15 |
| 7 | `07_bf_t10ec` | bf_t10 plus edit-recovery and "edit before the budget runs out" rules | 0.18 | 0.12 |
| 8 | `08_bf_envfix` | Budget-Fit plus a setup step for two missing test libraries | 0.15 | 0.15 |

I also resubmitted bundle 1 four more times to measure run-to-run noise: 0.17, 0.17, 0.15 and 0.17 public;
0.13, 0.13, 0.18 and 0.15 private.

## What I learned

- **The model's ceiling dominates.** No prompt, budget or agent-structure change beat the public Budget-Fit bundle
  by more than noise. On hidden-like tasks, most failures were a wrong fix in the right place (45%) or no source
  change at all (31%), and the model often wrote the same wrong patch under very different prompts.
- **Leaderboard noise is about 1.5 tasks per run.** Nine runs of closely related bundles scored between 9 and 11 of
  58 on the public set, and the public and private scores of a run were unrelated. The top of the public board was a
  three-task band, so one submission tells you very little.
- **Local dev tasks were misleading.** The competition's public dev tasks (FastAPI, Rich, Requests, HTTPX) were much
  easier than the hidden set: my second submission solved 55 to 67% of them locally and 10% on the leaderboard.
  Comparisons only became useful on tasks from unseen repositories (OOD-45 and FreshSWE-Py), always with the
  baseline as a reference arm.
- **Only the patch reaches the grader.** Grading runs in a fresh container built from the original snapshot, and the
  agent's diff is the only thing carried over. Anything installed in the agent's sandbox is lost.
- **Parallel attempts are hard in this harness.** ADK's context compaction summarizes the whole session across
  parallel branches, so parallel solvers corrupt each other's context, and sub-agents run through AgentTool get no
  compaction at all.
- **Small models need thinking.** On E4B, thinking on solved 7 of 30 dev tasks against 2 of 30 without it. A LoRA
  trained on another model's agent trajectories made it worse: it learned to fire tool calls quickly and repeat them.

## Credits

- The baseline bundle in `submissions/01_budgetfit` (and the base of every `bf_*` variant) is the public
  "LB 0.22 | 4 config files, no training" notebook by Mikkel Chavez Petersen (bliverrigpdoge), derived from
  Wilmer E. Henao's "Gemma 4 Agent: Budget-Fit Single Agent". Apache 2.0.
- The scorer-like sandbox in `g4a/eval_runner.py` is adapted from Zbigniew Kirchner's notebooks "Gemma 4 Agent: Run
  Your Agent Locally" and "Do Gold Patches Pass Locally?", and uses his `gemma-4-agent-local-eval-pythons` and
  `gemma-4-agent-local-eval-wheels` datasets. Apache 2.0.
- The test-library stand-ins in the `envfix` skill come from the LocBench-129 work by muhammedidris28 (Apache 2.0).
  The idea of shipping them as a skill came from the public notebook jnliang/gemma4-envfix-020x3.
- Held-out task sets: FreshSWE-Py (moshegolderson/freshswe-py) and OOD-45 (rodrigospalma/ood45-bugfix-split).

## Citation

If this work is useful to you, please cite the writeup
([doi:10.34740/KAGGLE/W/131216](https://doi.org/10.34740/kaggle/w/131216)):

```bibtex
@article{aditya_chauhan_2026,
  title={12 submissions and a lot of noise: what I learned tuning a Gemma 4 coding agent},
  url={https://www.kaggle.com/w/131216},
  DOI={10.34740/KAGGLE/W/131216},
  journal={Kaggle},
  publisher={Kaggle},
  author={Aditya Chauhan},
  year={2026}
}
```

## License

Apache License 2.0, see [LICENSE](LICENSE). Copyright 2026 Aditya Chauhan. Third-party work included here keeps its
own license and attribution (see Credits).
