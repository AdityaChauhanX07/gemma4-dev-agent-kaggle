# gemma4-agent: workflow

Agent sources, bundles and evaluation tooling for the Kaggle "Google - The Gemma 4 Developer Agent" competition.

## Layout
- `agent_src/`: agent sources (prompts, `skills/toolkit` helper scripts). `tools/build_bundles.py` assembles them.
- `bundles/<variant>/`: built submission bundles (`agent.yaml` at root). Variants live in `VARIANTS` in `tools/build_bundles.py`.
- `g4a/eval_runner.py`: scorer-faithful evaluation (official swegemma Evaluator, scorer-like sandboxes for dev tasks,
  OOD-45 harness for holdout tasks, concurrency with time-cap scaling, mock-gold CPU mode).
- `g4a/train_lora.py`, `g4a/sft_data.py`: LoRA SFT (official chat template rendering, assistant-only loss, QLoRA DDP).
- `tools/`: kernel generators (`make_eval_kernel.py`, `make_train_kernel.py`, `make_sub_notebook.py`), `analyze.py`,
  `mock_llm.py`, `watch_kernels.sh`.
- `tests/`: CPU smoke tests against the mock model (`smoke_runner.py`, scripts for L1/P-K mechanics).
- `runs/<slug>/`: downloaded kernel outputs.

## Common commands
```bash
. .venv/bin/activate
python tools/build_bundles.py                       # build + validate all variants
python tests/smoke_runner.py --policy gold --ids requests_7205 --bundle x=bundles/l1_31b_t0     # CPU mechanics
python tools/make_eval_kernel.py --slug g4a-eval-X --model 31b --bundle a=bundles/A --bundle b=bundles/B \
    --sets '[{"source":"dev","n":30,"seed":7},{"source":"ood45","n":43,"seed":1}]' --concurrency 4 --time-scale 1.35
KAGGLE_API_TOKEN=dummy kaggle kernels push -p kaggle/g4a-eval-X
python tools/analyze.py fetch g4a-eval-X && python tools/analyze.py report g4a-eval-X
python tools/make_sub_notebook.py bundles/A --slug g4a-sub-A --title "G4A Sub A"     # then push + competitions submit
```

## Rules of thumb
- Max 2 concurrent batch GPU sessions on Kaggle; L4x4 bills GPU quota at 2x.
- Time-scale for concurrent evals: 31B ~1.35 at 4 tasks; E4B ~1.45 at 4 tasks; P-K evals run at concurrency 1.
- Every candidate must pass the 12-hour gate: 120 x (mean task time + ~35 s setup) + 15 min startup, with margin.

## Repository notes
- Private until the competition ends (Dec 2, 2026): Kaggle's rules do not allow sharing competition code outside
  Kaggle while it runs.
- Not in the repo (too large, regenerable or third-party): the Python environment (`.venv`, Python 3.13; its package list
  is in `requirements-venv.txt`, and the harness wheels adk-eval-core, google-adk and swegemma come from the
  competition's `metric/gemma-4-developer-agent-wheelhouse` dataset), LoRA adapters and the SFT checkpoint under `runs/`, the bundled
  CPython under `runs/g4a-eval-31b-r1/pycp313/`, tokenizer copies in `runs/tokfiles/` (from the Gemma 4 model pages),
  training wheels (from PyPI), and the OOD-45, FreshSWE-Py and competition datasets (download from Kaggle).
- Final picks (selected Nov 21): submission #1 Budget-Fit (0.18) and #6 bf_t10 (0.18), both 31B.
