#!/usr/bin/env python3
"""Build a self-contained Kaggle eval script: runner + embedded bundles + run config.

Usage:
  python3 tools/make_eval_kernel.py --slug g4a-eval-a --model 31b \
      --bundle calib=bundles/calib_budgetfit --bundle l1=bundles/l1 \
      --n-tasks 24 --seed 7 --concurrency 4 --time-scale 1.3 [--ids a,b,c] [--extra-dataset owner/slug]
Then: kaggle kernels push -p kaggle/<slug>
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib

USER = "adityachauhanx"
MODELS = {"31b": "gemma-4-31b-it-qat-w4a16-ct", "12b": "gemma-4-12b-it-qat-w4a16-ct",
          "e4b": "gemma-4-e4b-it-qat-w4a16-ct", "e2b": "gemma-4-e2b-it-qat-w4a16-ct"}
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
ROOT = pathlib.Path(__file__).resolve().parents[1]


def read_bundle(path: pathlib.Path) -> dict:
    files = {}
    for p in sorted(path.rglob("*")):
        if p.is_file():
            files[p.relative_to(path).as_posix()] = base64.b64encode(p.read_bytes()).decode()
    assert "agent.yaml" in files, f"{path} has no agent.yaml"
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--bundle", action="append", required=True, help="name=path")
    ap.add_argument("--n-tasks", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ids", default="")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--max-hours", type=float, default=10.5)
    ap.add_argument("--no-interleave", action="store_true")
    ap.add_argument("--extra-dataset", action="append", default=[])
    args = ap.parse_args()

    bundles = {}
    for spec in args.bundle:
        name, path = spec.split("=", 1)
        bundles[name] = read_bundle((ROOT / path) if not pathlib.Path(path).is_absolute() else pathlib.Path(path))
    tasks = {"ids": [i for i in args.ids.split(",") if i]} if args.ids else {"n": args.n_tasks, "seed": args.seed}
    run_config = {"model": MODELS[args.model], "tasks": tasks, "concurrency": args.concurrency,
                  "time_scale": args.time_scale, "max_hours": args.max_hours, "interleave": not args.no_interleave}
    runner = (ROOT / "g4a" / "eval_runner.py").read_text()
    script = (runner + "\n\nRUN_CONFIG = " + json.dumps(run_config) + "\nBUNDLES = " + json.dumps(bundles) +
              "\n\nif __name__ == '__main__':\n    main(RUN_CONFIG, BUNDLES)\n")
    out = ROOT / "kaggle" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.py").write_text(script)
    meta = {
        "id": f"{USER}/{args.slug}", "title": args.title or args.slug.replace("-", " ").title(),
        "code_file": "eval.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaL4",
        "docker_image": DOCKER, "docker_image_pinning_type": "original",
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse",
                            "zbigniewkirchner/gemma-4-agent-local-eval-pythons",
                            "zbigniewkirchner/gemma-4-agent-local-eval-wheels", *args.extra_dataset],
        "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [],
        "model_sources": [f"google/gemma-4/Other/{MODELS[args.model]}/2"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: model={args.model} bundles={list(bundles)} tasks={tasks} "
          f"concurrency={args.concurrency} time_scale={args.time_scale}")


if __name__ == "__main__":
    main()
