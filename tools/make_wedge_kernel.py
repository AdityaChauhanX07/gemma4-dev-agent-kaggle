#!/usr/bin/env python3
"""Generate the vLLM freeze-characterization kernel (eval_runner.py + wedge_test.py) for one model.

python3 tools/make_wedge_kernel.py --slug g4a-wedge-31b --model 31b [--max-hours 1.2]
Then: kaggle kernels push -p kaggle/<slug>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_eval_kernel import DOCKER, MODELS, ROOT, USER  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--max-hours", type=float, default=1.2)
    args = ap.parse_args()
    run_config = {"model": MODELS[args.model], "max_hours": args.max_hours}
    script = ((ROOT / "g4a" / "eval_runner.py").read_text() + "\n\n" + (ROOT / "g4a" / "wedge_test.py").read_text()
              + "\n\nRUN_CONFIG = json.loads(" + repr(json.dumps(run_config)) + ")\n"
              + "\nif __name__ == '__main__':\n    wedge_main()\n")
    compile(script, "eval.py", "exec")
    out = ROOT / "kaggle" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.py").write_text(script)
    meta = {
        "id": f"{USER}/{args.slug}", "title": args.slug.replace("-", " ").title(),
        "code_file": "eval.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "machine_shape": "NvidiaL4",
        "docker_image": DOCKER, "docker_image_pinning_type": "original",
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse",
                            "zbigniewkirchner/gemma-4-agent-local-eval-pythons",
                            "zbigniewkirchner/gemma-4-agent-local-eval-wheels"],
        "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [],
        "model_sources": [f"google/gemma-4/Other/{MODELS[args.model]}/2"],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: model={args.model} tests={len(script)} bytes")


if __name__ == "__main__":
    main()
