#!/usr/bin/env python3
"""Build a self-contained Kaggle LoRA training script (train_lora.py + sft_data.py + TRAIN_CONFIG).

python3 tools/make_train_kernel.py --slug g4a-train-e4b-v1 --config configs/train_e4b_v1.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

USER = "adityachauhanx"
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_SOURCES = {
    "gemma-4-e4b-it-qat-q4_0-unquantized": "google/gemma-4/Transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2",
    "gemma-4-31b-it-qat-q4_0-unquantized": "google/gemma-4/Transformers/gemma-4-31b-it-qat-q4_0-unquantized/2",
    "gemma-4-e2b-it-qat-q4_0-unquantized": "google/gemma-4/Transformers/gemma-4-e2b-it-qat-q4_0-unquantized/2",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.loads((ROOT / a.config).read_text())
    src = (ROOT / "g4a" / "train_lora.py").read_text()
    sft = (ROOT / "g4a" / "sft_data.py").read_text()
    tail = ("\n\nTRAIN_CONFIG = json.loads(" + repr(json.dumps(cfg)) + ")\nSFT_DATA_SRC = " + repr(sft) + "\n"
            "\nif __name__ == '__main__':\n    main(TRAIN_CONFIG, SFT_DATA_SRC)\n")
    ns: dict = {"json": json}
    exec(tail.split("\nif __name__")[0], ns)
    assert ns["TRAIN_CONFIG"] == cfg
    out = ROOT / "kaggle" / a.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.py").write_text(src + tail)
    models = sorted({MODEL_SOURCES[cfg["base_model"]], MODEL_SOURCES.get(cfg["served_model"], MODEL_SOURCES[cfg["base_model"]])})
    meta = {
        "id": f"{USER}/{a.slug}", "title": a.slug.replace("-", " ").title(), "code_file": "train.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "machine_shape": "NvidiaL4", "docker_image": DOCKER,
        "docker_image_pinning_type": "original",
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", f"{USER}/g4a-train-wheels",
                            "dmitriigluzdov/gemma-4-serving-and-lora-verification-kit"],
        "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [], "model_sources": models,
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: {json.dumps(cfg)[:300]}")


if __name__ == "__main__":
    main()
