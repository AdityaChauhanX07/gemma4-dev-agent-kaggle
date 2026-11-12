#!/usr/bin/env python3
"""Assemble submission bundles from agent_src/ according to VARIANTS, then validate them with the official checker.

python3 tools/build_bundles.py [variant ...]      (default: all)
"""

from __future__ import annotations

import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "agent_src"
OUT = ROOT / "bundles"
MODELS = {"31b": "gemma-4-31b-it-qat-w4a16-ct", "12b": "gemma-4-12b-it-qat-w4a16-ct",
          "e4b": "gemma-4-e4b-it-qat-w4a16-ct", "e2b": "gemma-4-e2b-it-qat-w4a16-ct"}

L1_EVAL_31B = dict(timeout_seconds=180, max_tool_calls=40, max_time_minutes=8, max_turns=120)
L1_EVAL_E4B = dict(timeout_seconds=180, max_tool_calls=50, max_time_minutes=6, max_turns=150)

VARIANTS = {
    # name: model, prompt, sampling, eval budget
    "l1_31b_t1024": dict(model="31b", prompt="l1_system.md", temperature=0.3, top_p=0.95, max_output_tokens=6144,
                         thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_31B),
    "l1_31b_t0": dict(model="31b", prompt="l1_system.md", temperature=0.3, top_p=0.95, max_output_tokens=6144,
                      thinking_budget=0, include_thoughts=False, eval=L1_EVAL_31B),
    "l1_e4b_t0": dict(model="e4b", prompt="l1_system.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                      thinking_budget=0, include_thoughts=False, eval=L1_EVAL_E4B),
}


def build(name: str, v: dict) -> pathlib.Path:
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    (d / "prompts").mkdir(parents=True)
    (d / "configs").mkdir()
    shutil.copy(SRC / "prompts" / v["prompt"], d / "prompts" / "system.md")
    shutil.copytree(SRC / "skills" / "toolkit", d / "skills" / "toolkit",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    model = MODELS[v["model"]]
    (d / "agent.yaml").write_text(
        f"name: g4a_{name}\nmodel: {model}\ninstruction: !include prompts/system.md\n"
        "tools:\n  - run_command\n  - read_file\n  - edit_file\n  - write_file\n  - get_status\n  - submit_patch\n"
        "skills:\n  - skills/toolkit\ngenerate_content_config: !include configs/sampling.yaml\n")
    samp = (f"temperature: {v['temperature']}\ntop_p: {v['top_p']}\nmax_output_tokens: {v['max_output_tokens']}\n"
            f"thinking_config:\n  thinking_budget: {v['thinking_budget']}\n")
    if v["thinking_budget"] > 0:
        samp += f"  include_thoughts: {str(v['include_thoughts']).lower()}\n"
    (d / "configs" / "sampling.yaml").write_text(samp)
    e = v["eval"]
    (d / "eval_config.yaml").write_text("evaluation:\n" + "".join(f"  {k}: {val}\n" for k, val in e.items()))
    return d


def validate(d: pathlib.Path) -> None:
    from adk_submission import validate_directory
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import ALLOWED_SUBMISSION_EXTENSIONS, build_submission_limits
    limits, _ = build_submission_limits()
    validate_directory(d, limits=limits)
    models = discover_declared_models(d)
    assert len(models) == 1, models
    for p in d.rglob("*"):
        if p.is_file():
            assert p.suffix in ALLOWED_SUBMISSION_EXTENSIONS, p
            assert not p.is_symlink(), p
    size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
    print(f"  OK {d.name}: model={next(iter(models))} files={sum(1 for p in d.rglob('*') if p.is_file())} bytes={size}")


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    for n in names:
        validate(build(n, VARIANTS[n]))
