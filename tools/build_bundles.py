#!/usr/bin/env python3
"""Assemble submission bundles from agent_src/ according to VARIANTS, then validate them with the official checker.

python3 tools/build_bundles.py [variant ...]      (default: all)
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "agent_src"
OUT = ROOT / "bundles"
MODELS = {"31b": "gemma-4-31b-it-qat-w4a16-ct", "12b": "gemma-4-12b-it-qat-w4a16-ct",
          "e4b": "gemma-4-e4b-it-qat-w4a16-ct", "e2b": "gemma-4-e2b-it-qat-w4a16-ct"}

L1_EVAL_31B = dict(timeout_seconds=180, max_tool_calls=40, max_time_minutes=8, max_turns=60)
L1R_EVAL_31B = dict(timeout_seconds=180, max_tool_calls=48, max_time_minutes=8, max_turns=72)
L1R_EVAL_31B_M6 = dict(timeout_seconds=180, max_tool_calls=48, max_time_minutes=6, max_turns=72)
L1R_EVAL_E4B = dict(timeout_seconds=180, max_tool_calls=56, max_time_minutes=6, max_turns=84)
L1_EVAL_E4B = dict(timeout_seconds=180, max_tool_calls=50, max_time_minutes=6, max_turns=75)

PK_EVAL_31B = dict(timeout_seconds=150, max_tool_calls=160, max_time_minutes=7, max_turns=400)
PK_EVAL_E4B = dict(timeout_seconds=150, max_tool_calls=200, max_time_minutes=6, max_turns=500)
# lean multi-attempt E4B: solvers told to stop at ~170 s (helper banner at 160 s after setup, get_status < 130 s left),
# selection <= 80 s, 5-min hard cap -> worst case ~11.4 h for 120 tasks, expected ~8.5 h
PKB_EVAL_E4B = dict(timeout_seconds=150, max_tool_calls=90, max_time_minutes=5, max_turns=200)
# v4: three ACTIVE solvers need more shared calls (v3: 3/6 tasks hit 90 before the lead could select); a 4.5-min cap
# keeps the worst case at ~10.7 h for 120 tasks (every task at the cap); expected ~9 to 10 h
PKB4_EVAL_E4B = dict(timeout_seconds=150, max_tool_calls=150, max_time_minutes=4.5, max_turns=300)
# BFx2 (31B): the Budget-Fit anchor in the main tree and one engineer in .w2 run in parallel (2 decode streams cost ~7%
# per stream on 4xL4), then test-based selection. Same 8-min cap as Budget-Fit; both attempts stop at ~170 s left.
BFX2_EVAL_31B = dict(timeout_seconds=240, max_tool_calls=70, max_time_minutes=8, max_turns=200)

VARIANTS = {
    # name: model, prompt, sampling, eval budget
    "l1_31b_t1024": dict(model="31b", prompt="l1_system.md", temperature=0.3, top_p=0.95, max_output_tokens=6144,
                         thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_31B),
    "l1_31b_t0": dict(model="31b", prompt="l1_system.md", temperature=0.3, top_p=0.95, max_output_tokens=6144,
                      thinking_budget=0, include_thoughts=False, eval=L1_EVAL_31B),
    "l1_e4b_t0": dict(model="e4b", prompt="l1_system.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                      thinking_budget=0, include_thoughts=False, eval=L1_EVAL_E4B),
    # parallel attempts: lead + ParallelAgent of K solvers behind an agent_tool (fresh session, no compaction)
    "pk3_31b_t512": dict(kind="pk", k=3, model="31b", lead_prompt="pk_lead.md", solver_prompt="pk_solver.md",
                         lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                         solver=dict(temperature=0.6, top_p=0.95, max_output_tokens=6144, thinking_budget=512,
                                     include_thoughts=False),
                         eval=PK_EVAL_31B),
    "pk3_31b_t0": dict(kind="pk", k=3, model="31b", lead_prompt="pk_lead.md", solver_prompt="pk_solver.md",
                       lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                       solver=dict(temperature=0.6, top_p=0.95, max_output_tokens=6144, thinking_budget=0),
                       eval=PK_EVAL_31B),
    "l1s_31b_t1024": dict(model="31b", prompt="l1s_system.md", temperature=0.3, top_p=0.95, max_output_tokens=6144,
                          thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_31B, setup=True),
    "l1s_31b_t0": dict(model="31b", prompt="l1s_system.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                       thinking_budget=0, include_thoughts=False, eval=L1_EVAL_31B, setup=True),
    "l1s_e4b_t0": dict(model="e4b", prompt="l1s_system.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                       thinking_budget=0, include_thoughts=False, eval=L1_EVAL_E4B, setup=True, no_write_file=True),
    "pks3_31b_t0": dict(kind="pk", k=3, model="31b", lead_prompt="pk_lead_s.md", solver_prompt="pk_solver.md",
                        lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                        solver=dict(temperature=0.6, top_p=0.95, max_output_tokens=6144, thinking_budget=0),
                        eval=PK_EVAL_31B, setup=True),
    "pks4_e4b_t0": dict(kind="pk", k=4, model="e4b", lead_prompt="pk_lead_s.md", solver_prompt="pk_solver.md",
                        lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                        solver=dict(temperature=0.7, top_p=0.95, max_output_tokens=4096, thinking_budget=0),
                        eval=PK_EVAL_E4B, setup=True),
    "l1s_e4b_t1024": dict(model="e4b", prompt="l1s_system.md", temperature=0.6, top_p=0.95, max_output_tokens=6144,
                          thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_E4B, setup=True, no_write_file=True),
    "pks4_e4b_t1024": dict(kind="pk", k=4, model="e4b", lead_prompt="pk_lead_s.md", solver_prompt="pk_solver.md",
                           lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                           solver=dict(temperature=0.7, top_p=0.95, max_output_tokens=6144, thinking_budget=1024),
                           eval=PK_EVAL_E4B, setup=True),
    # 3 lean Budget-Fit-style solvers with different sampling (diversity), selection by cross-checks + consensus,
    # no early stop (every attempt is a candidate), hard solver deadline (12 h wall)
    "pkb3_e4b": dict(kind="pk", k=3, model="e4b", lead_prompt="pk_lead_bf.md", solver_prompt="pk_solver_bf.md",
                     lead=dict(temperature=0.0, top_p=1.0, max_output_tokens=1024, thinking_budget=0),
                     solvers=[dict(temperature=0.2, top_p=0.95, max_output_tokens=6144, thinking_budget=0),
                              dict(temperature=0.8, top_p=0.95, max_output_tokens=6144, thinking_budget=0),
                              dict(temperature=0.6, top_p=0.95, max_output_tokens=6144, thinking_budget=512)],
                     eval=PKB_EVAL_E4B, setup=True, no_write_file=True,
                     coach=dict(claim_stop=False, deadline_s=160, no_edit_s=90, no_edit_calls=8)),
    # v2 after the smoke: solver 1 = ANCHOR working in /workspace with the public Budget-Fit E4B workflow (native tools,
    # no worktree paths: the reliable single-agent setting), solvers 2-3 = extra attempts in worktrees that can edit
    # only through ed.py (which refuses main-tree edits while solvers run). Selection keeps the anchor unless evidence
    # (valid repro, related tests, agreement of the other two) says otherwise. No helper commands in the anchor prompt.
    "pkb3v2_e4b": dict(kind="pk", k=3, model="e4b", lead_prompt="pk_lead_bf2.md", solver_prompt="pk_solver_bf2.md",
                       solvers_desc="Runs 3 independent attempts in parallel: engineer 1 in the main tree, engineers 2 "
                                    "and 3 in their own copies of the repository.",
                       solver_specs=[dict(prompt="pk_anchor_bf.md", where="the main tree /workspace",
                                          tools=["run_command", "read_file", "edit_file", "get_status"]),
                                     dict(prompt="pk_solver_bf2.md", tools=["run_command", "read_file", "get_status"]),
                                     dict(prompt="pk_solver_bf2.md", tools=["run_command", "read_file", "get_status"])],
                       lead=dict(temperature=0.0, top_p=1.0, max_output_tokens=1024, thinking_budget=0),
                       solvers=[dict(temperature=0.2, top_p=0.95, max_output_tokens=8192, thinking_budget=0),
                                dict(temperature=0.7, top_p=0.95, max_output_tokens=6144, thinking_budget=512),
                                dict(temperature=0.6, top_p=0.95, max_output_tokens=6144, thinking_budget=1024)],
                       eval=PKB_EVAL_E4B, setup=True,
                       # anchor_bonus 1.0 < full agreement of the two other attempts (2 x 1.0): ties keep the anchor,
                       # an exact match between engineers 2 and 3 against the anchor overrides it (scenario test b)
                       coach=dict(claim_stop=False, deadline_s=160, no_edit_s=90, no_edit_calls=8, anchor=True,
                                  anchor_bonus=1.0)),
    # v3 after the v2 smoke: the anchor (no thinking) died at step 1 in 6/6 tasks with a malformed native tool call
    # (command used as the tool name); the thinking solvers never did. Anchor gets thinking 512 + explicit tool-call
    # phrasing; claim is a no-op in anchor mode; selection applies pre-check snapshots (scripts cannot leak changes).
    "pkb3v3_e4b": dict(kind="pk", k=3, model="e4b", lead_prompt="pk_lead_bf2.md", solver_prompt="pk_solver_bf2.md",
                       solvers_desc="Runs 3 independent attempts in parallel: engineer 1 in the main tree, engineers 2 "
                                    "and 3 in their own copies of the repository.",
                       solver_specs=[dict(prompt="pk_anchor_bf.md", where="the main tree /workspace",
                                          tools=["run_command", "read_file", "edit_file", "get_status"]),
                                     dict(prompt="pk_solver_bf2.md", tools=["run_command", "read_file", "get_status"]),
                                     dict(prompt="pk_solver_bf2.md", tools=["run_command", "read_file", "get_status"])],
                       lead=dict(temperature=0.0, top_p=1.0, max_output_tokens=1024, thinking_budget=0),
                       solvers=[dict(temperature=0.3, top_p=0.95, max_output_tokens=8192, thinking_budget=512),
                                dict(temperature=0.7, top_p=0.95, max_output_tokens=6144, thinking_budget=512),
                                dict(temperature=0.6, top_p=0.95, max_output_tokens=6144, thinking_budget=1024)],
                       eval=PKB_EVAL_E4B, setup=True,
                       coach=dict(claim_stop=False, deadline_s=160, no_edit_s=90, no_edit_calls=8, anchor=True,
                                  anchor_bonus=1.0)),
    "pkb3v4_e4b": dict(kind="pk", k=3, model="e4b", lead_prompt="pk_lead_bf2.md", solver_prompt="pk_solver_bf2.md",
                       solvers_desc="Runs 3 independent attempts in parallel: engineer 1 in the main tree, engineers 2 "
                                    "and 3 in their own copies of the repository.",
                       solver_specs=[dict(prompt="pk_anchor_bf.md", where="the main tree /workspace",
                                          tools=["run_command", "read_file", "edit_file", "get_status"]),
                                     dict(prompt="pk_solver_bf2.md", tools=["run_command", "read_file", "get_status"]),
                                     dict(prompt="pk_solver_bf2.md", tools=["run_command", "read_file", "get_status"])],
                       lead=dict(temperature=0.0, top_p=1.0, max_output_tokens=1024, thinking_budget=0),
                       solvers=[dict(temperature=0.3, top_p=0.95, max_output_tokens=8192, thinking_budget=512),
                                dict(temperature=0.7, top_p=0.95, max_output_tokens=6144, thinking_budget=512),
                                dict(temperature=0.6, top_p=0.95, max_output_tokens=6144, thinking_budget=1024)],
                       eval=PKB4_EVAL_E4B, setup=True,
                       coach=dict(claim_stop=False, deadline_s=140, no_edit_s=80, no_edit_calls=8, anchor=True,
                                  anchor_bonus=1.0, eval_s=60)),
    # Sub-agents behind agent_tool get no history compaction, and vLLM rejects prompt + max_output_tokens > 32,768.
    # Budget-Fit's uncompacted context passes 24.5K (= 32,768 - 8,192) on ~1/4 of FreshSWE issue tasks (q1: p75 24K,
    # max 38.7K), so attempts use max_output 4096 (prompt room ~28.6K), thinking 2048 without returned thoughts,
    # lean outputs and <= 24 calls each.
    "bfx2_31b": dict(kind="pk", k=2, model="31b", lead_prompt="bf2_lead.md", solver_prompt="bf2_engineer.md",
                     solvers_desc="Runs 2 independent attempts in parallel: engineer 1 in the main tree, engineer 2 in "
                                  "its own copy of the repository.",
                     solver_specs=[dict(prompt="bf2_anchor.md", where="the main tree /workspace",
                                        tools=["run_command", "read_file", "edit_file", "write_file", "get_status"]),
                                   dict(prompt="bf2_engineer.md", tools=["run_command", "read_file", "get_status"])],
                     lead=dict(temperature=0.0, top_p=1.0, max_output_tokens=1024, thinking_budget=0),
                     solvers=[dict(temperature=0.2, top_p=0.95, max_output_tokens=4096, thinking_budget=2048),
                              dict(temperature=0.6, top_p=0.95, max_output_tokens=4096, thinking_budget=2048)],
                     eval=BFX2_EVAL_31B, setup=True,
                     coach=dict(claim_stop=False, deadline_s=300, no_edit_s=150, no_edit_calls=9, anchor=True,
                                anchor_bonus=1.0, eval_s=45)),
    "pks4_e4b_t1024_ed": dict(kind="pk", k=4, model="e4b", lead_prompt="pk_lead_s.md", solver_prompt="pk_solver_ed.md",
                              lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                              solver=dict(temperature=0.7, top_p=0.95, max_output_tokens=6144, thinking_budget=1024),
                              eval=PK_EVAL_E4B, setup=True, ed_only=True),
    "l1r_31b_t0": dict(model="31b", prompt="l1r_coder.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                       thinking_budget=0, include_thoughts=False, eval=L1R_EVAL_31B, setup=True, no_submit=True,
                       reviewer=dict(prompt="reviewer.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                     thinking_budget=1024, include_thoughts=False)),
    "l1s_31b_t512": dict(model="31b", prompt="l1s_system.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                         thinking_budget=512, include_thoughts=False, eval=L1_EVAL_31B, setup=True),
    "l1r_31b_t512": dict(model="31b", prompt="l1r_coder.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                         thinking_budget=512, include_thoughts=False, eval=L1R_EVAL_31B, setup=True, no_submit=True,
                         reviewer=dict(prompt="reviewer.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                       thinking_budget=1024, include_thoughts=False)),
    "l1r_31b_t512_m6": dict(model="31b", prompt="l1r_coder.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                            thinking_budget=512, include_thoughts=False, eval=L1R_EVAL_31B_M6, setup=True, no_submit=True,
                            reviewer=dict(prompt="reviewer.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                          thinking_budget=1024, include_thoughts=False)),
    "l1r_31b_t512_m6_ed": dict(model="31b", prompt="l1r_coder_ed.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                               thinking_budget=512, include_thoughts=False, eval=L1R_EVAL_31B_M6, setup=True,
                               no_submit=True, ed_only=True,
                               reviewer=dict(prompt="reviewer_ed.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                             thinking_budget=1024, include_thoughts=False)),
    "l1r_31b_t512_m6_ed2": dict(model="31b", prompt="l1r_coder_ed2.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                                thinking_budget=512, include_thoughts=False, eval=L1R_EVAL_31B_M6, setup=True,
                                no_submit=True, ed_only=True,
                                reviewer=dict(prompt="reviewer_ed2.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                              thinking_budget=1024, include_thoughts=False)),
    "l1s_e4b_t1024_ed": dict(model="e4b", prompt="l1s_ed.md", temperature=0.6, top_p=0.95, max_output_tokens=6144,
                             thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_E4B, setup=True, ed_only=True),
    "l1s_e4b_t1024_ed2": dict(model="e4b", prompt="l1s_ed2.md", temperature=0.6, top_p=0.95, max_output_tokens=6144,
                              thinking_budget=1024, include_thoughts=False, eval=L1_EVAL_E4B, setup=True, ed_only=True),
    "l1r_e4b_t1024_ed2": dict(model="e4b", prompt="l1r_coder_ed2.md", temperature=0.6, top_p=0.95, max_output_tokens=6144,
                              thinking_budget=1024, include_thoughts=False, eval=L1R_EVAL_E4B, setup=True,
                              no_submit=True, ed_only=True,
                              reviewer=dict(prompt="reviewer_ed2.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                                            thinking_budget=1024, include_thoughts=False)),
    "l1p_31b_p2048": dict(model="31b", prompt="l1p_coder.md", temperature=0.7, top_p=0.95, max_output_tokens=6144,
                          thinking_budget=0, include_thoughts=False, eval=L1_EVAL_31B, setup=True,
                          planner=dict(prompt="planner.md", temperature=0.3, top_p=0.95, max_output_tokens=8192,
                                       thinking_budget=2048, include_thoughts=False)),
    "l1_e4b_t0_sft1": dict(model="e4b", prompt="l1s_system.md", temperature=0.3, top_p=0.95, max_output_tokens=4096,
                           thinking_budget=0, include_thoughts=False, eval=L1_EVAL_E4B, adapter="e4b_sft1", setup=True,
                           no_write_file=True),
    "pk4_e4b_t0": dict(kind="pk", k=4, model="e4b", lead_prompt="pk_lead.md", solver_prompt="pk_solver.md",
                       lead=dict(temperature=0.2, top_p=0.95, max_output_tokens=2048, thinking_budget=0),
                       solver=dict(temperature=0.7, top_p=0.95, max_output_tokens=4096, thinking_budget=0),
                       eval=PK_EVAL_E4B),
}


def sampling_yaml(c: dict) -> str:
    out = (f"temperature: {c['temperature']}\ntop_p: {c['top_p']}\nmax_output_tokens: {c['max_output_tokens']}\n"
           f"thinking_config:\n  thinking_budget: {c['thinking_budget']}\n")
    if c["thinking_budget"] > 0:
        out += f"  include_thoughts: {str(c.get('include_thoughts', False)).lower()}\n"
    return out


def build_pk(name: str, v: dict) -> pathlib.Path:
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("prompts", "configs", "sub_agents"):
        (d / sub).mkdir(parents=True)
    k, model = v["k"], MODELS[v["model"]]
    (d / "prompts" / "lead.md").write_text((SRC / "prompts" / v["lead_prompt"]).read_text().replace("{{K}}", str(k)))
    specs = v.get("solver_specs")   # per-solver prompt and tools (e.g. an anchor solver working in the main tree)
    tpl = (SRC / "prompts" / v["solver_prompt"]).read_text() if not specs else ""
    for i in range(1, k + 1):
        sp = specs[i - 1] if specs else None
        body = (SRC / "prompts" / sp["prompt"]).read_text() if sp else tpl
        (d / "prompts" / f"solver_{i}.md").write_text(body.replace("{{K}}", str(i)))
        tools_yaml = ("tools:\n" + "".join(f"  - {x}\n" for x in sp["tools"])) if sp else (
            "tools:\n  - run_command\n  - read_file\n" + ("" if v.get("ed_only") else "  - edit_file\n") +
            ("" if (v.get("ed_only") or v.get("no_write_file")) else "  - write_file\n") + "  - get_status\n")
        where = sp.get("where", f"worktree .w{i}") if sp else f"worktree .w{i}"
        (d / "sub_agents" / f"solver_{i}.yaml").write_text(
            f"name: solver_{i}\nmodel: {model}\ndescription: Independent solver attempt {i} in {where}.\n"
            f"instruction: !include ../prompts/solver_{i}.md\n" + tools_yaml +
            "generate_content_config: !include ../configs/"
            + (f"solver_{i}_sampling.yaml" if v.get("solvers") else "solver_sampling.yaml") + "\n")
    (d / "sub_agents" / "solvers.yaml").write_text(
        "agent_class: ParallelAgent\nname: solvers\n"
        "description: " + json.dumps(v.get("solvers_desc", f"Runs {k} independent solver attempts in parallel, each in "
                                            "its own private copy of the repository.") + " "
                                     "Call it once with request='Solve the issue.'; it returns when all solvers finish.") + "\n"
        "sub_agents:\n" + "".join(f"  - config_path: solver_{i}.yaml\n" for i in range(1, k + 1)))
    (d / "configs" / "lead_sampling.yaml").write_text(sampling_yaml(v["lead"]))
    if v.get("solvers"):   # one sampling config per solver (diversity across attempts)
        assert len(v["solvers"]) == k
        for i, s in enumerate(v["solvers"], 1):
            (d / "configs" / f"solver_{i}_sampling.yaml").write_text(sampling_yaml(s))
    else:
        (d / "configs" / "solver_sampling.yaml").write_text(sampling_yaml(v["solver"]))
    shutil.copytree(SRC / "skills" / "toolkit", d / "skills" / "toolkit",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if v.get("setup"):
        wrap_setup(d, v, f"name: lead\nmodel: {model}\ninstruction: !include ../prompts/lead.md\n"
                         "disallow_transfer_to_parent: true\ndisallow_transfer_to_peers: true\n"
                         "tools:\n  - run_command\n  - read_file\n  - edit_file\n  - write_file\n  - get_status\n"
                         "  - submit_patch\n  - agent_tool:\n      config_path: solvers.yaml\n      skip_summarization: false\n"
                         "generate_content_config: !include ../configs/lead_sampling.yaml\n", pk_k=k)
    else:
        (d / "agent.yaml").write_text(
            f"name: g4a_lead\nmodel: {model}\ninstruction: !include prompts/lead.md\n"
            "tools:\n  - run_command\n  - read_file\n  - edit_file\n  - write_file\n  - get_status\n  - submit_patch\n"
            "  - agent_tool:\n      config_path: sub_agents/solvers.yaml\n      skip_summarization: false\n"
            "skills:\n  - skills/toolkit\ngenerate_content_config: !include configs/lead_sampling.yaml\n")
    e = v["eval"]
    (d / "eval_config.yaml").write_text("evaluation:\n" + "".join(f"  {kk}: {val}\n" for kk, val in e.items()))
    return d


def wrap_setup(d: pathlib.Path, v: dict, main_yaml: str, pk_k: int = 0) -> None:
    """Root = SequentialAgent[setup (installs toolkit), main]. The setup agent's only tool is the skill toolset."""
    model = MODELS[v["model"]]
    (d / "sub_agents").mkdir(exist_ok=True)
    args = f'`"--pk={pk_k}"` plus ' if pk_k else ""
    ex = f'"--pk={pk_k}", ' if pk_k else ""
    (d / "prompts" / "setup.md").write_text((SRC / "prompts" / "setup.md").read_text().replace("{{SETUP_ARGS}}", args)
                                            .replace("{{SETUP_EXAMPLE}}", ex))
    (d / "configs" / "setup_sampling.yaml").write_text(
        "temperature: 0.0\ntop_p: 1.0\nmax_output_tokens: 512\nthinking_config:\n  thinking_budget: 0\n")
    (d / "sub_agents" / "setup.yaml").write_text(
        f"name: setup\nmodel: {model}\ninstruction: !include ../prompts/setup.md\n"
        "disallow_transfer_to_parent: true\ndisallow_transfer_to_peers: true\n"
        "skills:\n  - skills/toolkit\ngenerate_content_config: !include ../configs/setup_sampling.yaml\n")
    (d / "sub_agents" / "main.yaml").write_text(main_yaml)
    stages = ["setup", "main"]
    if v.get("planner"):   # thinking planner between setup and the (non-thinking) main agent
        pl = v["planner"]
        shutil.copy(SRC / "prompts" / pl["prompt"], d / "prompts" / "planner.md")
        (d / "configs" / "planner_sampling.yaml").write_text(sampling_yaml(pl))
        (d / "sub_agents" / "planner.yaml").write_text(
            f"name: planner\nmodel: {model}\ninstruction: !include ../prompts/planner.md\n"
            "disallow_transfer_to_parent: true\ndisallow_transfer_to_peers: true\n"
            "tools:\n  - run_command\n  - read_file\n  - get_status\n"
            "generate_content_config: !include ../configs/planner_sampling.yaml\n")
        stages = ["setup", "planner", "main"]
    if v.get("reviewer"):   # fresh-eyes reviewer after the engineer (sees its work as context)
        rv = v["reviewer"]
        shutil.copy(SRC / "prompts" / rv["prompt"], d / "prompts" / "reviewer.md")
        (d / "configs" / "reviewer_sampling.yaml").write_text(sampling_yaml(rv))
        (d / "sub_agents" / "reviewer.yaml").write_text(
            f"name: reviewer\nmodel: {model}\ninstruction: !include ../prompts/reviewer.md\n"
            "disallow_transfer_to_parent: true\ndisallow_transfer_to_peers: true\n"
            "tools:\n  - run_command\n  - read_file\n" + ("" if v.get("ed_only") else "  - edit_file\n") +
            "  - get_status\n  - submit_patch\n"
            "generate_content_config: !include ../configs/reviewer_sampling.yaml\n")
        stages = stages + ["reviewer"]
    (d / "agent.yaml").write_text("agent_class: SequentialAgent\nname: g4a_root\n"
                                  "description: Workspace setup, then the engineer.\nsub_agents:\n" +
                                  "".join(f"  - config_path: sub_agents/{s}.yaml\n" for s in stages))


def build(name: str, v: dict) -> pathlib.Path:
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True)
    (d / "prompts").mkdir(parents=True)
    (d / "configs").mkdir()
    shutil.copy(SRC / "prompts" / v["prompt"], d / "prompts" / "system.md")
    shutil.copytree(SRC / "skills" / "toolkit", d / "skills" / "toolkit",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    model = MODELS[v["model"]]
    tools = ["run_command", "read_file"] + ([] if v.get("ed_only") else ["edit_file"]) + \
        ([] if (v.get("no_write_file") or v.get("ed_only")) else ["write_file"]) + \
        ["get_status"] + ([] if v.get("no_submit") else ["submit_patch"])
    tl = "tools:\n" + "".join(f"  - {t}\n" for t in tools)
    if v.get("setup"):
        wrap_setup(d, v, f"name: coder\nmodel: {model}\ninstruction: !include ../prompts/system.md\n"
                         "disallow_transfer_to_parent: true\ndisallow_transfer_to_peers: true\n" + tl +
                         "generate_content_config: !include ../configs/sampling.yaml\n")
    else:
        (d / "agent.yaml").write_text(
            f"name: g4a_{name}\nmodel: {model}\ninstruction: !include prompts/system.md\n" + tl +
            "skills:\n  - skills/toolkit\ngenerate_content_config: !include configs/sampling.yaml\n")
    samp = (f"temperature: {v['temperature']}\ntop_p: {v['top_p']}\nmax_output_tokens: {v['max_output_tokens']}\n"
            f"thinking_config:\n  thinking_budget: {v['thinking_budget']}\n")
    if v["thinking_budget"] > 0:
        samp += f"  include_thoughts: {str(v['include_thoughts']).lower()}\n"
    (d / "configs" / "sampling.yaml").write_text(samp)
    e = v["eval"]
    (d / "eval_config.yaml").write_text("evaluation:\n" + "".join(f"  {k}: {val}\n" for k, val in e.items()))
    return d


def add_adapter(d: pathlib.Path, adapter: str) -> None:
    """Reference `adapter` on every LlmAgent YAML (the files themselves are added at eval/submission time)."""
    for y in [d / "agent.yaml", *sorted((d / "sub_agents").glob("*.yaml"))]:
        if y.exists():
            t = y.read_text()
            if "adapter:" not in t and "\nmodel: " in t:
                t = t.replace("\nmodel: ", "\nadapter: " + adapter + "\nmodel: ", 1)
                y.write_text(t)


ALLOWED_STATE_VARS = {"problem_description", "hints"}


def check_braces(d: pathlib.Path) -> None:
    """ADK treats {name} in instructions as session-state variables: anything else would crash at runtime."""
    import re
    for md in d.glob("prompts/*.md"):
        for m in re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\??\}", md.read_text()):
            assert m in ALLOWED_STATE_VARS, f"{md}: unexpected state variable {{{m}}}"
        assert "{{" not in md.read_text(), f"{md}: unfilled template placeholder"


def write_coach_cfg(d: pathlib.Path, v: dict) -> None:
    """Toolkit nudge thresholds scaled to the bundle's time cap (no edit after half the session -> nudge)."""
    tk = d / "skills" / "toolkit" / "scripts"
    if tk.is_dir():
        cap_s = 60 * float(v["eval"]["max_time_minutes"])
        cfg = {"no_edit_s": round(0.5 * cap_s), "no_edit_calls": 20, **v.get("coach", {})}
        (tk / "coach_cfg.json").write_text(json.dumps(cfg) + "\n")


def check_yaml(d: pathlib.Path) -> None:
    """Parse every YAML file (the official checker does not open sub-agent files reached through agent_tool)."""
    import yaml

    class L(yaml.SafeLoader):
        pass
    L.add_constructor("!include", lambda loader, node: loader.construct_scalar(node))
    for y in sorted(d.rglob("*.yaml")):
        yaml.load(y.read_text(), Loader=L)   # raises on syntax errors (e.g. an unquoted ': ' in a description)


def validate(d: pathlib.Path) -> None:
    check_braces(d)
    check_yaml(d)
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
        v = VARIANTS[n]
        d = build_pk(n, v) if v.get("kind") == "pk" else build(n, v)
        write_coach_cfg(d, v)
        if v.get("adapter"):
            add_adapter(d, v["adapter"])
        if v.get("adapter"):
            print(f"  (references adapter {v['adapter']}; files are attached at eval/submission time)")
        else:
            validate(d)
