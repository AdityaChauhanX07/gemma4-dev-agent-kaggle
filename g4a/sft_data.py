"""Render agent trajectories with the OFFICIAL Gemma 4 chat template and build assistant-only loss masks.

Exactness rule: a training sequence must equal what vLLM renders at inference for the same messages/tools/kwargs.
We render the full conversation once, and locate each assistant turn's span by rendering the prefix that ends
right before it (add_generation_prompt=True) and the prefix that includes it. Rendering must be append-only
(true when no reasoning text is kept in history); otherwise the example is rejected.
"""

from __future__ import annotations

import json
import pathlib
from typing import Iterable


def load_kit(paths: Iterable[str | pathlib.Path], max_tool_calls: int | None = None) -> list[dict]:
    out = []
    for p in paths:
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                msgs = r.get("messages")
                if not msgs:
                    continue
                if max_tool_calls and (r.get("tool_calls") or 0) > max_tool_calls:
                    continue
                out.append({"id": r.get("id"), "instance": r.get("instance") or r.get("issue"), "repo": r.get("repo"),
                            "messages": msgs, "tools": r.get("tools"), "tier": pathlib.Path(p).name})
    return out


def _clean_messages(msgs: list[dict]) -> list[dict]:
    """Drop reasoning fields (thinking-off rendering) and normalize tool-call arguments to JSON strings."""
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if k not in ("reasoning", "reasoning_content", "thinking")}
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except Exception:  # noqa: BLE001
                        pass
                tcs.append(tc)
            m["tool_calls"] = tcs
        out.append(m)
    return out


def render_with_mask(tok, messages: list[dict], tools: list | None, *, enable_thinking: bool = False,
                     max_len: int = 16384, min_turns: int = 4) -> dict | None:
    msgs = _clean_messages(messages)
    kw = dict(tools=tools, tokenize=False, enable_thinking=enable_thinking)
    try:
        full = tok.apply_chat_template(msgs, add_generation_prompt=False, **kw)
    except Exception as e:  # noqa: BLE001
        return {"error": f"render: {e}"}
    spans = []
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        try:
            before = tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)
            upto = tok.apply_chat_template(msgs[: i + 1], add_generation_prompt=False, **kw)
        except Exception as e:  # noqa: BLE001
            return {"error": f"render prefix: {e}"}
        if not full.startswith(upto) or not upto.startswith(before):
            return {"error": "non-append-only rendering"}
        spans.append((len(before), len(upto)))
    if not spans:
        return {"error": "no assistant turns"}
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    truncated = False
    if len(ids) > max_len:
        # keep an exact prefix of the conversation: cut right after the last assistant turn that fits
        fit = [sp for sp in spans if any(o[1] >= sp[1] for o in offs[:max_len]) and offs[min(max_len, len(offs)) - 1][1] >= sp[1]]
        if len(fit) < min_turns:
            return {"error": f"too long {len(ids)}", "n_tokens": len(ids)}
        end_char = fit[-1][1]
        cut = next(i for i, o in enumerate(offs) if o[1] >= end_char) + 1
        ids, offs, spans = ids[:cut], offs[:cut], fit
        truncated = True
    labels = [-100] * len(ids)
    j = 0
    sup = 0
    for (a, b) in spans:
        while j < len(offs) and offs[j][1] <= a:
            j += 1
        k = j
        while k < len(offs) and offs[k][0] < b:
            if offs[k][0] >= a:
                labels[k] = ids[k]
                sup += 1
            k += 1
    return {"input_ids": ids, "labels": labels, "n_tokens": len(ids), "n_supervised": sup, "text": full,
            "truncated": truncated}
