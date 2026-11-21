#!/usr/bin/env python3
"""OpenAI-compatible mock model server for CPU tests of agent mechanics (no GPU).

Policies (choose with --policy):
  gold     : find the task from the prompt, apply its gold patch via run_command, then submit_patch, then stop.
  script   : replay a JSON list of steps from --script (each step: {"tool": name, "args": {...}} or {"text": "..."}),
             one step per model call per conversation (keyed by the first user message).
Usage: python3 tools/mock_llm.py --port 8011 --policy gold --tasks /kaggle/input/competitions/gemma-4-developer-agent/tasks.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
COUNTER = itertools.count(1)
STATE: dict = {}
LOG: list = []


def first_user_text(messages: list) -> str:
    for m in messages:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return c or ""
    return ""


def n_assistant_turns(messages: list) -> int:
    return sum(1 for m in messages if m.get("role") == "assistant")


def tool_call(name: str, args: dict) -> dict:
    return {"id": f"call_{next(COUNTER)}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def all_text(messages: list) -> str:
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            out += [p.get("text", "") for p in c if isinstance(p, dict)]
        elif isinstance(c, str):
            out.append(c)
    return "\n".join(out)


def role_of(messages: list) -> tuple[str, str]:
    sys_txt = " ".join(m.get("content") or "" for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str))
    m = re.search(r"You are (?:solver|engineer) (\d+)", sys_txt)
    if m:
        return "solver", m.group(1)
    if ("Two other engineers attempt the same issue" in sys_txt
            or "One other engineer works on the same issue" in sys_txt):   # P-K / BFx2 anchor (main tree)
        return "solver", "1"
    if "You are the lead engineer" in sys_txt:
        return "lead", ""
    if "You prepare the workspace" in sys_txt:
        return "setup", ""
    if "You are the planner" in sys_txt:
        return "planner", ""
    if "You are the reviewer" in sys_txt:
        return "reviewer", ""
    return "single", ""


def subst(obj, k: str):
    if isinstance(obj, str):
        return obj.replace("{K}", k)
    if isinstance(obj, list):
        return [subst(x, k) for x in obj]
    if isinstance(obj, dict):
        return {a: subst(b, k) for a, b in obj.items()}
    return obj


class Policy:
    def __init__(self, args):
        self.args = args
        self.tasks = []
        if args.tasks:
            self.tasks = [json.loads(x) for x in open(args.tasks)]
        self.script = json.load(open(args.script)) if args.script else []

    def gold(self, messages: list) -> dict:
        prompt = first_user_text(messages)
        task = next((t for t in self.tasks if t["problem_statement"].strip()[:200] in prompt), None)
        k = n_assistant_turns(messages)
        if task is None:
            return {"content": "I could not identify the task."}
        if k == 0:
            cmd = ("cd /workspace && git apply --whitespace=nowarn <<'G4A_EOF'\n" + task["patch"] +
                   ("" if task["patch"].endswith("\n") else "\n") + "G4A_EOF\ngit status --short | head -20")
            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}
        if k == 1:
            return {"tool_calls": [tool_call("submit_patch", {})]}
        return {"content": "Patch submitted."}

    def scripted(self, messages: list) -> dict:
        k = n_assistant_turns(messages)
        if k < len(self.script):
            step = self.script[k]
            if "tool" in step:
                return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}
            if "tools" in step:
                return {"tool_calls": [tool_call(t["tool"], t.get("args", {})) for t in step["tools"]]}
            return {"content": step.get("text", "")}
        return {"content": "Done."}

    def scriptgold(self, messages: list) -> dict:
        k = n_assistant_turns(messages)
        if k < len(self.script):
            return self.scripted(messages)
        shifted = [m for m in messages if m.get("role") != "assistant"] + [{"role": "assistant"}] * (k - len(self.script))
        return self.gold(shifted)

    def find_task(self, messages: list):
        txt = all_text(messages)
        return next((t for t in self.tasks if t["problem_statement"].strip()[:200] in txt), None)

    def roles(self, messages: list) -> dict:
        role, k = role_of(messages)
        steps = (self.script.get(role + k) or self.script.get(role, [])) if isinstance(self.script, dict) else []
        i = n_assistant_turns(messages)
        if i >= len(steps):
            return {"content": "Done."}
        step = subst(steps[i], k)
        if "gold_in" in step:
            task = self.find_task(messages)
            if task is None:
                return {"content": "no task"}
            d = step["gold_in"]
            cmd = (f"cd /workspace/{d} && git apply --whitespace=nowarn <<'G4A_EOF'\n" + task["patch"] +
                   ("" if task["patch"].endswith("\n") else "\n") + "G4A_EOF\ngit status --short | head -5")
            return {"tool_calls": [tool_call("run_command", {"command": cmd})]}
        if "tool" in step:
            return {"tool_calls": [tool_call(step["tool"], step.get("args", {}))]}
        return {"content": step.get("text", "")}

    def respond(self, body: dict) -> dict:
        messages = body.get("messages", [])
        pol = self.args.policy
        if pol == "roles":
            time.sleep(float(getattr(self.args, "delay", 0) or 0))
            role, k = role_of(messages)
            if os.environ.get("G4A_MOCK_DUMP") and n_assistant_turns(messages) == 0 and role in ("single", "lead"):
                with open(os.environ["G4A_MOCK_DUMP"], "a") as f:
                    f.write(json.dumps({"role": role, "messages": messages, "tools": [t.get("function", {}).get("name") for t in body.get("tools", [])]}) + "\n")
            t0 = time.time()
            out = self.roles(messages)
            msg = {"role": "assistant", "content": out.get("content")}
            if out.get("tool_calls"):
                msg["tool_calls"] = out["tool_calls"]
            with LOCK:
                LOG.append({"t": round(time.time(), 2), "role": role + k, "turn": n_assistant_turns(messages),
                            "reply": (out.get("tool_calls") or [{}])[0].get("function", {}).get("name") or out.get("content")})
            return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": "mock",
                    "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if out.get("tool_calls") else "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
        out = self.gold(messages) if pol == "gold" else (self.scriptgold(messages) if pol == "scriptgold" else self.scripted(messages))
        msg = {"role": "assistant", "content": out.get("content")}
        finish = "stop"
        if out.get("tool_calls"):
            msg["tool_calls"] = out["tool_calls"]
            finish = "tool_calls"
        with LOCK:
            LOG.append({"n_messages": len(messages), "reply": msg,
                        "conv": hashlib.sha1(first_user_text(messages).encode()).hexdigest()[:8]})
        return {"id": f"mock-{next(COUNTER)}", "object": "chat.completion", "created": 0, "model": body.get("model", "mock"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}


def make_handler(policy: Policy):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": "mock", "object": "model"}]})
            elif self.path.rstrip("/").endswith("/log"):
                self._send(200, {"log": LOG})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path.rstrip("/").endswith("/chat/completions"):
                self._send(200, policy.respond(body))
            else:
                self._send(404, {"error": "not found"})

    return H


def serve(port: int, policy: str = "gold", tasks: str | None = None, script: str | None = None,
          delay: float = 0.0) -> ThreadingHTTPServer:
    args = argparse.Namespace(policy=policy, tasks=tasks, script=script, delay=delay)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(Policy(args)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--policy", default="gold", choices=["gold", "script", "scriptgold", "roles"])
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--script", default=None)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(Policy(a))).serve_forever()
