"""G4A measurement session on Kaggle 4x L4 (scorer stack: official wheelhouse vLLM 0.19.1 + adk_submission VllmServer).

Answers:
  G1  Does Gemma 4 emit several tool calls in one response (vLLM gemma4 parser), and does ADK run
      AgentTool sub-agents concurrently when it does?
  G2  Which LoRA layouts load and take effect on the w4a16 checkpoints, and what is the decode overhead?
  T   Decode/prefill throughput at 1/2/4/8 streams for 31B and E4B.
Writes /kaggle/working/measure.json (updated after every step).
"""

import asyncio
import glob
import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time
import traceback

T0 = time.time()
OUT = pathlib.Path("/kaggle/working")
RES: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}


def save() -> None:
    RES["elapsed_s"] = round(time.time() - T0, 1)
    (OUT / "measure.json").write_text(json.dumps(RES, indent=1, default=str))


def log(*a) -> None:
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- environment (as in the starter notebook)
os.environ.update({
    "TRANSFORMERS_NO_TF": "1", "TRANSFORMERS_NO_FLAX": "1", "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1200", "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
    "NCCL_DEBUG": "WARN", "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_TELEMETRY": "False",
    "LITELLM_LOG": "WARNING", "OPENAI_API_KEY": "EMPTY", "LOCAL_API_KEY": "EMPTY",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OTEL_SDK_DISABLED": "true",
})

wh = [p for p in glob.glob("/kaggle/input/**/gemma-4-developer-agent-wheelhouse", recursive=True)]
assert wh, "wheelhouse dataset not mounted"
WHEELHOUSE = pathlib.Path(wh[0])
for pat in ("/usr/local/lib/python*/dist-packages/*cutlass*.pth", "/usr/local/lib/python*/site-packages/*cutlass*.pth"):
    for p in glob.glob(pat):
        try:
            os.unlink(p)
        except OSError:
            pass
tmp_whl = pathlib.Path("/tmp/wheelhouse")
tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in w.name.lower():
        continue
    name = w.name.replace("cu128", "+cu128") if ("cu128" in w.name and "+" not in w.name) else w.name
    t = tmp_whl / name
    if not t.exists():
        try:
            os.symlink(w, t)
        except OSError:
            shutil.copyfile(w, t)
log("installing wheelhouse ...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall",
                *sorted(str(w) for w in tmp_whl.glob("*.whl"))], check=True)
log("wheelhouse installed")

import httpx  # noqa: E402
import torch  # noqa: E402

RES["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                                   capture_output=True, text=True).stdout
RES["torch_cuda_devices"] = torch.cuda.device_count()
save()

MODELS = {
    "31b": "gemma-4-31b-it-qat-w4a16-ct",
    "e4b": "gemma-4-e4b-it-qat-w4a16-ct",
}


def model_path(name: str) -> pathlib.Path:
    hits = glob.glob(f"/kaggle/input/**/{name}/*/config.json", recursive=True) + \
        glob.glob(f"/kaggle/input/**/{name}/config.json", recursive=True)
    assert hits, f"model {name} not mounted"
    return pathlib.Path(hits[0]).parent


# ---------------------------------------------------------------- model configs + per-layer LoRA shapes
def text_cfg(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def layer_shapes(tc: dict) -> list[dict]:
    """(in, out) per projection per layer, mirroring transformers 5.13 modeling_gemma4."""
    L = tc["num_hidden_layers"]
    H = tc["hidden_size"]
    nh = tc["num_attention_heads"]
    kvh = tc["num_key_value_heads"]
    hd = tc["head_dim"]
    ghd = tc.get("global_head_dim") or hd
    gkvh = tc.get("num_global_key_value_heads") or kvh
    keqv = bool(tc.get("attention_k_eq_v", False))
    nshared = tc.get("num_kv_shared_layers", 0) or 0
    dbl = bool(tc.get("use_double_wide_mlp", False))
    inter = tc["intermediate_size"]
    types = tc.get("layer_types") or ["sliding_attention"] * L
    first_shared = L - nshared
    out = []
    for i in range(L):
        is_global = types[i] != "sliding_attention"
        d = ghd if is_global else hd
        alt = keqv and is_global
        kv = gkvh if alt else kvh
        shared = i >= first_shared >= 0 and nshared > 0
        it = inter * (2 if (dbl and shared) else 1)
        s = {"q_proj": (H, nh * d), "o_proj": (nh * d, H), "gate_proj": (H, it), "up_proj": (H, it), "down_proj": (it, H)}
        if not shared:
            s["k_proj"] = (H, kv * d)
            if not alt:
                s["v_proj"] = (H, kv * d)
        out.append(s)
    return out


def make_adapter(root: pathlib.Path, name: str, base_id: str, shapes: list[dict], targets: list[str],
                 r: int = 8, b_std: float = 2e-3, seed: int = 0) -> pathlib.Path:
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for i, s in enumerate(shapes):
        for t in targets:
            if t not in s:
                continue
            fin, fout = s[t]
            blk = "self_attn" if t in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            pre = f"base_model.model.model.language_model.layers.{i}.{blk}.{t}"
            tensors[pre + ".lora_A.weight"] = (torch.randn(r, fin, generator=g) / math.sqrt(fin)).to(torch.bfloat16)
            tensors[pre + ".lora_B.weight"] = (torch.randn(fout, r, generator=g) * b_std).to(torch.bfloat16)
    d = root / "adapters" / name
    d.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(d / "adapter_model.safetensors"))
    cfg = {"alpha_pattern": {}, "auto_mapping": None, "base_model_name_or_path": f"google/{base_id}", "bias": "none",
           "fan_in_fan_out": False, "inference_mode": True, "init_lora_weights": True, "layer_replication": None,
           "layers_pattern": None, "layers_to_transform": None, "loftq_config": {}, "lora_alpha": r,
           "lora_dropout": 0.0, "megatron_config": None, "megatron_core": "megatron.core", "modules_to_save": None,
           "peft_type": "LORA", "r": r, "rank_pattern": {}, "revision": None, "target_modules": targets,
           "task_type": "CAUSAL_LM", "use_dora": False, "use_rslora": False}
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    return d


# ---------------------------------------------------------------- server management (scorer code path)
from adk_submission import VllmConfig, VllmServer, discover_adapters  # noqa: E402
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS  # noqa: E402

SERVER = None


def start_server(mpath: pathlib.Path, sub_dir: pathlib.Path | None) -> tuple[float, list[str]]:
    global SERVER
    adapters = discover_adapters(str(sub_dir), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS) if sub_dir else None
    amap = getattr(adapters, "adapters", None) or {}
    ranks = [r for info in amap.values() if (r := getattr(info, "rank", None))]
    cfg = VllmConfig(model=str(mpath), port=8000, host="127.0.0.1", tool_call_parser="gemma4",
                     reasoning_parser="gemma4", max_model_len=32768, dtype="bfloat16", gpu_memory_utilization=0.90,
                     enable_auto_tool_choice=True, enable_lora=bool(amap), max_loras=max(1, len(amap)),
                     max_lora_rank=max(ranks) if ranks else 128, scheduler_reserve_full_isl=False,
                     tensor_parallel_size=4, startup_timeout=60 * 20, extra_args=())
    t = time.time()
    SERVER = VllmServer(cfg, adapter_manifest=adapters)
    SERVER.start()
    return time.time() - t, list(amap)


def stop_server() -> None:
    global SERVER
    if SERVER is not None:
        try:
            SERVER.stop()
        except Exception as e:  # noqa: BLE001
            log("stop error", e)
        SERVER = None
    time.sleep(10)


def served_models() -> list[str]:
    r = httpx.get("http://127.0.0.1:8000/v1/models", timeout=30)
    return [m["id"] for m in r.json()["data"]]


# ---------------------------------------------------------------- throughput
FILLER = None


def filler_text(n_tokens: int, salt: int) -> str:
    global FILLER
    if FILLER is None:
        import inspect
        import swegemma.harness.agent_runner as ar
        import swegemma.harness.verification as vf
        FILLER = (inspect.getsource(ar) + inspect.getsource(vf)) * 4
    approx_chars = int(n_tokens * 3.2)
    start = (salt * 7919) % max(1, len(FILLER) - approx_chars - 1)
    return f"[req {salt} {random.random()}]\n" + FILLER[start:start + approx_chars]


async def one_stream(client: httpx.AsyncClient, model: str, prompt_tokens: int, out_tokens: int, salt: int) -> dict:
    body = {"model": model, "stream": True, "max_tokens": out_tokens, "min_tokens": out_tokens, "temperature": 0.7,
            "messages": [{"role": "user", "content": "Summarize this code in detail:\n" + filler_text(prompt_tokens, salt)}],
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
    t0 = time.time()
    ttft = None
    n = 0
    usage = None
    async with client.stream("POST", "http://127.0.0.1:8000/v1/chat/completions", json=body, timeout=600) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.time() - t0
                    n += 1
    total = time.time() - t0
    ct = (usage or {}).get("completion_tokens", n)
    pt = (usage or {}).get("prompt_tokens")
    dec = ct / max(1e-6, total - (ttft or 0))
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(ttft or -1, 3), "total_s": round(total, 3),
            "decode_tps": round(dec, 2)}


async def throughput(model: str, streams: int, prompt_tokens: int = 4000, out_tokens: int = 384) -> dict:
    async with httpx.AsyncClient() as client:
        t0 = time.time()
        res = await asyncio.gather(*[one_stream(client, model, prompt_tokens, out_tokens, s + 100 * streams)
                                     for s in range(streams)])
        wall = time.time() - t0
    agg = sum(r["completion_tokens"] for r in res) / wall
    return {"streams": streams, "wall_s": round(wall, 2), "aggregate_out_tps": round(agg, 2),
            "per_stream_decode_tps": [r["decode_tps"] for r in res], "ttft_s": [r["ttft_s"] for r in res]}


# ---------------------------------------------------------------- G1a: raw multi-tool-call emission
TOOLS = [
    {"type": "function", "function": {"name": "solver", "description": "Delegate one independent attempt at the task to a solver sub-agent working in its own copy of the repository.",
                                      "parameters": {"type": "object", "properties": {"request": {"type": "string", "description": "Instructions for this solver: workspace dir and strategy."}}, "required": ["request"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command.",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
SYS_FANOUT = ("You are the lead engineer. In your FIRST response you must call the `solver` tool exactly 3 times "
              "in parallel (three tool calls in this single response), one per strategy: 1) minimal fix in .w1, "
              "2) test-first fix in .w2, 3) root-cause analysis fix in .w3. Do not call any other tool and do not "
              "write prose before the calls.")
ISSUE = "Bug: `parse_size('10KB')` returns 10 instead of 10240 in utils/units.py. Please fix."


def multi_tool_probe(model: str, thinking: bool, trials: int = 4) -> dict:
    counts = []
    texts = []
    for k in range(trials):
        body = {"model": model, "temperature": 0.7, "max_tokens": 2048, "tools": TOOLS, "tool_choice": "auto",
                "messages": [{"role": "system", "content": SYS_FANOUT}, {"role": "user", "content": ISSUE}],
                "chat_template_kwargs": {"enable_thinking": thinking}}
        try:
            r = httpx.post("http://127.0.0.1:8000/v1/chat/completions", json=body, timeout=600).json()
            msg = r["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            counts.append(len(tcs))
            texts.append({"n": len(tcs), "names": [t["function"]["name"] for t in tcs],
                          "args": [t["function"]["arguments"][:120] for t in tcs], "content": (msg.get("content") or "")[:200]})
        except Exception as e:  # noqa: BLE001
            counts.append(-1)
            texts.append({"error": repr(e)[:300]})
    return {"thinking": thinking, "tool_call_counts": counts, "samples": texts}


# ---------------------------------------------------------------- G1b: ADK AgentTool concurrency
def adk_fanout_probe(model: str) -> dict:
    import litellm
    from google.adk.agents import LlmAgent
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.adk.tools.agent_tool import AgentTool
    from google.genai import types as gt
    litellm.drop_params = True

    spans: dict = {}

    def before_model(callback_context, llm_request):  # noqa: ANN001
        key = (callback_context.agent_name, callback_context.invocation_id)
        spans.setdefault(key, [time.time(), None])
        return None

    def after_model(callback_context, llm_response):  # noqa: ANN001
        key = (callback_context.agent_name, callback_context.invocation_id)
        if key in spans:
            spans[key][1] = time.time()
        return None

    lm = LiteLlm(model=f"openai/{model}", api_base="http://127.0.0.1:8000/v1", api_key="EMPTY")
    gen = gt.GenerateContentConfig(temperature=0.7, max_output_tokens=600)
    solver = LlmAgent(name="solver", model=lm, instruction="You are a solver. Write a detailed 250-word plan for the request, then stop.",
                      generate_content_config=gen, before_model_callback=before_model, after_model_callback=after_model)
    lead = LlmAgent(name="lead", model=lm, instruction=SYS_FANOUT, tools=[AgentTool(agent=solver)],
                    generate_content_config=gt.GenerateContentConfig(temperature=0.7, max_output_tokens=1024),
                    before_model_callback=before_model, after_model_callback=after_model)

    async def go():
        ss = InMemorySessionService()
        sess = await ss.create_session(app_name="probe", user_id="u")
        runner = Runner(app_name="probe", agent=lead, session_service=ss)
        n_calls = 0
        async for ev in runner.run_async(user_id="u", session_id=sess.id,
                                         new_message=gt.Content(role="user", parts=[gt.Part(text=ISSUE)])):
            for p in (ev.content.parts if ev.content else []) or []:
                if getattr(p, "function_call", None):
                    n_calls += 1
        return n_calls

    t0 = time.time()
    try:
        n_calls = asyncio.run(go())
        err = None
    except Exception as e:  # noqa: BLE001
        n_calls, err = -1, repr(e)[:500]
    iv = sorted((round(a - t0, 2), round((b or time.time()) - t0, 2)) for (name, _), (a, b) in spans.items() if name == "solver")
    overlap = any(x[0] < y[1] and y[0] < x[1] for i, x in enumerate(iv) for y in iv[i + 1:])
    return {"function_calls_emitted": n_calls, "solver_intervals_s": iv, "solvers_overlap": overlap,
            "wall_s": round(time.time() - t0, 1), "error": err}


# ---------------------------------------------------------------- G2: LoRA load + effect + overhead
def greedy(model: str, prompt: str, n: int = 48) -> dict:
    body = {"model": model, "temperature": 0.0, "max_tokens": n, "logprobs": True, "top_logprobs": 1,
            "messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": {"enable_thinking": False}}
    r = httpx.post("http://127.0.0.1:8000/v1/chat/completions", json=body, timeout=600)
    if r.status_code != 200:
        return {"ok": False, "status": r.status_code, "body": r.text[:400]}
    j = r.json()
    ch = j["choices"][0]
    lps = [round(t["logprob"], 4) for t in (ch.get("logprobs") or {}).get("content", [])[:16]]
    return {"ok": True, "text": ch["message"].get("content", "")[:160], "first_logprobs": lps}


def run_model(key: str) -> None:
    name = MODELS[key]
    mpath = model_path(name)
    cfg = json.loads((mpath / "config.json").read_text())
    tc = text_cfg(cfg)
    RES.setdefault(key, {})["text_config"] = {k: tc.get(k) for k in (
        "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
        "head_dim", "global_head_dim", "num_global_key_value_heads", "attention_k_eq_v", "num_kv_shared_layers",
        "use_double_wide_mlp", "sliding_window", "enable_moe_block")}
    RES[key]["layer_types_count"] = {t: (tc.get("layer_types") or []).count(t) for t in set(tc.get("layer_types") or [])}
    RES[key]["quantization_config"] = str(cfg.get("quantization_config"))[:600]
    shapes = layer_shapes(tc)
    save()

    # ---- base server: throughput + G1
    st, _ = start_server(mpath, None)
    RES[key]["server_start_s"] = round(st, 1)
    base_id = served_models()[0]
    RES[key]["served_model_id"] = base_id
    log(key, "server up in", round(st), "s; id", base_id)
    save()
    tp = []
    for s in (1, 2, 4, 8):
        try:
            tp.append(asyncio.run(throughput(base_id, s)))
        except Exception as e:  # noqa: BLE001
            tp.append({"streams": s, "error": repr(e)[:300]})
        log(key, "throughput", tp[-1])
        RES[key]["throughput_base"] = tp
        save()
    for thinking in (False, True):
        try:
            RES[key].setdefault("multi_tool_raw", []).append(multi_tool_probe(base_id, thinking))
        except Exception as e:  # noqa: BLE001
            RES[key].setdefault("multi_tool_raw", []).append({"thinking": thinking, "error": repr(e)[:300]})
        log(key, "multi-tool", RES[key]["multi_tool_raw"][-1].get("tool_call_counts"))
        save()
    try:
        RES[key]["adk_fanout"] = adk_fanout_probe(base_id)
    except Exception as e:  # noqa: BLE001
        RES[key]["adk_fanout"] = {"error": traceback.format_exc()[-800:]}
    log(key, "adk fanout", RES[key]["adk_fanout"])
    probe_prompt = "Write a Python function that parses sizes like '10KB' into bytes."
    RES[key]["base_greedy"] = greedy(base_id, probe_prompt)
    save()
    stop_server()

    # ---- LoRA server: four layouts mounted at once
    sub = pathlib.Path(f"/kaggle/working/lora_{key}")
    shutil.rmtree(sub, ignore_errors=True)
    layouts = {"qo": ["q_proj", "o_proj"], "qkvo": ["q_proj", "k_proj", "v_proj", "o_proj"],
               "mlp": ["gate_proj", "up_proj", "down_proj"],
               "all7": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
    for i, (ln, tg) in enumerate(layouts.items()):
        make_adapter(sub, f"l_{ln}", name, shapes, tg, r=8, seed=i)
    RES[key]["adapter_sizes_mb"] = {p.parent.name: round(p.stat().st_size / 1e6, 1)
                                    for p in sub.glob("adapters/*/adapter_model.safetensors")}
    save()
    try:
        st, mounted = start_server(mpath, sub)
        RES[key]["lora_server_start_s"] = round(st, 1)
        RES[key]["lora_mounted"] = mounted
        RES[key]["lora_served_ids"] = served_models()
        save()
        base_id = [m for m in served_models() if not m.startswith("l_")][0]
        RES[key]["base_greedy_with_lora_enabled"] = greedy(base_id, probe_prompt)
        for ln in layouts:
            RES[key].setdefault("lora_greedy", {})[ln] = greedy(f"l_{ln}", probe_prompt)
            log(key, "lora", ln, RES[key]["lora_greedy"][ln].get("ok"), RES[key]["lora_greedy"][ln].get("first_logprobs", [])[:4])
            save()
        for s in (1, 4):
            for target in (base_id, "l_all7", "l_qo"):
                try:
                    r = asyncio.run(throughput(target, s))
                except Exception as e:  # noqa: BLE001
                    r = {"streams": s, "error": repr(e)[:300]}
                r["target"] = target
                RES[key].setdefault("throughput_lora_server", []).append(r)
                log(key, "lora throughput", r)
                save()
    except Exception as e:  # noqa: BLE001
        RES[key]["lora_error"] = traceback.format_exc()[-2000:]
        log(key, "LoRA server failed", repr(e)[:300])
        try:
            log_tail = pathlib.Path(getattr(SERVER, "log_path", "") or "/dev/null").read_text()[-3000:]
            RES[key]["lora_server_log_tail"] = log_tail
        except Exception:  # noqa: BLE001
            pass
    save()
    stop_server()


for key in ("31b", "e4b"):
    try:
        run_model(key)
    except Exception:  # noqa: BLE001
        RES.setdefault(key, {})["fatal"] = traceback.format_exc()[-2000:]
        log(key, "FATAL", RES[key]["fatal"])
        stop_server()
    save()

log("done")
RES["done"] = True
save()
