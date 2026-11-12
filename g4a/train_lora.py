"""G4A LoRA SFT on agent trajectories (Kaggle 4x L4, offline). Embedded into a generated Kaggle script.

Phase A (single process): install wheels, render data with the official chat template -> /kaggle/working/sft.pt
Phase B (torchrun x4): QLoRA (NF4) DDP training on the QAT-unquantized base, assistant-only loss
Phase C: write a vLLM-ready adapter (scorer naming, list target_modules) + report.json

TRAIN_CONFIG keys: base_model (Kaggle model slug of the transformers QAT-unquantized checkpoint), served_model,
enable_thinking, max_len, rank, alpha, lr, epochs, grad_accum, max_per_instance, tiers (glob list), exclude_repos,
val_frac, seed, final_message, quantize ("nf4"|"none").
"""

from __future__ import annotations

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

OUT = pathlib.Path("/kaggle/working")
T0 = time.time()


def log(*a) -> None:
    print(f"[{time.time() - T0:8.1f}s]", *a, flush=True)


def install() -> None:
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    wanted = []
    wh = glob.glob("/kaggle/input/**/adk_submission-*.whl", recursive=True)
    if wh:
        d = pathlib.Path(wh[0]).parent
        for pat in ("transformers-*.whl", "tokenizers-*.whl", "safetensors-*.whl", "bitsandbytes-*.whl"):
            wanted += [str(p) for p in d.glob(pat)]
    tw = glob.glob("/kaggle/input/**/peft-*.whl", recursive=True)
    if tw:
        d = pathlib.Path(tw[0]).parent
        wanted += [str(p) for p in d.glob("*.whl")]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *wanted], check=True)
    log("installed", [pathlib.Path(w).name for w in wanted])


def model_dir(slug: str) -> pathlib.Path:
    hits = glob.glob(f"/kaggle/input/**/{slug}/**/config.json", recursive=True)
    assert hits, f"model {slug} not attached"
    return pathlib.Path(hits[0]).parent


# ------------------------------------------------------------------ phase A: data
def prepare(cfg: dict) -> None:
    sys.path.insert(0, str(OUT))
    from transformers import AutoTokenizer
    from sft_data import load_kit, render_with_mask
    tok = AutoTokenizer.from_pretrained(str(model_dir(cfg["served_model"])))
    files = []
    for pat in cfg["tiers"]:
        files += sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
    log("data files:", [pathlib.Path(f).name for f in files])
    trajs = load_kit(files)
    excl = set(cfg.get("exclude_repos", []))
    trajs = [t for t in trajs if (t.get("repo") or "").lower() not in excl]
    rng = random.Random(cfg.get("seed", 0))
    rng.shuffle(trajs)
    per, kept = {}, []
    for t in trajs:
        key = t.get("instance") or t.get("id")
        if per.get(key, 0) >= cfg.get("max_per_instance", 2):
            continue
        per[key] = per.get(key, 0) + 1
        kept.append(t)
    examples, errs = [], {}
    for t in kept:
        msgs = list(t["messages"])
        if cfg.get("final_message") and msgs and msgs[-1].get("role") == "tool":
            msgs.append({"role": "assistant", "content": cfg["final_message"]})
        r = render_with_mask(tok, msgs, t["tools"], enable_thinking=cfg.get("enable_thinking", False),
                             max_len=cfg["max_len"])
        if "error" in r:
            k = r["error"].split(" ")[0]
            errs[k] = errs.get(k, 0) + 1
            continue
        examples.append({"input_ids": r["input_ids"], "labels": r["labels"], "instance": t.get("instance"),
                         "tier": t["tier"], "n": r["n_tokens"], "sup": r["n_supervised"]})
    insts = sorted({e["instance"] for e in examples})
    rng.shuffle(insts)
    n_val = max(8, int(len(insts) * cfg.get("val_frac", 0.02)))
    val_i = set(insts[:n_val])
    train = [e for e in examples if e["instance"] not in val_i]
    val = [e for e in examples if e["instance"] in val_i][:64]
    import torch
    torch.save({"train": train, "val": val}, OUT / "sft.pt")
    stats = {"trajectories": len(trajs), "kept_after_cap": len(kept), "rendered": len(examples), "errors": errs,
             "train": len(train), "val": len(val), "train_tokens": sum(e["n"] for e in train),
             "train_supervised": sum(e["sup"] for e in train),
             "len_p50": sorted(e["n"] for e in examples)[len(examples) // 2] if examples else 0,
             "by_tier": {k: sum(1 for e in train if e["tier"] == k) for k in {e["tier"] for e in train}}}
    (OUT / "data_stats.json").write_text(json.dumps(stats, indent=1))
    log("data:", json.dumps(stats))


# ------------------------------------------------------------------ phase B: training (one process per GPU)
LORA_RE = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def worker(cfg: dict) -> None:
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(cfg.get("seed", 0) + rank)
    data = torch.load(OUT / "sft.pt", weights_only=False)
    train, val = data["train"], data["val"]

    qkw = {}
    if cfg.get("quantize", "nf4") == "nf4":
        qkw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["vision_tower", "audio_tower", "embed_vision", "embed_audio", "lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(str(model_dir(cfg["base_model"])), dtype=torch.bfloat16,
                                                        device_map={"": local}, **qkw)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg["rank"], lora_alpha=cfg["alpha"], lora_dropout=0.0, bias="none",
                      target_modules=LORA_RE, task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    if rank == 0:
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        log(f"trainable params {n_tr / 1e6:.1f}M in {len(names)} tensors; e.g. {names[:2]}")
        assert not any("vision" in n or "audio" in n for n in names), "LoRA leaked into vision/audio towers"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0, betas=(0.9, 0.99))
    steps_per_epoch = math.ceil(len(train) / (world * cfg["grad_accum"]))
    total = steps_per_epoch * cfg["epochs"]
    warm = max(5, int(0.03 * total))

    def lr_at(s):
        if s < warm:
            return cfg["lr"] * (s + 1) / warm
        return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))

    def loss_on(ex) -> torch.Tensor:
        ids = torch.tensor([ex["input_ids"]], device=dev)
        lab = torch.tensor(ex["labels"], device=dev)
        pos = torch.nonzero(lab[1:] != -100).squeeze(-1)   # predict token t+1 at position t
        if pos.numel() == 0:
            return torch.zeros((), device=dev, requires_grad=True)
        out = model(input_ids=ids, logits_to_keep=pos, use_cache=False)
        logits = out.logits[0].float()
        tgt = lab[1:][pos]
        return torch.nn.functional.cross_entropy(logits, tgt)

    def evaluate() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ex in val[rank::world]:
                tot += float(loss_on(ex))
                n += 1
        t = torch.tensor([tot, n], device=dev)
        dist.all_reduce(t)
        model.train()
        return (t[0] / max(1, t[1])).item()

    v0 = evaluate()
    if rank == 0:
        log(f"val loss before: {v0:.4f}  | train {len(train)} ex, {total} optimizer steps, world {world}")
    step, t_start, hist = 0, time.time(), []
    model.train()
    for ep in range(cfg["epochs"]):
        order = list(range(len(train)))
        random.Random(cfg.get("seed", 0) + ep).shuffle(order)
        mine = order[rank::world]
        n_local = len(mine) - len(mine) % cfg["grad_accum"]
        for i in range(0, n_local, cfg["grad_accum"]):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            acc = 0.0
            for j in range(cfg["grad_accum"]):
                loss = loss_on(train[mine[i + j]]) / cfg["grad_accum"]
                loss.backward()
                acc += float(loss)
            for p in params:   # manual DDP all-reduce of LoRA grads
                if p.grad is not None:
                    dist.all_reduce(p.grad)
                    p.grad /= world
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            hist.append(acc)
            if rank == 0 and (step % 10 == 0 or step == 1):
                el = time.time() - t_start
                log(f"ep {ep} step {step}/{total} loss {sum(hist[-10:]) / len(hist[-10:]):.4f} lr {lr_at(step):.2e} "
                    f"{el / step:.1f}s/step eta {el / step * (total - step) / 60:.1f} min")
            if time.time() - T0 > cfg.get("max_hours", 10.5) * 3600:
                break
    v1 = evaluate()
    if rank == 0:
        log(f"val loss after: {v1:.4f} (before {v0:.4f})")
        d = OUT / "adapter_raw"
        model.save_pretrained(str(d))
        (OUT / "train_report.json").write_text(json.dumps({"val_before": v0, "val_after": v1, "steps": step,
                                                            "train_loss_last": sum(hist[-20:]) / max(1, len(hist[-20:]))}))
    dist.barrier()
    dist.destroy_process_group()


# ------------------------------------------------------------------ phase C: vLLM-ready adapter
def finalize(cfg: dict) -> None:
    from safetensors.torch import load_file, save_file
    src = OUT / "adapter_raw"
    st = load_file(str(src / "adapter_model.safetensors"))
    fixed = {}
    for k, v in st.items():
        k2 = k
        if not k2.startswith("base_model.model.model.language_model."):
            raise SystemExit(f"unexpected adapter key {k}")
        fixed[k2] = v.to(dtype=__import__("torch").bfloat16).contiguous()
    for scale_name, mult in (cfg.get("scales") or {"s100": 1.0}).items():
        dst = OUT / "adapters" / f"{cfg['adapter_name']}_{scale_name}"
        dst.mkdir(parents=True, exist_ok=True)
        out = {k: (v * mult if ".lora_B." in k else v) for k, v in fixed.items()}
        save_file(out, str(dst / "adapter_model.safetensors"))
        ac = json.loads((src / "adapter_config.json").read_text())
        ac["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        ac["base_model_name_or_path"] = f"google/{cfg['served_model']}"
        ac["inference_mode"] = True
        for junk in ("eva_config", "corda_config", "qalora_group_size", "use_qalora", "alora_invocation_tokens",
                     "arrow_config", "ensure_weight_tying", "target_parameters", "lora_bias", "layer_replication",
                     "megatron_config", "trainable_token_indices", "exclude_modules"):
            ac.pop(junk, None)
        (dst / "adapter_config.json").write_text(json.dumps(ac, indent=2))
        log(f"adapter {dst.name}: {len(out)} tensors, {(dst / 'adapter_model.safetensors').stat().st_size / 1e6:.1f} MB")
    shutil.rmtree(src, ignore_errors=True)
    for f in ("sft.pt",):
        (OUT / f).unlink(missing_ok=True)


def main(cfg: dict, sft_data_src: str) -> None:
    if "--worker" in sys.argv:
        worker(cfg)
        return
    install()
    (OUT / "sft_data.py").write_text(sft_data_src)
    (OUT / "train_config.json").write_text(json.dumps(cfg, indent=1))
    prepare(cfg)
    import torch
    n = torch.cuda.device_count()
    log(f"launching torchrun on {n} GPUs")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    r = subprocess.run([sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n}", sys.argv[0], "--worker"],
                       env=env)
    log("torchrun exit", r.returncode)
    if (OUT / "adapter_raw" / "adapter_model.safetensors").exists():
        finalize(cfg)
    log("done")
