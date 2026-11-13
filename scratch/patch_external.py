import pathlib
p = pathlib.Path("g4a/eval_runner.py")
s = p.read_text()
# 1) harness-only install (TPU / external server): skip GPU-only wheels
old = '''    for w in wheelhouse.glob("*.whl"):
        if "cutlass" in w.name.lower():
            continue'''
new = '''    gpu_only = re.compile(r"^(torch|torchvision|torchaudio|vllm|nvidia|triton|xformers|flashinfer|cupy|cuda|bitsandbytes|"
                          r"xgrammar|llguidance|compressed_tensors|outlines|lm_format_enforcer|mistral_common|ray|"
                          r"opencv|cutlass|deep_gemm|flash_attn)", re.I)
    harness_only = os.environ.get("G4A_HARNESS_ONLY") == "1"
    for w in wheelhouse.glob("*.whl"):
        if "cutlass" in w.name.lower():
            continue
        if harness_only and gpu_only.match(w.name):
            continue'''
assert s.count(old) == 1; s = s.replace(old, new)
# 2) external server registry
old = '''# ------------------------------------------------------------------ vLLM freeze watchdog'''
new = '''def start_external(model_name: str, url: str, served: str):
    """Use an already running OpenAI-compatible server (e.g. vLLM on TPU): registry only, no watchdog."""
    from adk_submission import ModelRegistry
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch
    from google.adk.models.lite_llm import LiteLlm
    install_litellm_reasoning_patch()
    reg = ModelRegistry()
    reg.register(model_name, LiteLlm(model=f"openai/{served}", api_base=url, api_key="EMPTY"))
    log(f"external server {url} serving {served} as {model_name}")

    class _External:
        def stop(self) -> None:
            pass
    return _External(), reg, None


# ------------------------------------------------------------------ vLLM freeze watchdog'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''    else:
        server, registry, manifest = start_server(cfg["model"], list(bundles.values()))
    dog = None'''
new = '''    elif cfg.get("external_server"):
        ext = cfg["external_server"]
        server, registry, manifest = start_external(cfg["model"], ext["url"], ext["served"])
    else:
        server, registry, manifest = start_server(cfg["model"], list(bundles.values()))
    dog = None'''
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s); print("ok")
