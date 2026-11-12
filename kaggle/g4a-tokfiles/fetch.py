import glob, shutil, pathlib, json
out = pathlib.Path("/kaggle/working")
for name in ["gemma-4-31b-it-qat-w4a16-ct", "gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e4b-it-qat-q4_0-unquantized", "gemma-4-31b-it-qat-q4_0-unquantized"]:
    hits = glob.glob(f"/kaggle/input/**/{name}/**/config.json", recursive=True)
    if not hits:
        print("missing", name); continue
    src = pathlib.Path(hits[0]).parent
    dst = out / name; dst.mkdir(exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix in (".json", ".jinja", ".md", ".txt") and f.stat().st_size < 50_000_000:
            shutil.copy(f, dst / f.name)
    print(name, sorted(p.name for p in src.iterdir()))
    idx = list(src.glob("*.safetensors.index.json"))
    if idx:
        keys = list(json.load(open(idx[0]))["weight_map"])[:60]
        (dst / "weight_keys_head.txt").write_text("\n".join(keys))
    else:
        try:
            from safetensors import safe_open
            st = sorted(src.glob("*.safetensors"))[0]
            with safe_open(str(st), "pt") as f:
                ks = list(f.keys())
            (dst / "weight_keys.txt").write_text("\n".join(ks))
            print(name, "n tensors", len(ks))
        except Exception as e:
            print("keys error", e)
