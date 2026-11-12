#!/usr/bin/env python3
"""Generate a private, CPU-only Kaggle notebook that writes /kaggle/working/submission.zip.

Small text bundles are embedded directly in the notebook. Bundles with large binary files
(LoRA adapters) are copied from an attached private dataset instead (--dataset owner/slug,
with --dataset-subdir pointing at the bundle folder inside that dataset).

Usage:
  python3 tools/make_sub_notebook.py BUNDLE_DIR --slug g4a-sub-xyz --title "g4a sub xyz" [--note "..."]
  python3 tools/make_sub_notebook.py BUNDLE_DIR --slug ... --dataset adityachauhanx/g4a-bundles --dataset-subdir xyz
Then: kaggle kernels push -p kaggle/<slug>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib

USER = "adityachauhanx"
COMPETITION = "gemma-4-developer-agent"
ALLOWED = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
MAX_EMBED_BYTES = 400_000


def collect(bundle: pathlib.Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for p in sorted(bundle.rglob("*")):
        if p.is_symlink():
            raise SystemExit(f"symlink not allowed: {p}")
        if p.is_file():
            rel = p.relative_to(bundle).as_posix()
            if p.suffix.lower() not in ALLOWED:
                raise SystemExit(f"disallowed extension: {rel}")
            files[rel] = p.read_bytes()
    roots = [n for n in files if n in ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")]
    if len(roots) != 1:
        raise SystemExit(f"need exactly one root config, found {roots}")
    return files


def digest(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    return h.hexdigest()[:12]


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--dataset", default=None, help="owner/slug of a private dataset holding the bundle")
    ap.add_argument("--dataset-subdir", default="")
    ap.add_argument("--out", default="kaggle")
    ap.add_argument("--adapter", action="append", default=[],
                    help="TRAIN_KERNEL_SLUG:ADAPTER_DIR=ADAPTER_NAME (copied into adapters/ADAPTER_NAME at run time)")
    args = ap.parse_args()

    bundle = pathlib.Path(args.bundle).resolve()
    files = collect(bundle)
    dg = digest(files)
    total = sum(len(v) for v in files.values())
    out_dir = pathlib.Path(args.out) / args.slug
    out_dir.mkdir(parents=True, exist_ok=True)

    common_tail = f'''
import zipfile, hashlib, pathlib
out = pathlib.Path("/kaggle/working/submission.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name in sorted(FILES):
        z.writestr(name, FILES[name])
h = hashlib.sha256()
for name in sorted(FILES):
    h.update(name.encode() + b"\\0" + hashlib.sha256(FILES[name]).digest())
assert h.hexdigest()[:12] == "{dg}", "bundle digest mismatch"
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None and "agent.yaml" in z.namelist()
    print("submission.zip OK:", len(z.namelist()), "files,", out.stat().st_size, "bytes, digest {dg}")
    for n in z.namelist():
        print("  ", n)
'''
    adapter_code = ""
    kernel_sources = []
    for spec in args.adapter:
        left, name = spec.split("=", 1)
        ks, src = left.split(":", 1)
        kernel_sources.append(f"{USER}/{ks}")
        adapter_code += f'''
import glob as _g, hashlib as _h, pathlib as _p
_hits = [_p.Path(h).parent for h in _g.glob("/kaggle/input/**/adapters/{src}/adapter_model.safetensors", recursive=True)]
assert len(_hits) >= 1, "adapter {src} not attached"
for _f in ("adapter_config.json", "adapter_model.safetensors"):
    FILES["adapters/{name}/" + _f] = (_hits[0] / _f).read_bytes()
print("adapter {name} <- {src}:", _h.sha256(FILES["adapters/{name}/adapter_model.safetensors"]).hexdigest()[:12],
      len(FILES["adapters/{name}/adapter_model.safetensors"]), "bytes")
'''
    if args.dataset:
        sub = args.dataset_subdir.strip("/")
        load = f'''
import pathlib
roots = list(pathlib.Path("/kaggle/input").rglob("agent.yaml"))
cands = [r.parent for r in roots if r.parent.as_posix().rstrip("/").endswith("{sub}")] if "{sub}" else [r.parent for r in roots]
assert len(cands) == 1, f"bundle not found uniquely: {{cands}}"
base = cands[0]
FILES = {{p.relative_to(base).as_posix(): p.read_bytes() for p in sorted(base.rglob("*")) if p.is_file()}}
'''
        sources = [args.dataset]
    else:
        if total > MAX_EMBED_BYTES:
            raise SystemExit(f"bundle is {total} bytes; use --dataset for large bundles")
        enc = {k: base64.b64encode(v).decode() for k, v in files.items()}
        load = "import base64\nFILES = {k: base64.b64decode(v) for k, v in " + json.dumps(enc, indent=1) + ".items()}\n"
        sources = []

    listing = "\n".join(f"- `{k}` ({len(v)} bytes)" for k, v in sorted(files.items()))
    nb = {
        "cells": [
            md_cell(f"# {args.title}\n\nWrites `submission.zip` (bundle digest `{dg}`).\n\n{args.note}\n\nFiles:\n{listing}\n"),
            code_cell(load + adapter_code + common_tail.replace(
                'assert h.hexdigest()[:12] == "' + dg + '", "bundle digest mismatch"',
                '' if args.adapter else 'assert h.hexdigest()[:12] == "' + dg + '", "bundle digest mismatch"')),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (out_dir / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {
        "id": f"{USER}/{args.slug}",
        "title": args.title,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": sources,
        "competition_sources": [COMPETITION],
        "kernel_sources": sorted(set(kernel_sources)),
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out_dir} (digest {dg}, {len(files)} files, {total} bytes)")


if __name__ == "__main__":
    main()
