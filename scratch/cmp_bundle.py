import json, re, sys, pathlib, base64, hashlib
src = pathlib.Path(sys.argv[1]).read_text()
name, bdir = sys.argv[2], pathlib.Path(sys.argv[3])
# find the BUNDLES json literal in the eval source (possibly nested in a repr'd EVAL_SOURCE)
m = re.search(r"BUNDLES = json\.loads\((.+?)\)\n", src)
lit = eval(m.group(1))
bundles = json.loads(lit)
emb = bundles[name]
local = {p.relative_to(bdir).as_posix(): p.read_bytes() for p in bdir.rglob("*") if p.is_file()}
def dec(v):
    if isinstance(v, str):
        try: return base64.b64decode(v, validate=True)
        except Exception: return v.encode()
    return v
print(type(emb), list(emb)[:3] if isinstance(emb, dict) else '')
embb = {k: base64.b64decode(v) for k, v in emb.items()}
diff = sorted(set(embb) ^ set(local))
chg = sorted(k for k in set(embb) & set(local) if embb[k] != local[k])
print("files embedded", len(embb), "local", len(local), "only-one-side", diff, "changed", chg)
h = hashlib.sha256(b"".join(k.encode() + b"\0" + embb[k] for k in sorted(embb))).hexdigest()[:12]
print("embedded bundle hash", h)
