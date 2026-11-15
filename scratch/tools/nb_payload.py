"""Extract the base64 xz tar PAYLOAD from a notebook code cell into OUT (data filter). Usage: nb_payload.py NB CELL OUT"""
import base64, io, json, re, sys, tarfile
nb, cell, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
src = "".join(json.load(open(nb, encoding="utf-8"))["cells"][cell]["source"])
payload = re.search(r'PAYLOAD = "([^"]+)"', src).group(1)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload)), mode="r:xz") as tf:
    tf.extractall(out, filter="data")
