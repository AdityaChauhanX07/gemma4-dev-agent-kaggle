import json, sys
p = sys.argv[1]
nb = json.load(open(p))
maxout = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
for i, c in enumerate(nb.get("cells", [])):
    src = "".join(c.get("source", []))
    print(f"\n######## [{i}] {c['cell_type'].upper()}")
    print(src)
    if c["cell_type"] == "code":
        outs = c.get("outputs", [])
        buf = []
        for o in outs:
            if "text" in o: buf.append("".join(o["text"]))
            elif "data" in o and "text/plain" in o["data"]: buf.append("".join(o["data"]["text/plain"]))
        t = "\n".join(buf)
        if t.strip():
            print("---- OUTPUT ----")
            print(t[:maxout] + ("\n...[truncated]" if len(t) > maxout else ""))
