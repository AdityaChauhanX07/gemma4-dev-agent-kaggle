"""Print a notebook's markdown cells (and optionally code), truncated. Usage: python3 -I nbtext.py NB [--code] [--max N]"""
import json, sys
p = sys.argv[1]; code = "--code" in sys.argv
mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 6000
nb = json.load(open(p, encoding="utf-8"))
out = []
for c in nb.get("cells", []):
    src = "".join(c.get("source", []))
    if c.get("cell_type") == "markdown":
        out.append(src)
    elif code and c.get("cell_type") == "code":
        out.append("```\n" + src + "\n```")
t = "\n\n".join(out)
print(t[:mx] + ("\n...[truncated %d chars]" % (len(t) - mx) if len(t) > mx else ""))
