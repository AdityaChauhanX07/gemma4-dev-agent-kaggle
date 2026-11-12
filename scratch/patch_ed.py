import pathlib
p = pathlib.Path("agent_src/skills/toolkit/scripts/ed.py")
s = p.read_text()
old = """            hits, mode, delta = find(new_lines, search)
            if mode == "empty":
                die(f"block {k}: SEARCH is empty")"""
new = """            hits, mode, delta = find(new_lines, search)
            if not hits and search and all(PREFIX.match(x) for x in search if x.strip()):
                search = [PREFIX.sub("", x, count=1) for x in search]   # pasted line-number prefixes
                if repl and all(PREFIX.match(x) for x in repl if x.strip()):
                    repl = [PREFIX.sub("", x, count=1) for x in repl]
                hits, mode, delta = find(new_lines, search)
                mode = mode if not hits else mode + ", line-number prefixes removed"
            if mode == "empty":
                die(f"block {k}: SEARCH is empty")"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """            if mode == "indent":
                repl = reindent(repl, delta)"""
new = """            if mode.startswith("indent"):
                repl = reindent(repl, delta)"""
assert s.count(old) == 1; s = s.replace(old, new)
old = """BLOCK = re.compile("""
new = """PREFIX = re.compile(r"^\\s*\\d+(?:  |\\| ?|\\t)")
BLOCK = re.compile("""
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s)
print("ok")
