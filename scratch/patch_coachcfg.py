import pathlib
S = pathlib.Path("agent_src/skills/toolkit/scripts")
c = (S / "_common.py").read_text()
old = '''        r = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=20)
        edited = bool(r.stdout.strip())
        el = now - st["t0"]
        if (not edited and (st["n"] >= 20 or el >= 210) and st.get("warned", 0) < 2'''
new = '''        r = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=20)
        edited = bool(r.stdout.strip())
        el = now - st["t0"]
        cfg_path = pathlib.Path(__file__).resolve().parent / "coach_cfg.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        lim_s, lim_n = float(cfg.get("no_edit_s", 210)), int(cfg.get("no_edit_calls", 20))
        if (not edited and (st["n"] >= lim_n or el >= lim_s) and st.get("warned", 0) < 2'''
assert c.count(old) == 1; (S / "_common.py").write_text(c.replace(old, new))
p = S / "install.py"
s = p.read_text()
old = 'for name in ("s.py", "def.py", "outline.py", "t.py", "rt.py", "chk.py", "ed.py", "pk.py", "py.py", "_common.py"):'
new = ('for name in ("s.py", "def.py", "outline.py", "t.py", "rt.py", "chk.py", "ed.py", "pk.py", "py.py", "_common.py",\n'
       '             "coach_cfg.json"):')
assert s.count(old) == 1; p.write_text(s.replace(old, new))
b = pathlib.Path("tools/build_bundles.py")
s = b.read_text()
# write coach_cfg.json into every bundle's toolkit copy, from the bundle's time cap
old = '''def validate(d: pathlib.Path) -> None:
    check_braces(d)'''
new = '''def write_coach_cfg(d: pathlib.Path, v: dict) -> None:
    """Toolkit nudge thresholds scaled to the bundle's time cap (no edit after half the session -> nudge)."""
    tk = d / "skills" / "toolkit" / "scripts"
    if tk.is_dir():
        cap_s = 60 * float(v["eval"]["max_time_minutes"])
        (tk / "coach_cfg.json").write_text(json.dumps({"no_edit_s": round(0.5 * cap_s), "no_edit_calls": 20}) + "\\n")


def validate(d: pathlib.Path) -> None:
    check_braces(d)'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''        d = build_pk(n, v) if v.get("kind") == "pk" else build(n, v)'''
new = '''        d = build_pk(n, v) if v.get("kind") == "pk" else build(n, v)
        write_coach_cfg(d, v)'''
assert s.count(old) == 1; s = s.replace(old, new)
if "\nimport json" not in s:
    s = s.replace("\nimport pathlib", "\nimport json\nimport pathlib", 1)
b.write_text(s)
print("ok")
