import pathlib
S = pathlib.Path("agent_src/skills/toolkit/scripts")
c = (S / "_common.py").read_text()
COACH = '''

def coach() -> None:
    """In-band nudges: warn when the same helper command repeats, and when time/calls pass without any edit."""
    try:
        import json
        import subprocess
        import sys
        import time
        root = repo_root()
        st_path = root / ".g4a" / "state.json"
        st = json.loads(st_path.read_text()) if st_path.exists() else {}
        now = time.time()
        st.setdefault("t0", now)
        st["n"] = st.get("n", 0) + 1
        key = pathlib.Path(sys.argv[0]).name + " " + " ".join(sys.argv[1:])
        hist = st.get("hist", [])
        reps = hist.count(key)
        st["hist"] = (hist + [key])[-12:]
        if reps >= 2:
            print(f"[g4a] You have now run this exact command {reps + 1} times; its output will not change. "
                  "Use what you already learned and do something different.")
        r = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=20)
        edited = bool(r.stdout.strip())
        el = now - st["t0"]
        if (not edited and (st["n"] >= 10 or el >= 150) and st.get("warned", 0) < 3
                and st["n"] - st.get("warned_at", -99) >= 4):
            st["warned"] = st.get("warned", 0) + 1
            st["warned_at"] = st["n"]
            print(f"[g4a] {el:.0f}s and {st['n']} helper calls without any edit. Stop exploring: make your best-guess "
                  "fix now, then verify and refine it. An unedited repository always fails.")
        st_path.write_text(json.dumps(st))
    except Exception:  # noqa: BLE001
        pass
'''
assert "def coach" not in c
c = c.rstrip("\n") + "\n" + COACH
old = '''def claim_banner() -> None:
    """Inside a solver worktree, tell the solver when another solver already landed a verified fix."""
    try:'''
new = '''def claim_banner() -> None:
    """Inside a solver worktree, tell the solver when another solver already landed a verified fix."""
    coach()
    try:'''
assert c.count(old) == 1
c = c.replace(old, new)
(S / "_common.py").write_text(c)

# helpers that do not call claim_banner yet: outline.py, t.py
for name in ("outline.py", "t.py"):
    s = (S / name).read_text()
    if "claim_banner()" not in s:
        print(name, "has no claim_banner() call; imports:", [l for l in s.splitlines() if "import" in l][:6])
# install.py: reset state at install with t0 now
p = S / "install.py"
s = p.read_text()
old = 'excl = WS / ".git" / "info" / "exclude"'
new = '''import json as _json, time as _time  # noqa: E401
(DEST / "state.json").write_text(_json.dumps({"t0": _time.time(), "n": 0, "hist": []}))
excl = WS / ".git" / "info" / "exclude"'''
assert s.count(old) == 1
p.write_text(s.replace(old, new))
print("ok")
