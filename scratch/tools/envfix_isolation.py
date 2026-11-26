"""Can a skill that writes into the agent sandbox's site-packages (envfix) be seen by the grader?

Uses the official swegemma SubprocessManager. Sandbox A plays the agent's Container A: envfix runs there.
Sandbox B is a fresh sandbox, as verify_task starts one (`eval_id = await sandbox_start(docker)`) for grading.

python3 -I scratch/tools/envfix_isolation.py   (with the project venv's python)

Result on 2026-11-26, both system_site_packages settings: A imports the stand-ins after ENVFIX_DONE
(they land in A's own venv/lib/python3.13/site-packages); B raises ModuleNotFoundError: inline_snapshot.
"""
from __future__ import annotations

import pathlib

from swegemma.sandbox.subprocess import SubprocessManager

ROOT = pathlib.Path(__file__).resolve().parents[2]
ENVFIX = ROOT / "agent_src" / "skills" / "envfix" / "scripts" / "envfix.py"
CHECK = 'python3 -c "import inline_snapshot, dirty_equals; print(inline_snapshot.__file__)"'


def main() -> None:
    for sys_site in (False, True):
        m = SubprocessManager(timeout_seconds=120, system_site_packages=sys_site)
        a = m.start()
        m._copy_to_sandbox(a, ENVFIX, "/tmp/envfix.py")
        pre = m.exec(a, CHECK)
        run = m.exec(a, "python3 /tmp/envfix.py")
        post = m.exec(a, CHECK)
        b = m.start()
        in_b = m.exec(b, CHECK)
        print(f"system_site_packages={sys_site}")
        print("  A before envfix: exit", pre.exit_code)
        print("  envfix in A    :", run.stdout.strip()[-160:])
        print("  A after envfix : exit", post.exit_code, post.stdout.strip())
        print("  fresh B        : exit", in_b.exit_code, (in_b.stderr or "").strip().splitlines()[-1:])
        m.stop(a)
        m.stop(b)


if __name__ == "__main__":
    main()
