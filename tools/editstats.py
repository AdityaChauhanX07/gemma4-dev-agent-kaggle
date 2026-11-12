"""Malformed edit_file statistics per bundle: python3 tools/editstats.py RUN_DIR [RUN_DIR ...]"""
import glob
import json
import os
import sys

for run in sys.argv[1:]:
    for b in sorted(os.listdir(os.path.join(run, "traces"))):
        n = bad = esc = tasks = tasks_bad_only = tasks_any_bad = 0
        for f in glob.glob(os.path.join(run, "traces", b, "*.json")):
            d = json.load(open(f))
            good_t = bad_t = 0
            for s in d["steps"]:
                for tc in s.get("tool_calls") or []:
                    if tc["function_name"] != "edit_file":
                        continue
                    a = tc.get("arguments") or {}
                    n += 1
                    ok = "old_string" in a and "new_string" in a and set(a) <= {"filepath", "old_string", "new_string", "allow_multiple"}
                    if not ok:
                        bad += 1
                        bad_t += 1
                    else:
                        good_t += 1
                        if "\\n" in a["new_string"] and "\n" not in a["new_string"]:
                            esc += 1
            if good_t or bad_t:
                tasks += 1
                tasks_any_bad += bad_t > 0
                tasks_bad_only += bad_t > 0 and good_t == 0
        print(f"{os.path.basename(run):22s} {b:12s} edit calls={n:4d} malformed={bad:4d} ({bad / max(1, n):5.1%}) "
              f"escaped-newline-only={esc:3d} | tasks with edits={tasks:2d} any-malformed={tasks_any_bad:2d} only-malformed={tasks_bad_only:2d}")
