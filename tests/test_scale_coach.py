"""scale_coach: the toolkit coach's wall-clock threshold follows the run's time_scale (and is untouched at 1.0)."""
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g4a import eval_runner as R  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    f = pathlib.Path(d) / "b1" / "skills" / "toolkit" / "scripts" / "coach_cfg.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"no_edit_s": 180, "no_edit_calls": 20}))
    R.scale_coach({"b1": pathlib.Path(d) / "b1"}, 1.0)
    assert json.loads(f.read_text())["no_edit_s"] == 180
    R.scale_coach({"b1": pathlib.Path(d) / "b1"}, 1.45)
    c = json.loads(f.read_text())
    assert c == {"no_edit_s": 261, "no_edit_calls": 20}, c
    R.scale_coach({"nocoach": pathlib.Path(d) / "missing"}, 2.0)   # bundles without the toolkit are fine
print("scale_coach OK")
