"""Local test of g4a/wedge_test.py against a fake vLLM HTTP server that freezes on very long prompts."""
import http.server
import json
import pathlib
import sys
import tempfile
import threading
import time
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
ns: dict = {"__name__": "wedge_local"}
exec(compile((ROOT / "g4a" / "eval_runner.py").read_text() + "\n" + (ROOT / "g4a" / "wedge_test.py").read_text(),
             "eval.py", "exec"), ns)

STATE = {"frozen": False, "restarts": 0}


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"data": [{"id": "fake"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._send({"count": int(len(body["prompt"].split()) * 2.0)})
        n = sum(int(len(m["content"].split()) * 2.0) for m in body["messages"])
        if n > 25000:
            STATE["frozen"] = True
        if STATE["frozen"]:
            time.sleep(3)
            return self._send({"error": "timeout"}, 504)
        self._send({"choices": [{"message": {"content": "fine"}}], "usage": {"prompt_tokens": n, "completion_tokens": 5}})


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 18778), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
tmp = pathlib.Path(tempfile.mkdtemp())
(tmp / "vllm_logs").mkdir()
ns["OUT"] = tmp
ns["REQ_TIMEOUT"] = 2


class FakeServer:
    config = types.SimpleNamespace(host="127.0.0.1", port=18778)
    log_path = str(tmp / "vllm_logs" / "vllm_0.log")

    def stop(self, timeout=10):
        pass


def fake_restart(self):
    STATE["frozen"] = False
    STATE["restarts"] += 1
    self.restarts += 1


ns["Watchdog"].restart = fake_restart
ns["install_harness"] = lambda: None
ns["start_server"] = lambda model, dirs: (FakeServer(), None, None)
ns["RUN_CONFIG"] = {"model": "fake", "max_hours": 1}
ns["WEDGE_TESTS"] = [t for t in ns["WEDGE_TESTS"] if t[0] in ("single_4k", "single_28k", "conc2_12k", "pk_like_3x", "conc4_mixed_think")]
ns["wedge_main"]()
res = json.loads((tmp / "wedge.json").read_text())
for r in res:
    print(r["test"], r["all_ok"], r["frozen"])
assert [r["test"] for r in res] == ["single_4k", "single_28k", "conc2_12k", "conc4_mixed_think", "pk_like_3x"]
assert res[0]["all_ok"] and res[1]["frozen"] and res[2]["all_ok"] and STATE["restarts"] == 1
assert all(len(conv) == 9 for conv in res[4]["results"]), "pk_like conversations should complete 9 turns"
print("wedge test OK")
