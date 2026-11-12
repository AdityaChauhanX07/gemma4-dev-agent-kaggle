"""Local test of the eval-runner vLLM freeze watchdog against a fake HTTP server that can be made to hang."""
import http.server
import json
import pathlib
import sys
import tempfile
import threading
import time
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "g4a"))
import eval_runner as er  # noqa: E402

STATE = {"hang": False, "starts": 0}


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"data": [{"id": "fake-model"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if STATE["hang"]:
            time.sleep(5)
        self._send({"choices": [{"message": {"content": "OK"}}]})


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 18777), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()

tmp = pathlib.Path(tempfile.mkdtemp())
(tmp / "vllm_logs").mkdir()
er.OUT = tmp
log0 = tmp / "vllm_logs" / "vllm_0.log"
log0.write_text("INFO Engine 000: Avg prompt throughput: 0.0 tokens/s, Running: 0 reqs, Waiting: 3 reqs, "
                "GPU KV cache usage: 97.1%, Prefix cache hit rate: 0.0%\n")


class FakeServer:
    config = types.SimpleNamespace(host="127.0.0.1", port=18777)
    log_path = str(log0)

    def stop(self, timeout=10):
        pass

    def start(self):
        STATE["starts"] += 1
        STATE["hang"] = False
        pathlib.Path(self.log_path).write_text("restarted\n")


er._sh = lambda cmd: "stub"          # no nvidia-smi locally
_real_sleep = time.sleep
er.time.sleep = lambda s: None if s >= 10 else _real_sleep(s)  # skip the 15 s GPU-release wait
dog = er.Watchdog(FakeServer(), interval=0.3, timeout=1.0, fails=2)
dog.start()
_real_sleep(1.5)
assert not er.HANGS and STATE["starts"] == 0, "false positive while healthy"
STATE["hang"] = True
t = time.time()
while not er.HANGS and time.time() - t < 20:
    _real_sleep(0.2)
dog.stop_evt.set()
assert er.HANGS, "freeze not detected"
assert STATE["starts"] == 1 and er.SERVER_READY.is_set()
h = er.HANGS[0]
assert h["start"] <= h["detected"] <= h["restarted"]
assert er.hang_overlap(h["start"] - 5, h["start"] + 0.1) and not er.hang_overlap(h["restarted"] + 1, h["restarted"] + 9)
assert (tmp / "hangs.json").exists() and (tmp / "vllm_logs" / "vllm_1.log").exists()
assert "running=0 waiting=3 kv=97.1%" in er._last_stats(str(log0))
print("watchdog test OK", h)
