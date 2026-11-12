"""vLLM freeze characterization on the scorer stack (appended to eval_runner.py by tools/make_wedge_kernel.py).

Starts vLLM exactly like the scorer (start_server), then sends request patterns of increasing risk and records,
for each, whether the engine kept serving. A freeze (a request that does not finish in time AND a tiny probe that
also fails) is recorded and the server is restarted before the next test. Every prompt starts with a unique random
prefix, so prefills are cold (no prefix-cache hits) unless a test deliberately grows a conversation.
Output: /kaggle/working/wedge.json, vllm_logs/ (inside logs.tgz).
"""

WEDGE_TESTS = [
    # (name, kind, params)
    ("single_4k", "conc", {"lens": [4000], "max_tokens": 32}),
    ("single_8k", "conc", {"lens": [8000], "max_tokens": 32}),
    ("single_12k", "conc", {"lens": [12000], "max_tokens": 32}),
    ("single_16k", "conc", {"lens": [16000], "max_tokens": 32}),
    ("single_20k", "conc", {"lens": [20000], "max_tokens": 32}),
    ("single_24k", "conc", {"lens": [24000], "max_tokens": 32}),
    ("single_28k", "conc", {"lens": [28000], "max_tokens": 32}),
    ("single_30k", "conc", {"lens": [30500], "max_tokens": 32}),
    ("conc2_12k", "conc", {"lens": [12000] * 2, "max_tokens": 64}),
    ("conc3_12k", "conc", {"lens": [12000] * 3, "max_tokens": 64}),
    ("conc4_12k", "conc", {"lens": [12000] * 4, "max_tokens": 64}),
    ("conc2_20k", "conc", {"lens": [20000] * 2, "max_tokens": 64}),
    ("conc3_16k", "conc", {"lens": [16000] * 3, "max_tokens": 64}),
    ("conc4_16k", "conc", {"lens": [16000] * 4, "max_tokens": 64}),
    ("conc3_12k_decode", "conc", {"lens": [12000] * 3, "max_tokens": 1500}),
    ("conc4_mixed_think", "conc", {"lens": [13000, 9000, 6000, 12000], "max_tokens": 2500,
                                   "think": [4096, 1024, 0, 1024]}),
    ("pk_like_3x", "conv", {"n": 3, "start": 3000, "step": 1500, "turns": 9, "max_tokens": 300}),
    ("pk_like_4x", "conv", {"n": 4, "start": 4000, "step": 1500, "turns": 8, "max_tokens": 300}),
    ("conc4_20k", "conc", {"lens": [20000] * 4, "max_tokens": 64}),
    ("conc2_30k", "conc", {"lens": [30500] * 2, "max_tokens": 32}),
]
REQ_TIMEOUT = 300


def _words(seed: int, n: int) -> str:
    rnd = random.Random(seed)
    syl = ["ka", "lo", "mi", "ne", "ru", "ta", "vo", "si", "pe", "do", "ga", "fu", "zi", "ba", "he", "jo"]
    return " ".join("".join(rnd.choice(syl) for _ in range(rnd.randint(1, 3))) for _ in range(n))


class Wedge:
    def __init__(self, server):
        import requests
        self.rq = requests
        self.server = server
        self.base = f"http://{server.config.host}:{server.config.port}"
        self.model = self.rq.get(self.base + "/v1/models", timeout=30).json()["data"][0]["id"]
        self.ratio = self._calibrate()
        self.seed = 1000
        self.restarts = 0

    def _ntok(self, text: str) -> int:
        r = self.rq.post(self.base + "/tokenize", json={"model": self.model, "prompt": text}, timeout=60)
        return int(r.json()["count"])

    def _calibrate(self) -> float:
        t = _words(1, 3000)
        return self._ntok(t) / 3000.0   # tokens per word

    def text(self, n_tokens: int) -> str:
        self.seed += 1
        return f"[{self.seed}-{random.random():.12f}] " + _words(self.seed, int(n_tokens / self.ratio))

    def chat(self, messages, max_tokens: int, think: int = 0, timeout: float = REQ_TIMEOUT) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7,
                "chat_template_kwargs": {"enable_thinking": think > 0}}
        if think > 0:
            body["thinking_token_budget"] = think
        t = time.time()
        try:
            r = self.rq.post(self.base + "/v1/chat/completions", json=body, timeout=timeout)
            j = r.json()
            u = j.get("usage") or {}
            ok = r.status_code == 200
            return {"ok": ok, "status": r.status_code, "s": round(time.time() - t, 1), "in": u.get("prompt_tokens"),
                    "out": u.get("completion_tokens"), "text": ((j.get("choices") or [{}])[0].get("message") or {})
                    .get("content", "")[:200] if ok else str(j)[:300]}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "status": "EXC", "s": round(time.time() - t, 1), "err": str(e)[:200]}

    def probe(self) -> bool:
        return self.chat([{"role": "user", "content": "Say OK."}], 1, timeout=90)["ok"]

    def run_conc(self, p: dict) -> list:
        import concurrent.futures as cf
        thinks = p.get("think") or [0] * len(p["lens"])
        msgs = [[{"role": "system", "content": "You are a helpful assistant."},
                 {"role": "user", "content": self.text(n) + "\n\nReply with one short sentence about the text."}]
                for n in p["lens"]]
        with cf.ThreadPoolExecutor(len(msgs)) as ex:
            futs = [ex.submit(self.chat, m, p["max_tokens"], th) for m, th in zip(msgs, thinks)]
            return [f.result() for f in futs]

    def run_conv(self, p: dict) -> list:
        import concurrent.futures as cf

        def conv(i: int) -> list:
            msgs = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": self.text(p["start"]) + "\n\nComment briefly."}]
            out = []
            for _ in range(p["turns"]):
                r = self.chat(msgs, p["max_tokens"])
                out.append({k: r.get(k) for k in ("ok", "s", "in", "out", "status")})
                if not r["ok"]:
                    break
                msgs += [{"role": "assistant", "content": r.get("text") or "ok"},
                         {"role": "user", "content": self.text(p["step"]) + "\n\nComment briefly."}]
            return out

        with cf.ThreadPoolExecutor(p["n"]) as ex:
            return [f.result() for f in [ex.submit(conv, i) for i in range(p["n"])]]

    def restart(self) -> None:
        dog = Watchdog(self.server)
        dog.restarts = self.restarts
        dog.restart()
        self.restarts = dog.restarts
        self.model = self.rq.get(self.base + "/v1/models", timeout=60).json()["data"][0]["id"]


def wedge_main() -> None:
    install_harness()
    server, _registry, _manifest = start_server(RUN_CONFIG["model"], [])
    w = Wedge(server)
    log(f"tokens/word {w.ratio:.3f}")
    results = []
    for name, kind, p in WEDGE_TESTS:
        if time.time() - T0 > RUN_CONFIG.get("max_hours", 1.5) * 3600:
            log("time cap reached")
            break
        t = time.time()
        rs = w.run_conc(p) if kind == "conc" else w.run_conv(p)
        flat = rs if kind == "conc" else [x for conv in rs for x in conv]
        all_ok = all(x.get("ok") for x in flat)
        stats = _last_stats(server.log_path)
        frozen = False
        if not all_ok:
            frozen = not w.probe() and not w.probe()
        row = {"test": name, "kind": kind, "params": p, "all_ok": all_ok, "frozen": frozen, "wall_s": round(time.time() - t, 1),
               "stats_after": stats, "results": rs}
        results.append(row)
        log(f"{name:20s} ok={all_ok} frozen={frozen} wall={row['wall_s']}s {stats} "
            f"lat={[x.get('s') for x in flat][:12]} in={[x.get('in') for x in flat][:12]}")
        (OUT / "wedge.json").write_text(json.dumps(results, indent=1))
        if frozen:
            w.restart()
    try:
        server.log_path = ""
        server.stop()
    except Exception:  # noqa: BLE001
        pass
    import tarfile as _tf
    with _tf.open(OUT / "logs.tgz", "w:gz") as tf:
        for lg in glob.glob(str(OUT / "vllm_logs" / "*.log")):
            tf.add(lg, arcname="vllm_logs/" + pathlib.Path(lg).name)
    shutil.rmtree(OUT / "vllm_logs", ignore_errors=True)
    log("done")
