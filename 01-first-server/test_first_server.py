"""Unit tests for 01-first-server: parse_startup_log.py and smoke_test.py."""
import contextlib
import http.server
import io
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import parse_startup_log as psl
import smoke_test as st

DIR = Path(__file__).resolve().parent


class TestParseStartupLog(unittest.TestCase):
    def test_sample_startup_log_fixture(self):
        sample = DIR / "sample_startup.log"
        self.assertTrue(sample.exists(), f"Missing fixture: {sample}")
        with sample.open(encoding="utf-8") as f:
            found, procs, first_ts, last_ts = psl.parse(f)
        s = psl.summarize(found, procs, first_ts, last_ts)

        self.assertEqual(s["version"], "0.32.0")
        self.assertEqual(s["model"], "Qwen/Qwen3-8B")
        self.assertEqual(s["arch"], "Qwen3ForCausalLM")
        self.assertEqual(s["processes"], {"APIServer": "12301", "EngineCore": "12388"})
        self.assertEqual(s["max_model_len"], 40960)
        self.assertEqual(s["max_num_batched_tokens"], 8192)
        self.assertEqual(s["attention_backend"], "FLASH_ATTN")
        self.assertEqual(s["model_runner"], "V2")
        self.assertAlmostEqual(s["weights_gib"], 15.27)
        self.assertAlmostEqual(s["model_load_s"], 11.284317)
        self.assertAlmostEqual(s["torch_compile_s"], 41.09)
        self.assertFalse(s["compile_cache_hit"])
        self.assertAlmostEqual(s["kv_avail_gib"], 54.84)
        self.assertEqual(s["kv_tokens"], 399312)
        self.assertAlmostEqual(s["max_concurrency"], 9.75)
        self.assertEqual(s["graph_capture_s"], 7)
        self.assertAlmostEqual(s["graph_gib"], 0.68)
        self.assertEqual(s["kv_cache_memory_hint"], 57994617159)
        self.assertAlmostEqual(s["init_engine_s"], 59.73)
        self.assertEqual(s["listen"], "http://0.0.0.0:8000")
        self.assertEqual(s["wall_s"], 90)
        self.assertEqual(s["errors"], [])
        self.assertEqual(s["warnings"], [])

    def test_synthetic_plain_version_cache_hit_and_v1_fallback(self):
        lines = [
            (
                "(APIServer pid=100) INFO 11-01 08:00:00 [startup.py:10] "
                "vLLM server version 0.33.1, serving model meta-llama/Llama-3-8B\r\n"
            ),
            (
                "(Worker_TP0 pid=201) INFO 11-01 08:00:05 [gpu_worker.py:50] "
                "Model Runner V2 is disabled, using the V1 model runner.\r\n"
            ),
            (
                "(Worker_TP0 pid=201) INFO 11-01 08:00:10 [backends.py:99] "
                "Directly load the compiled graph(s) for compile range (1, 4096) from the cache, took 1.25 s\r\n"
            ),
            (
                "(Worker_TP1 pid=202) INFO 11-01 08:00:11 [gpu_worker.py:775] "
                "Available KV cache memory: 40.50 GiB\r\n"
            ),
            (
                "(Worker_TP0 pid=201) INFO 11-01 08:00:12 [gpu_worker.py:775] "
                "Available KV cache memory: 99.99 GiB\r\n"
            ),
            (
                "(APIServer pid=100) INFO 11-01 08:01:00 [entry.py:139] "
                "Starting vLLM server on http://0.0.0.0:9000\r\n"
            ),
        ]
        s = psl.summarize(*psl.parse(lines))
        self.assertEqual(s["version"], "0.33.1")
        self.assertEqual(s["model"], "meta-llama/Llama-3-8B")
        self.assertEqual(s["model_runner"], "V1（回退）")
        self.assertTrue(s["compile_cache_hit"])
        # First match wins across multiple TP ranks
        self.assertAlmostEqual(s["kv_avail_gib"], 40.50)
        self.assertEqual(s["wall_s"], 60)
        self.assertEqual(s["listen"], "http://0.0.0.0:9000")
        self.assertIn("Worker_TP0", s["processes"])
        self.assertIn("Worker_TP1", s["processes"])

    def test_synthetic_error_and_warning_paths(self):
        lines = [
            (
                "(EngineCore pid=50) WARNING 11-01 09:00:00 [flashinfer.py:12] "
                "FlashInfer's precompiled kernels are missing\n"
            ),
            (
                "(EngineCore pid=50) ERROR 11-01 09:00:01 [utils.py:80] "
                "Free memory on device (10.5/80.0 GiB) on startup is less than desired GPU memory utilization "
                "(0.92, 73.6 GiB)\n"
            ),
            (
                "(EngineCore pid=50) ERROR 11-01 09:00:02 [kv_cache_planning.py:42] "
                "To serve at least one request with the model's max seq len (65536), "
                "(12.50 GiB KV cache is needed, which is larger than the available KV cache memory (8.00 GiB)\n"
            ),
            (
                "(EngineCore pid=50) ERROR 11-01 09:00:03 [kv_cache_planning.py:55] "
                "No available memory for the cache blocks\n"
            ),
            (
                "(APIServer pid=49) ERROR 11-01 09:10:03 [core_client.py:90] "
                "Timed out waiting for engine core processes to start\n"
            ),
        ]
        s = psl.summarize(*psl.parse(lines))
        self.assertEqual(
            s["errors"],
            ["err_no_mem", "err_max_len", "err_free_mem", "err_ready_timeout"],
        )
        self.assertEqual(s["warnings"], ["warn_flashinfer"])
        self.assertEqual(
            s["err_max_len"],
            {"max_model_len": 65536, "need_gib": 12.5, "avail_gib": 8.0},
        )
        self.assertEqual(s["wall_s"], 603)

    def test_cli_json_ledger_and_error_exit(self):
        script = str(DIR / "parse_startup_log.py")
        sample = str(DIR / "sample_startup.log")

        res_json = subprocess.run(
            [sys.executable, script, sample, "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        data = json.loads(res_json.stdout)
        self.assertEqual(data["version"], "0.32.0")
        self.assertEqual(data["kv_tokens"], 399312)

        buf_cmp = io.StringIO()
        argv_cmp = ["parse_startup_log.py", sample, "--model", "qwen3-8b", "--gpu", "h100-sxm"]
        with (
            mock.patch.object(sys, "argv", argv_cmp),
            contextlib.redirect_stdout(buf_cmp),
            self.assertRaises(SystemExit) as cm_ok,
        ):
            psl.main()
        self.assertEqual(cm_ok.exception.code, 0)
        self.assertIn("和账本对账", buf_cmp.getvalue())

        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tmp:
            tmp.write(
                "(EngineCore pid=1) ERROR 11-01 00:00:00 [kv.py:1] "
                "No available memory for the cache blocks\n"
            )
            tmp_path = tmp.name
        try:
            buf_err = io.StringIO()
            with (
                mock.patch.object(sys, "argv", ["parse_startup_log.py", tmp_path]),
                contextlib.redirect_stdout(buf_err),
                self.assertRaises(SystemExit) as cm_err,
            ):
                psl.main()
            self.assertEqual(cm_err.exception.code, 1)
            self.assertIn("err_no_mem", buf_err.getvalue())
        finally:
            os.unlink(tmp_path)


class _FastThreadingHTTPServer(http.server.ThreadingHTTPServer):
    """Avoid slow socket.getfqdn() lookups during loopback bind."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


class _MockVllmServer:
    """Local stdlib HTTP server implementing the endpoints checked by smoke_test.py."""

    def __init__(self, healthy=True):
        self.healthy = healthy
        self.seen_prompts = set()
        self.auth_headers = []
        state = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _send(self, code, body, content_type="application/json"):
                raw = body.encode("utf-8") if isinstance(body, str) else body
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                state.auth_headers.append(self.headers.get("Authorization"))
                if self.path == "/health":
                    self._send(200 if state.healthy else 503, "", "text/plain")
                elif self.path == "/version":
                    self._send(200, json.dumps({"version": "0.32.0"}))
                elif self.path == "/v1/models":
                    self._send(
                        200,
                        json.dumps({
                            "data": [{
                                "id": "qwen3-mock",
                                "max_model_len": 40960,
                                "root": "Qwen/Qwen3-8B",
                            }]
                        }),
                    )
                elif self.path == "/metrics":
                    metrics_text = (
                        'vllm:num_requests_running{model="qwen3-mock"} 0.0\n'
                        'vllm:num_requests_waiting{model="qwen3-mock"} 0.0\n'
                        'vllm:kv_cache_usage_perc{model="qwen3-mock"} 0.01\n'
                        'vllm:prefix_cache_queries_total{model="qwen3-mock"} 2.0\n'
                        'vllm:prefix_cache_hits_total{model="qwen3-mock"} 1.0\n'
                    )
                    self._send(200, metrics_text, "text/plain")
                else:
                    self._send(404, json.dumps({"error": "not found"}))

            def do_POST(self):
                state.auth_headers.append(self.headers.get("Authorization"))
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))

                if self.path == "/v1/chat/completions" and payload.get("stream"):
                    chunks = [
                        b": keepalive\n",
                        b"\n",
                        f"data: {json.dumps({'choices': [{'delta': {'content': '1 2 '}}]})}\n".encode(),
                        f"data: {json.dumps({'choices': [{'delta': {'content': '3 4'}}]})}\n".encode(),
                        f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': 4}})}\n".encode(),
                        b"data: [DONE]\n",
                    ]
                    body = b"".join(chunks)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/v1/chat/completions":
                    self._send(
                        200,
                        json.dumps({
                            "choices": [{
                                "finish_reason": "stop",
                                "message": {
                                    "reasoning": "KV cache stores past keys and values.",
                                    "content": "KV cache caches attention states.",
                                },
                            }],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 9},
                        }),
                    )
                elif self.path == "/v1/completions":
                    prompt = payload["prompt"]
                    cached = 128 if prompt in state.seen_prompts else 0
                    state.seen_prompts.add(prompt)
                    self._send(
                        200,
                        json.dumps({
                            "choices": [{"text": "40"}],
                            "usage": {
                                "prompt_tokens": 200,
                                "completion_tokens": 2,
                                "prompt_tokens_details": {"cached_tokens": cached},
                            },
                        }),
                    )
                else:
                    self._send(404, json.dumps({"error": "not found"}))

        self.httpd = _FastThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


class TestSmokeTest(unittest.TestCase):
    def test_client_headers_and_methods(self):
        c = st.Client("http://127.0.0.1:8000/", api_key="secret-token")
        self.assertEqual(c.base, "http://127.0.0.1:8000")
        req = c.req("POST", "/v1/chat/completions", {"a": 1})
        self.assertEqual(req.get_header("Authorization"), "Bearer secret-token")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        self.assertEqual(json.loads(req.data.decode()), {"a": 1})

        with _MockVllmServer() as srv:
            cli = st.Client(srv.base_url, api_key="k-123")
            code, ver = cli.get("/version")
            self.assertEqual(code, 200)
            self.assertEqual(ver, {"version": "0.32.0"})

            code_404, body_404 = cli.get("/does-not-exist")
            self.assertEqual(code_404, 404)
            self.assertIn("not found", body_404)

            events = list(cli.sse("/v1/chat/completions", {"stream": True}))
            self.assertEqual(len(events), 3)
            self.assertEqual(events[0][1]["choices"][0]["delta"]["content"], "1 2 ")
            self.assertEqual(events[2][1]["usage"]["completion_tokens"], 4)
            self.assertTrue(all(h == "Bearer k-123" for h in srv.auth_headers))

    def test_step_helper_success_and_failure(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            st.step("check-ok", lambda: "done")
        self.assertIn("check-ok", buf.getvalue())
        self.assertIn("done", buf.getvalue())

        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_err), self.assertRaises(SystemExit) as cm:
            st.step("check-fail", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("RuntimeError: boom", buf_err.getvalue())

    def test_cli_end_to_end_pass_and_unhealthy_fail(self):
        script = str(DIR / "smoke_test.py")
        env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
        with _MockVllmServer(healthy=True) as srv:
            res = subprocess.run(
                [sys.executable, script, "--base", srv.base_url, "--api-key", "sk-test"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertGreaterEqual(res.stdout.count("["), 6)
            self.assertIn("cached_tokens=128", res.stdout)
            self.assertIn("num_requests_running=0.0", res.stdout)
            self.assertTrue(all(h == "Bearer sk-test" for h in srv.auth_headers))

        with _MockVllmServer(healthy=False) as srv:
            buf_fail = io.StringIO()
            with (
                mock.patch.object(sys, "argv", ["smoke_test.py", "--base", srv.base_url]),
                contextlib.redirect_stdout(buf_fail),
                self.assertRaises(SystemExit) as cm_fail,
            ):
                st.main()
            self.assertEqual(cm_fail.exception.code, 1)
            self.assertIn("/health=503", buf_fail.getvalue())


if __name__ == "__main__":
    unittest.main()
