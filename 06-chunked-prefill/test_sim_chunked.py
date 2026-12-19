"""Unit tests for 06-chunked-prefill/sim_chunked.py."""
import argparse
import contextlib
import io
import itertools
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import sim_chunked as sc

DIR = Path(__file__).resolve().parent


def make_args(**overrides):
    defaults = {
        "scenario": "long",
        "mode": "vllm",
        "budget": 8192,
        "threshold": 0,
        "max_num_seqs": 1024,
        "max_model_len": 40960,
        "max_prefill_tokens": 16384,
        "rate": 4.0,
        "duration": 10.0,
        "long_at": 500.0,
        "n": 40,
        "bs": 64,
        "sync": False,
        "sweep": False,
        "seed": 0,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestCostModelAndHelpers(unittest.TestCase):
    def test_gpu_and_cpu_models(self):
        g_dec = sc.gpu_ms([(1, 512)])
        g_longer_ctx = sc.gpu_ms([(1, 16384)])
        g_chunk = sc.gpu_ms([(4096, 0)])
        self.assertGreater(g_dec, sc.GPU_FIXED_MS)
        self.assertGreater(g_longer_ctx, g_dec)
        self.assertGreater(g_chunk, g_dec)

        self.assertAlmostEqual(sc.cpu_ms(0), sc.CPU_BASE_MS)
        self.assertGreater(sc.cpu_ms(64), sc.cpu_ms(8))
        self.assertAlmostEqual(sc.cpu_ms(100), sc.CPU_BASE_MS + 100 * sc.CPU_PER_REQ_MS)

    def test_pct_and_fmt(self):
        self.assertEqual(sc.pct([], 0.5), 0.0)
        self.assertEqual(sc.pct([10, 20, 30, 40], 0.5), 30)
        self.assertLessEqual(sc.pct([1, 2, 3, 4, 5], 0.5), sc.pct([1, 2, 3, 4, 5], 0.99))
        self.assertTrue(sc.fmt(42.5).endswith("ms"))
        self.assertTrue(sc.fmt(1500.0).endswith("s"))


class TestChunkedPrefillInvariants(unittest.TestCase):
    def test_token_conservation_across_all_four_modes(self):
        for mode in ("vllm", "vllm-nochunk", "sglang", "sglang-mixed"):
            a = make_args(scenario="burst", n=25, budget=2048, seed=3)
            res = sc.run(a, mode, verbose=True)
            reqs = res["reqs"]
            self.assertEqual(res["n"], 25)
            expected_forward = sum(r.prompt + r.out - 1 for r in reqs)
            trace_tokens = sum(step[3] for step in res["trace"])
            self.assertEqual(trace_tokens, expected_forward, f"mode={mode}")

            for r in reqs:
                self.assertEqual(r.gen, r.out)
                self.assertEqual(len(r.emits), r.out)
                self.assertEqual(r.computed, r.prompt + r.out - 1)
                self.assertGreater(r.emits[0], r.arrival)
                self.assertTrue(all(x < y for x, y in itertools.pairwise(r.emits)))

            if mode == "vllm":
                self.assertLessEqual(res["max_tokens_step"], a.budget)
            self.assertGreater(res["out_tps"], 0.0)
            self.assertGreater(res["gpu_util"], 0.0)

    def test_chunk_size_tradeoff_itl_vs_ttft(self):
        r512 = sc.run(make_args(scenario="long", budget=512, long_at=500.0), "vllm")
        r2048 = sc.run(make_args(scenario="long", budget=2048, long_at=500.0), "vllm")
        r8192 = sc.run(make_args(scenario="long", budget=8192, long_at=500.0), "vllm")
        r_nochunk = sc.run(make_args(scenario="long", budget=8192, long_at=500.0), "vllm-nochunk")

        # Smaller chunk size strictly shrinks decode ITL spike caused by the 32k prompt
        self.assertLess(r512["itlmax"], r2048["itlmax"])
        self.assertLess(r2048["itlmax"], r8192["itlmax"])
        self.assertLess(r8192["itlmax"], r_nochunk["itlmax"])

        # Conversely, larger chunk size lowers the 32k prompt's TTFT (fewer chunks & higher GEMM efficiency)
        ttft_512 = r512["reqs"][64].emits[0] - r512["reqs"][64].arrival
        ttft_8192 = r8192["reqs"][64].emits[0] - r8192["reqs"][64].arrival
        ttft_nochunk = r_nochunk["reqs"][64].emits[0] - r_nochunk["reqs"][64].arrival
        self.assertGreater(ttft_512, ttft_8192)
        self.assertGreater(ttft_8192, ttft_nochunk)

    def test_long_prefill_threshold_and_sglang_mixed_reduce_itl_spike(self):
        r_base = sc.run(make_args(scenario="long", budget=8192, threshold=0, long_at=500.0), "vllm")
        r_thr = sc.run(make_args(scenario="long", budget=8192, threshold=1024, long_at=500.0), "vllm")
        self.assertLess(r_thr["itlmax"], r_base["itlmax"])

        r_sgl = sc.run(make_args(scenario="long", budget=4096, long_at=500.0), "sglang")
        r_mix = sc.run(make_args(scenario="long", budget=4096, long_at=500.0), "sglang-mixed")
        self.assertLess(r_mix["itlmax"], r_sgl["itlmax"])

    def test_async_overlap_beats_sync_on_same_schedule(self):
        r_sync = sc.run(make_args(scenario="burst", n=25, budget=2048, sync=True, seed=1), "vllm")
        r_async = sc.run(make_args(scenario="burst", n=25, budget=2048, sync=False, seed=1), "vllm")
        self.assertEqual(r_sync["steps"], r_async["steps"])
        self.assertLess(r_async["makespan"], r_sync["makespan"])
        self.assertGreater(r_async["out_tps"], r_sync["out_tps"])


class TestCLI(unittest.TestCase):
    def _run_main(self, *args):
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["sim_chunked.py", *args]), contextlib.redirect_stdout(buf):
            sc.main()
        return buf.getvalue()

    def test_cli_scenarios_exit_zero(self):
        self.assertIn("[sglang-mixed]", self._run_main("--scenario", "long", "--mode", "sglang-mixed", "--budget", "4096", "--long-at", "500"))
        self.assertIn("[vllm", self._run_main("--scenario", "burst", "--n", "20", "--budget", "2048"))
        self.assertIn("同步", self._run_main("--scenario", "mixed", "--duration", "5", "--rate", "3", "--sync"))

        for args, expected in (
            (["--scenario", "cpu"], "异步提速"),
            (["--scenario", "long", "--budget", "2048", "--long-at", "500"], "32k prompt"),
        ):
            res = subprocess.run(
                [sys.executable, str(DIR / "sim_chunked.py"), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(expected, res.stdout)


if __name__ == "__main__":
    unittest.main()
