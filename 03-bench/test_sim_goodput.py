"""Unit tests for 03-bench/sim_goodput.py."""
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import sim_goodput as sg

DIR = Path(__file__).resolve().parent


class TestMetricsAndHelpers(unittest.TestCase):
    def test_pct_linear_interpolation(self):
        self.assertEqual(sg.pct([], 50), 0.0)
        self.assertEqual(sg.pct([42.0], 99), 42.0)
        self.assertAlmostEqual(sg.pct([10.0, 20.0, 30.0, 40.0], 0), 10.0)
        self.assertAlmostEqual(sg.pct([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        self.assertAlmostEqual(sg.pct([10.0, 20.0, 30.0, 40.0], 25), 17.5)
        self.assertAlmostEqual(sg.pct([10.0, 20.0, 30.0, 40.0], 100), 40.0)

    def test_metrics_formulas_and_goodput_invariants(self):
        outs = [
            # Multi-token request: tpot = (0.30 - 0.10) / 4 = 0.05 s = 50 ms
            {"ok": True, "ttft": 0.10, "itl": [0.04, 0.05, 0.05, 0.06], "latency": 0.30, "output_len": 5, "prompt_len": 100},
            # Single-token request: excluded from tpots stats, counted as 0 in goodput all_tpots
            {"ok": True, "ttft": 0.20, "itl": [], "latency": 0.20, "output_len": 1, "prompt_len": 50},
            # Failed request: excluded from completed but counts in len(outs) for slo_attain
            {"ok": False, "ttft": 0.0, "itl": [], "latency": 0.0, "output_len": 0, "prompt_len": 20},
        ]
        loose = sg.metrics(outs, dur=2.0, slo={"ttft": 500, "tpot": 100})
        tight = sg.metrics(outs, dur=2.0, slo={"ttft": 150, "tpot": 100})

        self.assertEqual(loose["completed"], 2)
        self.assertAlmostEqual(loose["req_s"], 1.0)
        self.assertAlmostEqual(loose["out_tok_s"], 3.0)
        self.assertAlmostEqual(loose["total_tok_s"], (150 + 6) / 2.0)
        self.assertAlmostEqual(loose["mean_ttft"], 150.0)
        self.assertAlmostEqual(loose["mean_tpot"], 50.0)
        self.assertAlmostEqual(loose["mean_itl"], 50.0)
        self.assertAlmostEqual(loose["goodput"], 1.0)
        self.assertAlmostEqual(loose["slo_attain"], 2 / 3)

        # Tightening SLO reduces goodput and keeps goodput <= req_s
        self.assertLessEqual(tight["goodput"], loose["goodput"])
        self.assertLessEqual(tight["goodput"], tight["req_s"])
        self.assertAlmostEqual(tight["goodput"], 0.5)
        self.assertAlmostEqual(tight["slo_attain"], 1 / 3)

    def test_load_json_roundtrip(self):
        payload = {
            "duration": 4.0,
            "input_lens": [128, 256],
            "output_lens": [4, 2],
            "ttfts": [0.1, 0.2],
            "itls": [[0.02, 0.02, 0.02], [0.05]],
            "latencies": [0.16, 0.25],
            "errors": ["", "timeout"],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(payload, tmp)
            path = tmp.name
        try:
            outs, dur = sg.load_json(path)
            self.assertEqual(dur, 4.0)
            self.assertEqual(len(outs), 2)
            self.assertTrue(outs[0]["ok"])
            self.assertFalse(outs[1]["ok"])
            m = sg.metrics(outs, dur, slo={"ttft": 200, "tpot": 50})
            self.assertEqual(m["completed"], 1)
            self.assertAlmostEqual(m["goodput"], 0.25)
        finally:
            os.unlink(path)

    def test_engine_step_time_and_arrivals(self):
        eng = sg.Engine()
        t_small = eng.step_time(prefill_tokens=0, decode_seqs=1, ctx_tokens=1024)
        t_more_ctx = eng.step_time(prefill_tokens=0, decode_seqs=1, ctx_tokens=65536)
        t_prefill = eng.step_time(prefill_tokens=4096, decode_seqs=1, ctx_tokens=65536)
        self.assertGreater(t_small, eng.ovh)
        self.assertGreater(t_more_ctx, t_small)
        self.assertGreater(t_prefill, t_more_ctx)

        self.assertEqual(sg.arrivals(5, math.inf, 1.0, seed=0), [0.0] * 5)
        uniform = sg.arrivals(5, 10.0, math.inf, seed=0)
        self.assertEqual(len(uniform), 5)
        self.assertEqual(uniform[0], 0.0)
        self.assertTrue(all(a <= b for a, b in itertools.pairwise(uniform)))
        self.assertAlmostEqual(uniform[-1], 0.4, places=6)

        gamma_a = sg.arrivals(20, 8.0, 0.5, seed=7)
        gamma_b = sg.arrivals(20, 8.0, 0.5, seed=7)
        self.assertEqual(gamma_a, gamma_b)
        self.assertTrue(all(a <= b for a, b in itertools.pairwise(gamma_a)))


class TestSimulationInvariants(unittest.TestCase):
    def test_request_timing_and_kv_conservation(self):
        eng = sg.Engine(budget=4096)
        initial_blocks = eng.free_blocks
        outs, dur, stats = sg.simulate(n=40, isl=512, osl=24, rate=10.0, seed=1, eng=eng)

        self.assertEqual(len(outs), 40)
        self.assertGreater(dur, 0.0)
        self.assertGreater(stats["steps"], 0)
        self.assertEqual(eng.free_blocks, initial_blocks)

        for o in outs:
            self.assertTrue(o["ok"])
            self.assertEqual(o["output_len"], 24)
            self.assertEqual(len(o["itl"]), 23)
            self.assertGreater(o["ttft"], 0.0)
            self.assertTrue(all(gap > 0.0 for gap in o["itl"]))
            self.assertAlmostEqual(o["ttft"] + sum(o["itl"]), o["latency"], places=9)
            tt = sg.token_times(o)
            self.assertEqual(len(tt), 24)
            self.assertAlmostEqual(tt[0], o["start"] + o["ttft"], places=9)
            self.assertAlmostEqual(tt[-1], o["start"] + o["latency"], places=9)

    def test_monotonicity_under_load(self):
        slo = {"ttft": 250.0, "tpot": 30.0}
        low_outs, low_dur, _ = sg.simulate(n=60, isl=512, osl=32, rate=2.0, seed=0)
        high_outs, high_dur, _ = sg.simulate(n=60, isl=512, osl=32, rate=60.0, seed=0)
        low_m = sg.metrics(low_outs, low_dur, slo)
        high_m = sg.metrics(high_outs, high_dur, slo)

        self.assertGreater(high_m["p99_ttft"], low_m["p99_ttft"])
        self.assertGreater(high_m["mean_e2el"], low_m["mean_e2el"])
        self.assertLessEqual(high_m["slo_attain"], low_m["slo_attain"])
        self.assertLessEqual(high_m["goodput"], high_m["req_s"])

    def test_concurrency_cap_and_steady_window(self):
        outs, _, _ = sg.simulate(n=50, isl=256, osl=24, rate=math.inf, max_concurrency=8, seed=0)
        lo, hi, thr, peak = sg.steady_window(outs, 0.9)
        self.assertLess(lo, hi)
        self.assertLessEqual(peak, 8)
        self.assertEqual(thr, max(1, math.ceil(peak * 0.9)))
        self.assertTrue(any(o["client_queue"] > 0.0 for o in outs))

    def test_force_long_exposes_itl_vs_tpot_gap(self):
        outs, dur, _ = sg.simulate(n=48, isl=512, osl=32, rate=12.0, force_long=(15, 32768), seed=0)
        victim = max(outs, key=lambda o: max(o["itl"]))
        tpot = (victim["latency"] - victim["ttft"]) / (victim["output_len"] - 1)
        self.assertGreater(max(victim["itl"]), tpot * 1.5)
        m = sg.metrics(outs, dur, slo={"ttft": 1000, "tpot": 40})
        self.assertGreater(m["p99_itl"], m["mean_tpot"])

    def test_tight_kv_triggers_preemption_and_conserves_blocks(self):
        # 2560 tokens = 160 blocks; step 1 admits 10 prompts of 256 tokens (all 160 blocks),
        # so decode growth immediately forces preemption.
        eng = sg.Engine(budget=4096, kv_tokens=2560, block=16)
        initial_blocks = eng.free_blocks
        outs, _, stats = sg.simulate(n=16, isl=256, osl=64, rate=math.inf, max_concurrency=16, seed=0, eng=eng)
        self.assertGreater(stats["preempt"], 0)
        self.assertEqual(len(outs), 16)
        self.assertEqual(eng.free_blocks, initial_blocks)


class TestCLI(unittest.TestCase):
    def _run_cli(self, *args):
        res = subprocess.run(
            [sys.executable, str(DIR / "sim_goodput.py"), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        return res.stdout

    def test_cli_modes_exit_zero(self):
        out_itl = self._run_cli("--demo-itl", "--isl", "512", "--osl", "24")
        self.assertIn("TPOT", out_itl)
        self.assertIn("ITL", out_itl)

        out_steady = self._run_cli("--steady", "8", "--n", "32", "--isl", "256", "--osl", "16")
        self.assertIn("稳态窗口", out_steady)

        out_sweep = self._run_cli("--n", "16", "--isl", "256", "--osl", "16")
        self.assertIn("goodput", out_sweep)
        self.assertIn("SLO", out_sweep)

        payload = {
            "duration": 2.0,
            "input_lens": [128],
            "output_lens": [4],
            "ttfts": [0.1],
            "itls": [[0.02, 0.02, 0.02]],
            "latencies": [0.16],
            "errors": [""],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(payload, tmp)
            tmp_path = tmp.name
        try:
            out_json = self._run_cli("--from-json", tmp_path, "--goodput", "ttft:500", "tpot:50")
            self.assertIn("goodput", out_json)
        finally:
            os.unlink(tmp_path)


if __name__ == "__main__":
    unittest.main()
