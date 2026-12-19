"""Unit tests for 05-scheduler/sim_scheduler.py."""
import argparse
import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import sim_scheduler as ss

DIR = Path(__file__).resolve().parent


def make_args(**overrides):
    defaults = {
        "scenario": "unified",
        "engine": "vllm",
        "compare": False,
        "num_blocks": None,
        "budget": None,
        "max_num_seqs": None,
        "max_model_len": 40960,
        "threshold": 0,
        "policy": "fcfs",
        "reserve_full_isl": True,
        "chunked": True,
        "watermark": 0.0,
        "async_sched": False,
        "lookahead": 0,
        "n": 600,
        "max_tokens": 2048,
        "seed": 0,
        "max_prefill_tokens": 16384,
        "conservativeness": 1.0,
        "show": 12,
        "max_show": 60,
    }
    defaults.update(overrides)
    a = argparse.Namespace(**defaults)
    ss.apply_scenario_defaults(a)
    return a


class TestHelpersAndBudget(unittest.TestCase):
    def test_cdiv_and_step_ms(self):
        self.assertEqual(ss.cdiv(0, 16), 0)
        self.assertEqual(ss.cdiv(1, 16), 1)
        self.assertEqual(ss.cdiv(16, 16), 1)
        self.assertEqual(ss.cdiv(17, 16), 2)

        t0 = ss.step_ms(1, 100)
        t1 = ss.step_ms(1, 100_000)
        t2 = ss.step_ms(8192, 100_000)
        self.assertGreater(t0, ss.FIXED_MS)
        self.assertGreater(t1, t0)
        self.assertGreater(t2, t1)

    def test_vllm_token_budget_and_block_conservation(self):
        a = make_args(scenario="unified", budget=1024, num_blocks=1024)
        reqs = ss.workload(a)
        sched_eng = ss.VllmScheduler(a)
        pending = [r for r in reqs if r.arrival > 0]
        sched_eng.waiting = [r for r in reqs if r.arrival == 0]

        total_scheduled = 0
        while not (all(r.status == "FINISHED" for r in reqs) and not pending):
            sched_eng.step += 1
            for r in [x for x in pending if x.arrival <= sched_eng.step - 1]:
                sched_eng.waiting.append(r)
                pending.remove(r)
            sched, _ = sched_eng.schedule()
            step_tokens = sum(sched.values())
            self.assertLessEqual(step_tokens, a.budget)
            self.assertLessEqual(len(sched_eng.running), a.max_num_seqs)
            self.assertGreaterEqual(sched_eng.free, 0)
            self.assertEqual(
                sched_eng.free + sum(r.blocks for r in sched_eng.running),
                a.num_blocks,
            )
            total_scheduled += step_tokens
            sched_eng.update(sched)

        self.assertEqual(sched_eng.free, a.num_blocks)
        self.assertEqual(sched_eng.preempt_total, 0)
        # Final EOS token is sampled and never fed back into forward
        expected_forward = sum(r.prompt + r.real_out - 1 for r in reqs)
        self.assertEqual(total_scheduled, expected_forward)

    def test_long_prefill_threshold_and_full_isl_reservation(self):
        a = make_args(scenario="unified", budget=4096, threshold=512, num_blocks=2048)
        s = ss.VllmScheduler(a)
        r0 = ss.Req(0, 3000, 10, 10)
        r1 = ss.Req(1, 3000, 10, 10)
        s.waiting = [r0, r1]
        sched, _ = s.schedule()
        # With >1 eligible request, each request is capped at threshold=512
        self.assertEqual(sched[0], 512)
        self.assertEqual(sched[1], 512)

        # Single eligible request ignores threshold and uses up to budget
        s_single = ss.VllmScheduler(a)
        s_single.waiting = [ss.Req(0, 3000, 10, 10)]
        sched_single, _ = s_single.schedule()
        self.assertEqual(sched_single[0], 3000)

        # full_must_fit rejects a prompt larger than free blocks even if chunk fits
        a_tight = make_args(scenario="unified", num_blocks=10, budget=64)  # 160 tokens KV
        s_tight = ss.VllmScheduler(a_tight)
        big = ss.Req(0, 320, 10, 10)  # needs 20 blocks
        self.assertFalse(s_tight.allocate(big, 64, full_must_fit=True))
        self.assertTrue(s_tight.allocate(big, 64, full_must_fit=False))
        self.assertEqual(big.blocks, 4)

    def test_watermark_applies_only_to_waiting_when_running_exists(self):
        a = make_args(scenario="unified", num_blocks=10, watermark=0.3)  # watermark = 3 blocks
        s = ss.VllmScheduler(a)
        w = ss.Req(0, 128, 10, 10)  # 8 blocks -> leaves 2 < 3
        self.assertFalse(s.allocate(w, 128, has_scheduled=True))
        self.assertTrue(s.allocate(w, 128, has_scheduled=False))
        s.release(w)
        r = ss.Req(1, 128, 10, 10)
        r.status = "RUNNING"
        self.assertTrue(s.allocate(r, 128, has_scheduled=True))


class TestPreemptionAndComparison(unittest.TestCase):
    def test_tight_kv_triggers_preemption_and_blocks_admission_same_step(self):
        a = make_args(scenario="preempt", policy="fcfs")
        res = ss.run(a, "vllm", verbose=False)
        self.assertGreater(res["preempt"], 0)
        self.assertGreater(res["recomputed"], 0)
        self.assertGreater(res["tokens"], res["useful"] - 8)
        self.assertGreater(res["out_tps"], 0.0)

        # Direct check: preemption in a step suppresses admitting from waiting
        a_step = make_args(scenario="preempt", num_blocks=8, budget=256)
        s = ss.VllmScheduler(a_step)
        r0 = ss.Req(0, 64, 50, 50)
        r1 = ss.Req(1, 64, 50, 50)
        r2 = ss.Req(2, 16, 10, 10)
        r0.status = r1.status = "RUNNING"
        r0.computed = r1.computed = 64
        r0.out = r1.out = 1
        r0.blocks = r1.blocks = 4
        s.free = 0
        s.running = [r0, r1]
        s.waiting = [r2]
        sched, ev = s.schedule()
        self.assertTrue(any("抢占" in e for e in ev))
        self.assertNotIn(2, sched)
        self.assertIn(r2, s.waiting)

    def test_priority_preemption_and_async_mode(self):
        # High-priority (0) request must survive while low-priority (5) is preempted
        a = make_args(scenario="preempt", num_blocks=8, budget=256, policy="priority")
        s = ss.VllmScheduler(a)
        lo = ss.Req(0, 64, 50, 50, arrival=0, priority=5)
        hi = ss.Req(1, 64, 50, 50, arrival=1, priority=0)
        lo.status = hi.status = "RUNNING"
        lo.computed = hi.computed = 64
        lo.out = hi.out = 1
        lo.blocks = hi.blocks = 4
        s.free = 0
        s.running = [lo, hi]
        sched, _ = s.schedule()
        self.assertEqual(lo.status, "PREEMPTED")
        self.assertEqual(hi.status, "RUNNING")
        self.assertIn(hi.id, sched)

        a_async = make_args(scenario="preempt", async_sched=True)
        res_async = ss.run(a_async, "vllm", verbose=False)
        self.assertGreater(res_async["preempt"], 0)
        self.assertGreater(res_async["steps"], 0)

    def test_sglang_invariants_and_vllm_comparison(self):
        # Tight KV comparison on preempt scenario
        a_preempt = make_args(scenario="preempt")
        r_vllm = ss.run(a_preempt, "vllm", verbose=False)
        r_sgl = ss.run(a_preempt, "sglang", verbose=False)
        self.assertGreater(r_vllm["preempt"], 0)
        self.assertLessEqual(r_sgl["preempt"], r_vllm["preempt"])
        self.assertGreater(r_sgl["out_tps"], 0.0)
        self.assertLessEqual(r_sgl["ttft_p50"], r_sgl["ttft_p99"])

        # Scaled h100 comparison: both engines finish all requests and keep valid metrics
        a_h100 = make_args(scenario="h100", n=30, num_blocks=2000, budget=4096, max_tokens=512, seed=42)
        h_vllm = ss.run(a_h100, "vllm", verbose=False)
        h_sgl = ss.run(a_h100, "sglang", verbose=False)
        self.assertEqual(h_vllm["useful"], h_sgl["useful"])
        self.assertGreater(h_vllm["out_tps"], 0.0)
        self.assertGreater(h_sgl["out_tps"], 0.0)
        self.assertLessEqual(h_vllm["ttft_p50"], h_vllm["ttft_p99"])
        self.assertLessEqual(h_sgl["ttft_p50"], h_sgl["ttft_p99"])

        # SGLang token pool conservation check
        a_uni = make_args(scenario="unified", num_blocks=1024, budget=1024)
        reqs = ss.workload(a_uni)
        sg = ss.SglangScheduler(a_uni)
        sg.waiting = list(reqs)
        while not all(r.status == "FINISHED" for r in reqs):
            sg.step += 1
            sched, _ = sg.schedule()
            held = sum(r.blocks for r in reqs)
            self.assertEqual(sg.free + held, sg.cap)
            sg.update(sched)
        self.assertEqual(sg.free, sg.cap)


class TestCLI(unittest.TestCase):
    def _run_main(self, *args):
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["sim_scheduler.py", *args]), contextlib.redirect_stdout(buf):
            ss.main()
        return buf.getvalue()

    def test_cli_scenarios_exit_zero(self):
        self.assertIn("抢占", self._run_main("--scenario", "preempt"))
        self.assertIn("policy priority", self._run_main("--scenario", "preempt", "--policy", "priority"))
        self.assertIn("async True", self._run_main("--scenario", "preempt", "--async"))
        out_h100 = self._run_main("--scenario", "h100", "--n", "20", "--num-blocks", "2000", "--compare")
        self.assertIn("[SGLang]", out_h100)

        for args, expected in (
            ([], "[vLLM]"),
            (["--scenario", "preempt", "--compare"], "[SGLang]"),
        ):
            res = subprocess.run(
                [sys.executable, str(DIR / "sim_scheduler.py"), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(expected, res.stdout)


if __name__ == "__main__":
    unittest.main()
