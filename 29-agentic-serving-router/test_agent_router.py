"""Unit tests for 29-agentic-serving-router/sim_agent_router.py."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim_agent_router import (
    InstanceKVCache,
    build_agent_workload,
    build_hotspot_fanout_workload,
    calc_tool_pause_breakeven,
    simulate_cluster_routing,
    simulate_slo_scheduling,
)


class TestToolPauseBreakeven(unittest.TestCase):
    def test_short_pause_prefers_keep_hbm(self) -> None:
        r = calc_tool_pause_breakeven(16384)
        self.assertEqual(r.best_at_1_5s, "keep_hbm")
        self.assertGreater(r.keep_vs_offload_s, 1.5)

    def test_medium_pause_prefers_host_offload(self) -> None:
        r = calc_tool_pause_breakeven(16384)
        self.assertEqual(r.best_at_5s, "offload_host")
        self.assertLess(r.pcie_reload_ms, r.recompute_ms)

    def test_long_pause_without_offload_prefers_recompute(self) -> None:
        r = calc_tool_pause_breakeven(16384)
        self.assertEqual(r.best_at_15s_no_offload, "recompute")
        self.assertLess(r.keep_vs_recompute_s, 15.0)

    def test_quadratic_attention_raises_keep_vs_recompute_breakeven(self) -> None:
        r_short = calc_tool_pause_breakeven(4096)
        r_long = calc_tool_pause_breakeven(65536)
        self.assertGreater(r_long.keep_vs_recompute_s, r_short.keep_vs_recompute_s)
        # Keep-vs-offload breakeven is length-invariant because KV size cancels out.
        self.assertAlmostEqual(r_long.keep_vs_offload_s, r_short.keep_vs_offload_s, places=5)

    def test_rejects_non_positive_context(self) -> None:
        with self.assertRaises(ValueError):
            calc_tool_pause_breakeven(0)


class TestInstanceKVCache(unittest.TestCase):
    def test_chained_prefix_match_stops_at_first_miss(self) -> None:
        cache = InstanceKVCache(0, capacity_blocks=10)
        cache.touch_and_insert(("b0", "b1", "b2", "b3"))
        # b0 and b1 match, b2_alt misses -> must NOT count b3 even though b3 is in cache.
        self.assertEqual(cache.prefix_match_blocks(("b0", "b1", "b2_alt", "b3")), 2)

    def test_lru_eviction_counts_correctly(self) -> None:
        cache = InstanceKVCache(0, capacity_blocks=4)
        cache.touch_and_insert(("a", "b", "c", "d"))
        self.assertEqual(cache.total_evictions, 0)
        # Touch a, b so c, d become oldest
        hits = cache.touch_and_insert(("a", "b", "e", "f"))
        self.assertEqual(hits, 2)
        self.assertEqual(cache.total_evictions, 2)
        self.assertEqual(cache.prefix_match_blocks(("a", "b")), 2)
        self.assertEqual(cache.prefix_match_blocks(("c",)), 0)

    def test_active_queue_depth_expires_completed_requests(self) -> None:
        cache = InstanceKVCache(0, capacity_blocks=16)
        cache.inflight_finish_times = [100.0, 250.0, 400.0]
        self.assertEqual(cache.active_queue_depth(50.0), 3)
        self.assertEqual(cache.active_queue_depth(250.0), 1)
        self.assertEqual(cache.active_queue_depth(500.0), 0)


class TestClusterRoutingAndHotspots(unittest.TestCase):
    def test_agent_workload_has_high_io_ratio_and_expected_size(self) -> None:
        reqs = build_agent_workload(num_sessions=60, turns_per_session=6)
        self.assertEqual(len(reqs), 360)
        total_in = sum(r.input_tokens for r in reqs)
        total_out = sum(r.output_tokens for r in reqs)
        self.assertGreater(total_in / total_out, 15.0)

    def test_composite_epp_beats_round_robin_on_hit_rate_and_ttft(self) -> None:
        reqs = build_agent_workload(num_sessions=60, turns_per_session=6)
        rr = simulate_cluster_routing(reqs, "round_robin")
        epp = simulate_cluster_routing(reqs, "composite_epp")
        self.assertGreater(epp.prefix_hit_rate, rr.prefix_hit_rate + 0.30)
        self.assertLess(epp.ttft_p50_ms, rr.ttft_p50_ms * 0.5)
        self.assertLess(epp.ttft_p99_ms, rr.ttft_p99_ms * 0.6)
        self.assertEqual(epp.total_evictions, 0)

    def test_composite_epp_beats_least_loaded_on_hit_rate_and_p99(self) -> None:
        reqs = build_agent_workload(num_sessions=60, turns_per_session=6)
        ll = simulate_cluster_routing(reqs, "least_loaded")
        epp = simulate_cluster_routing(reqs, "composite_epp")
        self.assertGreater(epp.prefix_hit_rate, ll.prefix_hit_rate + 0.30)
        self.assertLess(epp.ttft_p99_ms, ll.ttft_p99_ms)

    def test_prefix_only_suffers_severe_hotspot_collapse(self) -> None:
        reqs = build_agent_workload(num_sessions=60, turns_per_session=6)
        po = simulate_cluster_routing(reqs, "prefix_only")
        epp = simulate_cluster_routing(reqs, "composite_epp")
        self.assertGreater(po.max_load_ratio, 4.0)
        self.assertGreater(po.ttft_p99_ms, epp.ttft_p99_ms * 10.0)

    def test_hotspot_fanout_prefix_only_piles_all_branches_on_one_instance(self) -> None:
        reqs = build_hotspot_fanout_workload(fanout_branches=24)
        po = simulate_cluster_routing(reqs, "prefix_only")
        epp = simulate_cluster_routing(reqs, "composite_epp", hotspot_queue_cap=2)
        self.assertAlmostEqual(po.max_load_ratio, 8.0, places=2)
        self.assertLess(epp.max_load_ratio, 2.0)
        self.assertLess(epp.ttft_p99_ms, po.ttft_p99_ms * 0.30)

    def test_unknown_policy_raises_value_error(self) -> None:
        reqs = build_agent_workload(num_sessions=2, turns_per_session=2)
        with self.assertRaises(ValueError):
            simulate_cluster_routing(reqs, "nonexistent")


class TestSLOSchedulingAndCLI(unittest.TestCase):
    def test_priority_aging_lifts_interactive_slo_without_starving_batch(self) -> None:
        fifo = simulate_slo_scheduling(False)
        prio = simulate_slo_scheduling(True)
        self.assertGreater(prio.interactive_slo_pass_pct, fifo.interactive_slo_pass_pct + 40.0)
        self.assertLess(prio.interactive_p99_ms, fifo.interactive_p99_ms * 0.5)
        # Anti-starvation bound: batch max wait stays bounded under 3 seconds.
        self.assertLess(prio.batch_max_wait_ms, 3000.0)

    def test_cli_runs_all_scenarios_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "sim_agent_router.py"), "--scenario", "all"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)
        self.assertIn("composite_epp", proc.stdout)


if __name__ == "__main__":
    unittest.main()
