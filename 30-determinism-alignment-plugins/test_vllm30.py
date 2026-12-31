#!/usr/bin/env python3
"""Unit tests for VLLM-30 simulator (sim_vllm_align_plugin.py)."""

import math
import unittest

from sim_vllm_align_plugin import (
    BenchPoint,
    CustomOpRegistration,
    PluginEntry,
    StreamSpan,
    VllmPluginLoader,
    dbo_decode_delta_pct,
    dcp_global_lse_merge,
    extract_pareto_frontier,
    quantization_two_stage_split,
    simulate_split_kv_drift,
    teacher_forcing_binary_locate,
    trace_interval_union,
    validate_oot_op_for_compile,
)


class TestVllm30(unittest.TestCase):
    def test_split_kv_drift_tiny_nonzero(self) -> None:
        r = simulate_split_kv_drift(2048, 1, 16)
        self.assertLess(r["abs_drift"], 1e-12)

    def test_binary_locate_36_layers(self) -> None:
        errs = [0.001] * 23 + [0.025] * 13
        idx, probes = teacher_forcing_binary_locate(errs, tol=0.01)
        self.assertEqual(idx, 23)
        self.assertLessEqual(probes, 6)

    def test_quantization_two_stage_split(self) -> None:
        fp = [11.0, 10.5, 7.0, 4.0]
        qref = [10.97, 10.52, 6.99, 4.01]
        buggy = [10.40, 10.80, 6.80, 4.30]
        s = quantization_two_stage_split(fp, qref, buggy)
        self.assertLess(s["scheme_rel_l2"], 0.005)
        self.assertGreater(s["impl_rel_l2"], 0.03)

    def test_pareto_drops_dominated(self) -> None:
        pts = [
            BenchPoint(16, 1400.0, 25.0, 0.99, 2.7),
            BenchPoint(32, 2300.0, 38.0, 0.96, 4.4),
            BenchPoint(48, 2200.0, 58.0, 0.58, 2.5),
            BenchPoint(64, 2400.0, 79.0, 0.31, 1.4),
        ]
        pf = extract_pareto_frontier(pts)
        self.assertEqual([p.concurrency for p in pf], [16, 32, 64])

    def test_trace_interval_union_conserves_window(self) -> None:
        spans = [
            StreamSpan("a", "compute", 0.0, 50.0),
            StreamSpan("b", "comm", 10.0, 60.0),
            StreamSpan("c", "kv_dma", 20.0, 55.0),
            StreamSpan("d", "compute", 70.0, 100.0),
        ]
        tr = trace_interval_union(spans)
        self.assertGreater(tr["raw_sum_us"], tr["window_us"])
        self.assertLessEqual(tr["union_us"], tr["window_us"])
        self.assertAlmostEqual(tr["union_us"], 90.0)

    def test_dbo_inflection(self) -> None:
        self.assertLess(dbo_decode_delta_pct(32), -20.0)
        self.assertGreater(dbo_decode_delta_pct(256), 20.0)

    def test_dcp_global_lse_merge_exact(self) -> None:
        q = [0.3, -0.2, 0.8, 0.1]
        ks = [[math.sin(i * 0.4 + j) for j in range(4)] for i in range(48)]
        vs = [[math.cos(i * 0.2 - j) for j in range(4)] for i in range(48)]
        _, err = dcp_global_lse_merge(q, ks, vs, dcp_size=4)
        self.assertLess(err, 1e-14)

    def test_plugin_loader_priority_and_gating(self) -> None:
        loader = VllmPluginLoader(
            entries=[
                PluginEntry("vllm.platform_plugins", "cuda", "cuda:P", lambda: "cuda", priority=10, requires_hw="cuda"),
                PluginEntry("vllm.platform_plugins", "npu", "npu:P", lambda: "npu", priority=50, requires_hw="npu"),
                PluginEntry("vllm.general_plugins", "p1", "p1:r", lambda: "p1"),
                PluginEntry("vllm.general_plugins", "p2", "p2:r", lambda: "p2"),
            ],
            detected_hw={"cuda"},
        )
        self.assertEqual(loader.load_platform(), "cuda")
        self.assertEqual(loader.load_general_plugins("p1"), ["p1"])
        self.assertNotIn("npu:P", loader.imported)
        self.assertNotIn("p2:r", loader.imported)

    def test_oot_compile_validator(self) -> None:
        bad = CustomOpRegistration("oot::op", False, False)
        self.assertEqual(len(validate_oot_op_for_compile(bad)), 2)
        good = CustomOpRegistration("oot::op", True, True)
        self.assertEqual(validate_oot_op_for_compile(good), [])


if __name__ == "__main__":
    unittest.main()
