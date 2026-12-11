#!/usr/bin/env python3
"""VLLM-27 单元测试：钉死 Qwen4-35B-A3B config.json、HF 字节、NVFP4 KV 公式与 sim.txt 一致性。"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_checks  # noqa: E402
import commands  # noqa: E402
import deploy_planner as dp  # noqa: E402


class TestConfigAndCheckpoints(unittest.TestCase):
    def test_layer_geometry(self):
        self.assertEqual(dp.LAYERS, 40)
        self.assertEqual(dp.GDN_LAYERS + dp.FULL_ATTN, dp.LAYERS)
        self.assertEqual((dp.GDN_LAYERS, dp.FULL_ATTN), (30, 10))
        self.assertEqual((dp.Q_HEADS, dp.KV_HEADS, dp.HEAD_DIM), (16, 2, 256))
        self.assertEqual((dp.INDEXER_Q_HEADS, dp.INDEXER_KV_HEADS, dp.INDEXER_HEAD_DIM), (4, 1, 128))
        self.assertEqual((dp.INDEXER_COMPRESS_RATIO, dp.INDEXER_BUDGET), (4, 2048))
        self.assertEqual((dp.NUM_EXPERTS, dp.ACTIVE_EXPERTS), (256, 8))
        self.assertEqual(dp.MAX_POS, 1_048_576)

    def test_checkpoint_split_sums(self):
        for k, c in dp.CKPT.items():
            self.assertEqual(c["gpu_bytes"] + c["ngram_bytes"], c["total_bytes"], k)

    def test_recipe_weight_numbers_match_hf_headers(self):
        # vLLM recipe 写 GPU 常驻 72.7 GB (BF16) / 39.7 GB (FP8)，n-gram 41 GB / 20.5 GB
        self.assertAlmostEqual(dp.CKPT["bf16"]["gpu_bytes"] / 1e9, 72.7, places=1)
        self.assertAlmostEqual(dp.CKPT["fp8"]["gpu_bytes"] / 1e9, 39.7, places=1)
        self.assertAlmostEqual(dp.CKPT["bf16"]["ngram_bytes"] / 1e9, 41.0, places=1)
        self.assertAlmostEqual(dp.CKPT["fp8"]["ngram_bytes"] / 1e9, 20.5, places=1)


class TestKVAndState(unittest.TestCase):
    def test_nvfp4_full_dim_and_ratio(self):
        self.assertEqual(dp.nvfp4_kv_cache_full_dim(256), 144)
        self.assertAlmostEqual(512 / dp.nvfp4_kv_cache_full_dim(256), 3.556, places=3)

    def test_main_kv_bytes_per_token(self):
        self.assertEqual(dp.main_kv_bytes_per_token("bf16", 1), 20 * 1024)
        self.assertEqual(dp.main_kv_bytes_per_token("fp8", 1), 10 * 1024)
        self.assertEqual(dp.main_kv_bytes_per_token("nvfp4", 1), 5760)
        # TP2 切 2 个 KV 头；TP4 复制 1 头，不再减半
        self.assertEqual(dp.main_kv_bytes_per_token("nvfp4", 2), 2880)
        self.assertEqual(dp.main_kv_bytes_per_token("nvfp4", 4), 2880)

    def test_indexer_kv_bytes_per_token(self):
        self.assertEqual(dp.indexer_kv_bytes_per_token("fp8"), 320)
        self.assertEqual(dp.indexer_kv_bytes_per_token("bf16"), 640)

    def test_1m_single_req_under_6gib(self):
        tot_1m_gib = dp.total_kv_bytes_per_token("nvfp4", "fp8", 1) * dp.MAX_POS / dp.GiB
        self.assertAlmostEqual(tot_1m_gib, 5.9375, places=4)
        bf16_1m_gib = dp.total_kv_bytes_per_token("bf16", "bf16", 1) * dp.MAX_POS / dp.GiB
        self.assertAlmostEqual(bf16_1m_gib, 20.625, places=4)

    def test_gdn_and_ple_state(self):
        self.assertEqual(dp.GDN_CONV_DIM, 8192)
        self.assertEqual(dp.ple_short_conv_state_bytes(), 147_456)
        s_none = dp.seq_fixed_state_bytes(1, 0, "none") / dp.MiB
        s_align_k3 = dp.seq_fixed_state_bytes(1, 3, "align") / dp.MiB
        self.assertAlmostEqual(s_none, 61.55, places=2)
        self.assertGreater(s_align_k3, 300.0)


class TestMemoryAndFit(unittest.TestCase):
    def test_h100_fits_fp8_not_bf16(self):
        self.assertTrue(dp.mem_ledger("h100", "fp8")["fits"])
        self.assertFalse(dp.mem_ledger("h100", "bf16")["fits"])

    def test_h200_fits_both_with_1m(self):
        r_fp8 = dp.mem_ledger("h200", "fp8")
        r_bf16 = dp.mem_ledger("h200", "bf16")
        self.assertGreater(r_fp8["conc_1m"], 10.0)
        self.assertGreater(r_bf16["conc_1m"], 5.0)

    def test_rtx5090_cannot_fit_fp8_can_fit_nvfp4(self):
        self.assertFalse(dp.mem_ledger("rtx5090", "fp8")["fits"])
        self.assertTrue(dp.mem_ledger("rtx5090", "nvfp4", seqs=4, spec=0)["fits"])

    def test_dgxspark_auto_gmu_075(self):
        r = dp.mem_ledger("dgxspark", "fp8")
        self.assertEqual(r["gmu"], 0.75)
        self.assertTrue(r["fits"])

    def test_text_only_reduces_weights_by_visual(self):
        w_full = dp.gpu_weights_gib("fp8", text_only=False)
        w_text = dp.gpu_weights_gib("fp8", text_only=True)
        self.assertAlmostEqual(w_full - w_text, dp.VISUAL_GIB, places=4)


class TestCommandsAndChecks(unittest.TestCase):
    def test_vllm_command_flags(self):
        cmd = commands.command("h200-fp8", engine="vllm", mtp=3)
        self.assertIn("--kv-cache-dtype", cmd)
        self.assertIn("nvfp4", cmd)
        self.assertIn("--attention-config.indexer_kv_dtype", cmd)
        self.assertIn("qwen4", cmd)
        self.assertIn("index_share_for_mtp_iteration", " ".join(cmd))

    def test_sglang_command_flags(self):
        cmd = commands.command("h200-fp8", engine="sglang", mtp=3)
        self.assertIn("--qsa-indexer-dtype", cmd)
        self.assertIn("NEXTN", cmd)

    def test_bench_checks_smoke_and_mtp(self):
        self.assertTrue(bench_checks.check_smoke({"choices": [{"message": {"content": "323"}}]}, "arithmetic"))
        self.assertTrue(bench_checks.check_smoke(
            {"choices": [{"message": {"tool_calls": [{"function": {"name": "get_weather", "arguments": '{"city":"北京"}'}}]}}]},
            "tool",
        ))
        m1 = 'vllm:spec_decode_num_accepted_tokens_total{m="q"} 100\nvllm:spec_decode_num_draft_tokens_total{m="q"} 200\n'
        m2 = 'vllm:spec_decode_num_accepted_tokens_total{m="q"} 400\nvllm:spec_decode_num_draft_tokens_total{m="q"} 600\n'
        res = bench_checks.acceptance(m1, m2)
        self.assertAlmostEqual(res["acceptance"], 0.75, places=6)

    def test_sim_txt_matches_scenario_all(self):
        sim_path = HERE / "results" / "sim.txt"
        self.assertTrue(sim_path.exists(), "缺少 results/sim.txt")
        buf = io.StringIO()
        with redirect_stdout(buf):
            dp.main(["--scenario", "all"])
        self.assertEqual(buf.getvalue(), sim_path.read_text())


if __name__ == "__main__":
    unittest.main()
