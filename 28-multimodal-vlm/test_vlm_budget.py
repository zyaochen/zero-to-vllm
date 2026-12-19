"""Unit tests for 28-multimodal-vlm/sim_vlm_budget.py."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim_vlm_budget import (
    PROFILES,
    EncoderCacheLRU,
    calc_image_tokens,
    calc_memory_ledger,
    calc_video_tokens,
    hash_mm_content,
    simulate_pipeline,
    smart_resize,
)


class TestVLMTokenAndResize(unittest.TestCase):
    def test_smart_resize_aligns_to_factor(self) -> None:
        h, w = smart_resize(1000, 1000, factor=28)
        self.assertEqual(h % 28, 0)
        self.assertEqual(w % 28, 0)
        self.assertLessEqual(h * w, 1280 * 28 * 28)

    def test_smart_resize_upscales_small_image_above_min_pixels(self) -> None:
        min_px = 256 * 28 * 28
        h, w = smart_resize(100, 100, factor=28, min_pixels=min_px)
        self.assertEqual(h % 28, 0)
        self.assertEqual(w % 28, 0)
        self.assertGreaterEqual(h * w, min_px)

    def test_smart_resize_downscales_4k_below_max_pixels(self) -> None:
        max_px = 1280 * 28 * 28
        h, w = smart_resize(2160, 3840, factor=28, max_pixels=max_px)
        self.assertLessEqual(h * w, max_px)
        self.assertGreater(w, h)

    def test_smart_resize_rejects_invalid_dims_and_extreme_aspect(self) -> None:
        with self.assertRaises(ValueError):
            smart_resize(0, 512)
        with self.assertRaises(ValueError):
            smart_resize(10, 5000, max_aspect_ratio=200.0)

    def test_calc_image_tokens_raw_patches_are_4x_merged_tokens(self) -> None:
        prof = PROFILES["qwen3-vl-32b"]
        res = calc_image_tokens(1024, 1024, prof)
        self.assertEqual(res.raw_patches, res.visual_tokens * (prof.merge_size**2))
        self.assertEqual(res.total_mm_tokens, res.visual_tokens + 2)
        self.assertEqual(res.visual_tokens, 1225)

    def test_qwen4_vl_uses_patch16_merge2_factor32(self) -> None:
        prof = PROFILES["qwen4-vl-35b"]
        self.assertEqual(prof.factor, 32)
        res = calc_image_tokens(3508, 2480, prof)
        self.assertEqual(res.resized_h % 32, 0)
        self.assertEqual(res.resized_w % 32, 0)
        self.assertEqual(res.visual_tokens, 4028)

    def test_calc_video_tokens_temporal_merge_halves_frame_tokens(self) -> None:
        prof = PROFILES["qwen3-vl-32b"]
        vid = calc_video_tokens(120.0, 1.0, 448, 448, prof, max_frame_pixels=256 * 28 * 28)
        self.assertEqual(vid.sampled_frames, 120)
        self.assertEqual(vid.temporal_grids, 60)
        self.assertEqual(vid.visual_tokens, 60 * 256)

    def test_calc_video_tokens_respects_max_frames_cap(self) -> None:
        prof = PROFILES["qwen3-vl-32b"]
        vid = calc_video_tokens(600.0, 2.0, 448, 448, prof, max_frames=64)
        self.assertEqual(vid.sampled_frames, 64)
        self.assertEqual(vid.temporal_grids, 32)


class TestVLMMemoryAndHasher(unittest.TestCase):
    def test_content_hasher_ignores_url_and_depends_only_on_bytes(self) -> None:
        payload = b"pixel_buffer_rgba_v1"
        h1 = hash_mm_content(payload, modality="image")
        h2 = hash_mm_content(payload, modality="image")
        h3 = hash_mm_content(b"pixel_buffer_rgba_v2", modality="image")
        h_vid = hash_mm_content(payload, modality="video")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertNotEqual(h1, h_vid)

    def test_encoder_cache_lru_evicts_oldest_not_recently_used(self) -> None:
        cache = EncoderCacheLRU(capacity_tokens=3000)
        self.assertTrue(cache.insert("img_a", 1200))
        self.assertTrue(cache.insert("img_b", 1200))
        # Touch img_a so img_b becomes LRU
        self.assertTrue(cache.lookup("img_a"))
        self.assertTrue(cache.insert("img_c", 1200))
        self.assertEqual(cache.evictions, 1)
        self.assertTrue(cache.lookup("img_a"))
        self.assertFalse(cache.lookup("img_b"))
        self.assertTrue(cache.lookup("img_c"))

    def test_encoder_cache_zero_capacity_never_caches(self) -> None:
        cache = EncoderCacheLRU(capacity_tokens=0)
        self.assertFalse(cache.insert("img_a", 100))
        self.assertFalse(cache.lookup("img_a"))
        self.assertEqual(cache.hit_rate, 0.0)

    def test_memory_ledger_flash_attention_drastically_below_eager(self) -> None:
        prof = PROFILES["qwen3-vl-32b-hd"]
        img = calc_image_tokens(3508, 2480, prof)
        lg = calc_memory_ledger(
            "doc_ocr",
            prof,
            concurrency=16,
            text_tokens_per_req=256,
            visual_tokens_per_req=img.visual_tokens * 2,
            raw_patches_per_req=img.raw_patches * 2,
        )
        self.assertLess(lg.vit_flash_act_mib * 50.0, lg.vit_eager_act_mib)
        self.assertGreater(lg.text_only_underestimate_ratio, 30.0)

    def test_memory_ledger_tp_weights_vs_data_mode(self) -> None:
        prof = PROFILES["qwen3-vl-32b"]
        lg_w = calc_memory_ledger(
            "tp_w",
            prof,
            concurrency=8,
            text_tokens_per_req=512,
            visual_tokens_per_req=2450,
            raw_patches_per_req=9800,
            tp_size=4,
            mm_encoder_tp_mode="weights",
        )
        lg_d = calc_memory_ledger(
            "tp_d",
            prof,
            concurrency=8,
            text_tokens_per_req=512,
            visual_tokens_per_req=2450,
            raw_patches_per_req=9800,
            tp_size=4,
            mm_encoder_tp_mode="data",
        )
        # In data mode, patches per rank drops 4x -> eager O(P^2) drops 16x vs 4x in weights mode.
        self.assertLess(lg_d.vit_eager_act_mib, lg_w.vit_eager_act_mib)
        self.assertAlmostEqual(lg_w.llm_kv_total_mib, lg_d.llm_kv_total_mib, places=3)

    def test_qwen4_nvfp4_kv_dramatically_smaller_than_qwen3_bf16(self) -> None:
        p3 = PROFILES["qwen3-vl-32b-hd"]
        p4 = PROFILES["qwen4-vl-35b"]
        lg3 = calc_memory_ledger(
            "q3", p3, concurrency=16, text_tokens_per_req=256, visual_tokens_per_req=8056, raw_patches_per_req=32224
        )
        lg4 = calc_memory_ledger(
            "q4", p4, concurrency=16, text_tokens_per_req=256, visual_tokens_per_req=8056, raw_patches_per_req=32224
        )
        self.assertLess(lg4.llm_kv_total_mib * 40.0, lg3.llm_kv_total_mib)


class TestVLMPipelineSimulation(unittest.TestCase):
    def test_encoder_cache_reduces_multi_img_qa_p99_ttft(self) -> None:
        prof = PROFILES["qwen3-vl-32b"]
        off = simulate_pipeline("multi_img_qa", prof, encoder_cache_tokens=0)
        on = simulate_pipeline("multi_img_qa", prof, encoder_cache_tokens=65536)
        self.assertEqual(off.encoder_hit_rate, 0.0)
        self.assertGreater(on.encoder_hit_rate, 0.5)
        self.assertLess(on.ttft_p99_ms, off.ttft_p99_ms * 0.5)

    def test_ec_disaggregation_reduces_long_video_ttft(self) -> None:
        prof = PROFILES["qwen3-vl-32b"]
        coloc = simulate_pipeline("long_video", prof, encoder_cache_tokens=65536, ec_disaggregated=False)
        ec = simulate_pipeline("long_video", prof, encoder_cache_tokens=65536, ec_disaggregated=True)
        self.assertLess(ec.ttft_p50_ms, coloc.ttft_p50_ms)
        self.assertLess(ec.ttft_p99_ms, coloc.ttft_p99_ms)

    def test_smaller_chunk_budget_triggers_more_boundary_deferrals(self) -> None:
        prof = PROFILES["qwen3-vl-32b"]
        small = simulate_pipeline("multi_img_qa", prof, max_num_batched_tokens=2048)
        large = simulate_pipeline("multi_img_qa", prof, max_num_batched_tokens=8192)
        self.assertGreater(small.boundary_deferrals, large.boundary_deferrals)

    def test_cli_runs_all_scenarios_cleanly(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT_DIR / "sim_vlm_budget.py"), "--scenario", "all"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("Scenario 1", proc.stdout)
        self.assertIn("Scenario 4", proc.stdout)
        self.assertIn("EC-Disagg", proc.stdout)


if __name__ == "__main__":
    unittest.main()
