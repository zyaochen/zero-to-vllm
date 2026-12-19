#!/usr/bin/env python3
"""Offline CPU simulator for vLLM V1 multimodal VLM inference budgets.

Models four core engineering pieces of VLM serving without requiring a GPU:
1. Dynamic resolution (smart resize) image & video visual token calculation.
2. Three-part memory ledger: ViT activation peak + mm_cache + LLM KV cache.
3. Content-based MultiModalHasher + EncoderCacheManager LRU + Chunked Prefill
   atomic image boundary scheduling simulator.
4. Workload comparison across 4 representative VLM traffic profiles and
   colocated vs Encoder-Prefill disaggregated (EC) topologies.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class VLMProfile:
    """Architecture parameters for a multimodal LLM."""

    name: str
    patch_size: int
    merge_size: int
    temporal_patch_size: int
    min_pixels: int
    max_pixels: int
    vit_hidden: int
    vit_depth: int
    vit_heads: int
    vit_global_layers: int
    vit_window_patches: int
    llm_hidden: int
    llm_layers: int
    llm_kv_heads: int
    llm_head_dim: int
    kv_dtype_bytes: float
    embed_dtype_bytes: int = 2
    llm_prefill_tok_per_s: float = 14500.0  # Effective prefill throughput on 1x H100 (tok/s)
    llm_decode_step_ms: float = 20.0
    extra_kv_bytes_per_tok: float = 0.0  # e.g. QSA Indexer bytes/tok
    fixed_state_mib_per_seq: float = 0.0  # e.g. GDN fixed state

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size

    @property
    def kv_bytes_per_token(self) -> float:
        return (
            2.0
            * self.llm_layers
            * self.llm_kv_heads
            * self.llm_head_dim
            * self.kv_dtype_bytes
            + self.extra_kv_bytes_per_tok
        )

    @property
    def mm_embed_bytes_per_token(self) -> int:
        return self.llm_hidden * self.embed_dtype_bytes

    def vit_item_tflops(self, raw_patches: int) -> float:
        """First-principles ViT forward FLOPs (TFLOPs) for one multimodal item."""
        h = self.vit_hidden
        p = raw_patches
        # Linear projections per layer: QKV (6 P H^2) + Out (2 P H^2) + FFN 4x (16 P H^2) = 24 P H^2.
        linear_flops = self.vit_depth * 24.0 * p * h * h
        # Attention FLOPs: global full-attention layers + local window layers.
        local_layers = max(0, self.vit_depth - self.vit_global_layers)
        attn_global = self.vit_global_layers * 4.0 * p * p * h
        attn_local = local_layers * 4.0 * p * min(p, self.vit_window_patches) * h
        return (linear_flops + attn_global + attn_local) / 1e12


PROFILES: dict[str, VLMProfile] = {
    "qwen3-vl-32b": VLMProfile(
        name="Qwen3-VL-32B (BF16)",
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
        vit_hidden=1280,
        vit_depth=32,
        vit_heads=16,
        vit_global_layers=4,
        vit_window_patches=64,
        llm_hidden=5120,
        llm_layers=64,
        llm_kv_heads=8,
        llm_head_dim=128,
        kv_dtype_bytes=2.0,
        llm_prefill_tok_per_s=14500.0,
        llm_decode_step_ms=22.0,
    ),
    "qwen3-vl-32b-hd": VLMProfile(
        name="Qwen3-VL-32B HighRes (BF16)",
        patch_size=14,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=256 * 28 * 28,
        max_pixels=4096 * 28 * 28,
        vit_hidden=1280,
        vit_depth=32,
        vit_heads=16,
        vit_global_layers=4,
        vit_window_patches=64,
        llm_hidden=5120,
        llm_layers=64,
        llm_kv_heads=8,
        llm_head_dim=128,
        kv_dtype_bytes=2.0,
        llm_prefill_tok_per_s=14500.0,
        llm_decode_step_ms=22.0,
    ),
    "qwen4-vl-35b": VLMProfile(
        name="Qwen4-35B-A3B-VL (NVFP4 KV)",
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=256 * 32 * 32,
        max_pixels=4096 * 32 * 32,
        vit_hidden=1152,
        vit_depth=27,
        vit_heads=16,
        vit_global_layers=4,
        vit_window_patches=64,
        llm_hidden=2048,
        llm_layers=10,  # 10 QSA layers store KV; 30 GDN layers use fixed state
        llm_kv_heads=2,
        llm_head_dim=256,
        kv_dtype_bytes=144.0 / 256.0,  # 144 B/head for NVFP4 KV
        llm_prefill_tok_per_s=26000.0,
        llm_decode_step_ms=11.0,
        extra_kv_bytes_per_tok=320.0,  # 4:1 FP8 Indexer
        fixed_state_mib_per_seq=123.0,  # align mode without MTP
    ),
    "internvl-38b": VLMProfile(
        name="InternVL3-38B (FP8 KV)",
        patch_size=14,
        merge_size=2,
        temporal_patch_size=1,
        min_pixels=256 * 28 * 28,
        max_pixels=2048 * 28 * 28,
        vit_hidden=3200,
        vit_depth=45,
        vit_heads=25,
        vit_global_layers=45,
        vit_window_patches=256,
        llm_hidden=5120,
        llm_layers=64,
        llm_kv_heads=8,
        llm_head_dim=128,
        kv_dtype_bytes=1.0,
        llm_prefill_tok_per_s=16000.0,
        llm_decode_step_ms=19.0,
    ),
}


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 256 * 28 * 28,
    max_pixels: int = 1280 * 28 * 28,
    max_aspect_ratio: float = 200.0,
) -> tuple[int, int]:
    """Qwen-VL style dynamic resolution resize aligned to patch_size * merge_size."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got ({height}, {width})")
    if factor <= 0:
        raise ValueError(f"factor must be positive, got {factor}")
    if max(height, width) / min(height, width) > max_aspect_ratio:
        raise ValueError(
            f"aspect ratio exceeds {max_aspect_ratio}: ({height}, {width})"
        )

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor

    return h_bar, w_bar


@dataclass(frozen=True)
class ImageTokenResult:
    orig_h: int
    orig_w: int
    resized_h: int
    resized_w: int
    raw_patches: int
    visual_tokens: int
    total_mm_tokens: int  # visual_tokens + 2 vision boundary tokens


def calc_image_tokens(
    height: int,
    width: int,
    profile: VLMProfile,
    *,
    max_pixels_override: int | None = None,
) -> ImageTokenResult:
    """Compute raw ViT patches and merged LLM visual tokens for one image."""
    max_px = max_pixels_override if max_pixels_override is not None else profile.max_pixels
    rh, rw = smart_resize(
        height,
        width,
        factor=profile.factor,
        min_pixels=profile.min_pixels,
        max_pixels=max_px,
    )
    raw_patches = (rh // profile.patch_size) * (rw // profile.patch_size)
    visual_tokens = (rh // profile.factor) * (rw // profile.factor)
    return ImageTokenResult(
        orig_h=height,
        orig_w=width,
        resized_h=rh,
        resized_w=rw,
        raw_patches=raw_patches,
        visual_tokens=visual_tokens,
        total_mm_tokens=visual_tokens + 2,
    )


@dataclass(frozen=True)
class VideoTokenResult:
    duration_s: float
    fps: float
    sampled_frames: int
    temporal_grids: int
    frame_h: int
    frame_w: int
    raw_patches: int
    visual_tokens: int


def calc_video_tokens(
    duration_s: float,
    fps: float,
    frame_h: int,
    frame_w: int,
    profile: VLMProfile,
    *,
    max_frames: int = 128,
    max_frame_pixels: int = 256 * 28 * 28,
) -> VideoTokenResult:
    """Compute temporal-merged visual token count for a video input."""
    if duration_s <= 0 or fps <= 0:
        raise ValueError("duration_s and fps must be positive")
    sampled = min(max_frames, max(profile.temporal_patch_size, round(duration_s * fps)))
    temporal_grids = math.ceil(sampled / profile.temporal_patch_size)
    rh, rw = smart_resize(
        frame_h,
        frame_w,
        factor=profile.factor,
        min_pixels=min(profile.min_pixels, max_frame_pixels),
        max_pixels=max_frame_pixels,
    )
    patches_per_frame = (rh // profile.patch_size) * (rw // profile.patch_size)
    tokens_per_tgrid = (rh // profile.factor) * (rw // profile.factor)
    return VideoTokenResult(
        duration_s=duration_s,
        fps=fps,
        sampled_frames=sampled,
        temporal_grids=temporal_grids,
        frame_h=rh,
        frame_w=rw,
        raw_patches=patches_per_frame * sampled,
        visual_tokens=tokens_per_tgrid * temporal_grids,
    )


@dataclass(frozen=True)
class MemoryLedger:
    """Three-part GPU/host memory breakdown for a concurrent VLM workload."""

    workload_name: str
    profile_name: str
    concurrency: int
    text_tokens_per_req: int
    visual_tokens_per_req: int
    raw_patches_per_vit_batch: int
    vit_flash_act_mib: float
    vit_eager_act_mib: float
    mm_encoder_cache_mib: float
    mm_processor_host_mib: float
    llm_kv_text_only_mib: float
    llm_kv_total_mib: float
    fixed_state_mib: float
    total_gpu_dynamic_mib: float
    text_only_underestimate_ratio: float


def calc_memory_ledger(
    workload_name: str,
    profile: VLMProfile,
    *,
    concurrency: int,
    text_tokens_per_req: int,
    visual_tokens_per_req: int,
    raw_patches_per_req: int,
    vit_batch_reqs: int = 2,
    encoder_cache_tokens: int = 65536,
    tp_size: int = 1,
    mm_encoder_tp_mode: str = "weights",
    pixel_tensor_mib_per_req: float = 18.0,
) -> MemoryLedger:
    """Compute ViT activation peak, mm_cache, and LLM KV cache memory."""
    if tp_size < 1:
        raise ValueError("tp_size must be >= 1")
    if mm_encoder_tp_mode not in ("weights", "data"):
        raise ValueError("mm_encoder_tp_mode must be 'weights' or 'data'")

    batch_patches = raw_patches_per_req * min(concurrency, vit_batch_reqs)
    patches_per_rank = (
        batch_patches if mm_encoder_tp_mode == "weights" else math.ceil(batch_patches / tp_size)
    )
    tp_act_div = tp_size if mm_encoder_tp_mode == "weights" else 1

    # FlashAttention ViT peak: QKV (3H) + attn out (H) + MLP hidden (4H) + residual/norm (2H) = 10H in BF16.
    vit_flash_bytes = (10.0 * patches_per_rank * profile.vit_hidden * 2.0) / tp_act_div
    # Eager attention adds O(P^2) attention score matrix per head in BF16 (2 B).
    vit_eager_bytes = vit_flash_bytes + (
        (profile.vit_heads / tp_act_div) * (patches_per_rank**2) * 2.0
    )

    # GPU EncoderCacheManager stores merged visual embeddings ready for LLM prefill.
    mm_encoder_cache_bytes = encoder_cache_tokens * profile.mm_embed_bytes_per_token

    # Host processor cache holds decoded & resized pixel tensors keyed by content hash.
    mm_processor_host_mib = concurrency * pixel_tensor_mib_per_req

    # LLM KV cache (per GPU rank under TP).
    kv_per_tok_rank = profile.kv_bytes_per_token / tp_size
    llm_kv_text_only_bytes = concurrency * text_tokens_per_req * kv_per_tok_rank
    llm_kv_total_bytes = (
        concurrency * (text_tokens_per_req + visual_tokens_per_req) * kv_per_tok_rank
    )
    fixed_state_mib = concurrency * (profile.fixed_state_mib_per_seq / tp_size)

    mib = 1024.0 * 1024.0
    vit_flash_mib = vit_flash_bytes / mib
    vit_eager_mib = vit_eager_bytes / mib
    mm_enc_mib = mm_encoder_cache_bytes / mib
    kv_text_mib = llm_kv_text_only_bytes / mib
    kv_total_mib = llm_kv_total_bytes / mib
    total_gpu_dyn = vit_flash_mib + mm_enc_mib + kv_total_mib + fixed_state_mib
    underest_ratio = total_gpu_dyn / max(kv_text_mib + fixed_state_mib, 1e-6)

    return MemoryLedger(
        workload_name=workload_name,
        profile_name=profile.name,
        concurrency=concurrency,
        text_tokens_per_req=text_tokens_per_req,
        visual_tokens_per_req=visual_tokens_per_req,
        raw_patches_per_vit_batch=batch_patches,
        vit_flash_act_mib=vit_flash_mib,
        vit_eager_act_mib=vit_eager_mib,
        mm_encoder_cache_mib=mm_enc_mib,
        mm_processor_host_mib=mm_processor_host_mib,
        llm_kv_text_only_mib=kv_text_mib,
        llm_kv_total_mib=kv_total_mib,
        fixed_state_mib=fixed_state_mib,
        total_gpu_dynamic_mib=total_gpu_dyn,
        text_only_underestimate_ratio=underest_ratio,
    )


def hash_mm_content(payload_bytes: bytes, modality: str = "image") -> str:
    """Content-based hash replicating vLLM MultiModalHasher (ignores URL/filename)."""
    h = hashlib.sha256()
    h.update(modality.encode("utf-8"))
    h.update(b":")
    h.update(payload_bytes)
    return h.hexdigest()[:16]


class EncoderCacheLRU:
    """Minimal replica of vLLM V1 EncoderCacheManager with token-capacity LRU."""

    def __init__(self, capacity_tokens: int) -> None:
        self.capacity_tokens = max(0, capacity_tokens)
        self._store: OrderedDict[str, int] = OrderedDict()
        self.used_tokens = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def lookup(self, key: str) -> bool:
        if key in self._store:
            self._store.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        return False

    def insert(self, key: str, num_tokens: int) -> bool:
        if self.capacity_tokens <= 0 or num_tokens > self.capacity_tokens:
            return False
        if key in self._store:
            self._store.move_to_end(key)
            return True
        while self._store and self.used_tokens + num_tokens > self.capacity_tokens:
            _, evicted_tokens = self._store.popitem(last=False)
            self.used_tokens -= evicted_tokens
            self.evictions += 1
        self._store[key] = num_tokens
        self.used_tokens += num_tokens
        return True

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass(frozen=True)
class MMItem:
    content_hash: str
    visual_tokens: int
    raw_patches: int


@dataclass(frozen=True)
class VLMRequest:
    req_id: int
    arrival_ms: float
    text_tokens: int
    mm_items: tuple[MMItem, ...]
    prefix_hit_ratio: float = 0.0

    @property
    def total_visual_tokens(self) -> int:
        return sum(item.visual_tokens for item in self.mm_items)

    @property
    def total_prompt_tokens(self) -> int:
        return self.text_tokens + self.total_visual_tokens


@dataclass(frozen=True)
class PipelineMetrics:
    workload: str
    mode: str
    requests: int
    avg_visual_tokens: float
    avg_text_tokens: float
    encoder_hit_rate: float
    encoder_evictions: int
    avg_vit_ms: float
    avg_queue_ms: float
    avg_prefill_ms: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    boundary_deferrals: int
    throughput_req_s: float


def _build_workload_requests(workload: str, profile: VLMProfile, num_reqs: int = 40) -> list[VLMRequest]:
    """Generate deterministic request traces for 4 representative VLM workloads."""
    reqs: list[VLMRequest] = []
    if workload == "doc_ocr":
        # High-res A4 300dpi scan (2480x3508) -> 1-2 pages per req, ~15% template reuse.
        img_res = calc_image_tokens(
            3508, 2480, profile, max_pixels_override=4096 * profile.factor * profile.factor
        )
        for i in range(num_reqs):
            pages = 1 if i % 3 != 0 else 2
            items = []
            for p in range(pages):
                if p == 0 and i % 4 == 0:
                    key_tag = f"doc_template_{i % 2}"
                else:
                    key_tag = f"doc_ocr_page_{i}_{p}"
                h = hash_mm_content(key_tag.encode())
                items.append(MMItem(h, img_res.visual_tokens, img_res.raw_patches))
            reqs.append(
                VLMRequest(
                    req_id=i,
                    arrival_ms=i * 460.0,
                    text_tokens=256,
                    mm_items=tuple(items),
                    prefix_hit_ratio=0.10,
                )
            )
    elif workload == "multi_img_qa":
        # 6 product/chart images @ 1024x1024, ~55% hot catalog reuse across queries.
        img_res = calc_image_tokens(1024, 1024, profile)
        for i in range(num_reqs):
            items = []
            for k in range(6):
                if k < 3 or (k == 3 and i % 3 != 0):
                    key_idx = (i + k) % 12
                    tag = f"catalog_hot_{key_idx}"
                else:
                    tag = f"user_upload_{i}_{k}"
                h = hash_mm_content(tag.encode())
                items.append(MMItem(h, img_res.visual_tokens, img_res.raw_patches))
            reqs.append(
                VLMRequest(
                    req_id=i,
                    arrival_ms=i * 420.0,
                    text_tokens=512,
                    mm_items=tuple(items),
                    prefix_hit_ratio=0.35,
                )
            )
    elif workload == "long_video":
        # 120s video @ 1fps, 448x448 frames -> split into 6 clip chunks of 20 frames each.
        vid = calc_video_tokens(
            120.0,
            1.0,
            448,
            448,
            profile,
            max_frames=120,
            max_frame_pixels=256 * profile.factor * profile.factor,
        )
        chunks = 6
        tok_per_chunk = vid.visual_tokens // chunks
        patch_per_chunk = vid.raw_patches // chunks
        for i in range(num_reqs):
            items = []
            hot_video = i % 2 == 0  # 50% traffic hits 2 trending videos
            vid_id = (i // 2) % 2 if hot_video else (100 + i)
            for c in range(chunks):
                h = hash_mm_content(f"video_{vid_id}_clip_{c}".encode(), modality="video")
                items.append(MMItem(h, tok_per_chunk, patch_per_chunk))
            reqs.append(
                VLMRequest(
                    req_id=i,
                    arrival_ms=i * 1350.0,
                    text_tokens=384,
                    mm_items=tuple(items),
                    prefix_hit_ratio=0.30 if hot_video else 0.05,
                )
            )
    elif workload == "gui_agent":
        # 10 sessions x 4 turns (40 reqs), each turn carries history screenshots + 1 new.
        img_res = calc_image_tokens(720, 1280, profile)
        for i in range(num_reqs):
            session_id = i % 10
            turn = (i // 10) + 1  # turns 1..4
            items = []
            for t in range(1, turn + 1):
                h = hash_mm_content(f"gui_sess_{session_id}_turn_{t}".encode())
                items.append(MMItem(h, img_res.visual_tokens, img_res.raw_patches))
            prefix_hit = (turn - 1) / turn * 0.88 if turn > 1 else 0.08
            reqs.append(
                VLMRequest(
                    req_id=i,
                    arrival_ms=i * 170.0,
                    text_tokens=300 * turn,
                    mm_items=tuple(items),
                    prefix_hit_ratio=prefix_hit,
                )
            )
    else:
        raise ValueError(f"unknown workload: {workload}")
    return reqs


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def simulate_pipeline(
    workload: str,
    profile: VLMProfile,
    *,
    num_reqs: int = 40,
    max_num_batched_tokens: int = 4096,
    encoder_cache_tokens: int = 65536,
    encoder_compute_budget: int = 4096,
    ec_disaggregated: bool = False,
    vit_gpu_tflops: float = 380.0,
) -> PipelineMetrics:
    """Simulate ViT encoder cache, atomic image boundary chunking, and LLM prefill TTFT."""
    reqs = _build_workload_requests(workload, profile, num_reqs=num_reqs)
    cache = EncoderCacheLRU(encoder_cache_tokens)

    shared_busy_until = 0.0
    encoder_busy_until = 0.0
    prefill_busy_until = 0.0

    vit_times: list[float] = []
    queue_times: list[float] = []
    prefill_times: list[float] = []
    ttfts: list[float] = []
    boundary_deferrals = 0
    ec_transfer_bw_gb_s = 40.0  # RDMA / NVLink transfer of compact mm_embeds

    for req in reqs:
        # 1. EncoderCache lookup & ViT encoding for cache misses
        miss_vis_tokens = 0
        total_vis_tokens = 0
        vit_tflops = 0.0
        for item in req.mm_items:
            total_vis_tokens += item.visual_tokens
            if not cache.lookup(item.content_hash):
                vit_tflops += profile.vit_item_tflops(item.raw_patches)
                miss_vis_tokens += item.visual_tokens
                cache.insert(item.content_hash, item.visual_tokens)

        if miss_vis_tokens > 0:
            enc_steps = math.ceil(miss_vis_tokens / max(1, encoder_compute_budget))
            # First-principles ViT compute + minor host-to-device staging per miss chunk
            vit_ms = (vit_tflops / vit_gpu_tflops) * 1000.0 + (enc_steps - 1) * 2.0
        else:
            vit_ms = 0.0

        # 2. Chunked prefill + atomic image boundary constraint
        effective_new_ratio = max(0.05, 1.0 - req.prefix_hit_ratio)
        chunk_rem = max_num_batched_tokens
        prefill_chunks = 1
        text_new = round(req.text_tokens * effective_new_ratio)
        if text_new > chunk_rem:
            extra = math.ceil((text_new - chunk_rem) / max_num_batched_tokens)
            prefill_chunks += extra
            chunk_rem = max_num_batched_tokens - (
                (text_new - chunk_rem) % max_num_batched_tokens
            )
            if chunk_rem == 0:
                chunk_rem = max_num_batched_tokens
        else:
            chunk_rem -= text_new

        uncached_items_count = max(
            1 if total_vis_tokens > 0 else 0,
            round(len(req.mm_items) * effective_new_ratio),
        )
        uncached_items = req.mm_items[-uncached_items_count:] if uncached_items_count else ()
        for item in uncached_items:
            if item.visual_tokens > chunk_rem and chunk_rem < max_num_batched_tokens:
                boundary_deferrals += 1
                prefill_chunks += 1
                chunk_rem = max_num_batched_tokens
            if item.visual_tokens >= max_num_batched_tokens:
                prefill_chunks += 1
                chunk_rem = max_num_batched_tokens
            else:
                chunk_rem -= item.visual_tokens

        new_prefill_tokens = max(
            1, round(req.total_prompt_tokens * effective_new_ratio)
        )
        prefill_compute_ms = (new_prefill_tokens / profile.llm_prefill_tok_per_s) * 1000.0
        prefill_ms = prefill_compute_ms + max(0, prefill_chunks - 1) * 2.5

        # 3. Timeline scheduling: colocated vs EC disaggregated
        if not ec_disaggregated:
            start = max(req.arrival_ms, shared_busy_until)
            queue_ms = start - req.arrival_ms
            finish = start + vit_ms + prefill_ms
            shared_busy_until = finish
            ttft_ms = finish - req.arrival_ms
        else:
            enc_start = max(req.arrival_ms, encoder_busy_until)
            xfer_ms = (
                (miss_vis_tokens * profile.mm_embed_bytes_per_token)
                / (ec_transfer_bw_gb_s * 1e9)
                * 1000.0
            )
            enc_done = enc_start + vit_ms + xfer_ms
            encoder_busy_until = enc_start + vit_ms

            pf_start = max(enc_done, prefill_busy_until)
            queue_ms = (enc_start - req.arrival_ms) + max(0.0, pf_start - enc_done)
            finish = pf_start + prefill_ms
            prefill_busy_until = finish
            ttft_ms = finish - req.arrival_ms

        vit_times.append(vit_ms)
        queue_times.append(queue_ms)
        prefill_times.append(prefill_ms)
        ttfts.append(ttft_ms)

    total_wall_s = max(
        0.001,
        ((shared_busy_until if not ec_disaggregated else prefill_busy_until) - reqs[0].arrival_ms)
        / 1000.0,
    )
    mode_label = (
        "EC-Disagg"
        if ec_disaggregated
        else ("Cache-ON" if encoder_cache_tokens > 0 else "Cache-OFF")
    )
    return PipelineMetrics(
        workload=workload,
        mode=mode_label,
        requests=len(reqs),
        avg_visual_tokens=statistics.mean(r.total_visual_tokens for r in reqs),
        avg_text_tokens=statistics.mean(r.text_tokens for r in reqs),
        encoder_hit_rate=cache.hit_rate,
        encoder_evictions=cache.evictions,
        avg_vit_ms=statistics.mean(vit_times),
        avg_queue_ms=statistics.mean(queue_times),
        avg_prefill_ms=statistics.mean(prefill_times),
        ttft_p50_ms=_percentile(ttfts, 50.0),
        ttft_p99_ms=_percentile(ttfts, 99.0),
        boundary_deferrals=boundary_deferrals,
        throughput_req_s=len(reqs) / total_wall_s,
    )


def print_tokens_scenario() -> None:
    print("=== Scenario 1: Dynamic Resolution (Smart Resize) & Video Visual Tokens ===")
    p3 = PROFILES["qwen3-vl-32b"]
    p3_hd = PROFILES["qwen3-vl-32b-hd"]
    p4 = PROFILES["qwen4-vl-35b"]

    image_cases = [
        ("Thumb 512x512", 512, 512, p3),
        ("Square 1024x1024", 1024, 1024, p3),
        ("GUI 1280x720", 720, 1280, p3),
        ("4K Screen 3840x2160 (std cap)", 2160, 3840, p3),
        ("A4 300dpi 2480x3508 (HD OCR)", 3508, 2480, p3_hd),
        ("A4 300dpi 2480x3508 (Qwen4-VL)", 3508, 2480, p4),
    ]
    print(
        f"{'Input Case':<32} {'Profile':<26} {'Resized':<11} {'Patches':>8} {'VisTok':>7} {'+2MM':>6}"
    )
    print("-" * 96)
    for label, h, w, prof in image_cases:
        res = calc_image_tokens(h, w, prof)
        print(
            f"{label:<32} {prof.name:<26} {res.resized_h}x{res.resized_w:<6} "
            f"{res.raw_patches:>8} {res.visual_tokens:>7} {res.total_mm_tokens:>6}"
        )

    print("\nVideo Frame Sampling (temporal_patch=2):")
    vid_cases = [
        ("Short 30s @ 2fps (448x448)", 30.0, 2.0, 448, 448, p3),
        ("Long 120s @ 1fps (448x448)", 120.0, 1.0, 448, 448, p3),
        ("Long 120s @ 1fps (Qwen4-VL)", 120.0, 1.0, 448, 448, p4),
    ]
    print(
        f"{'Video Case':<32} {'Frames':>6} {'TGrids':>6} {'FrameSz':<9} {'Patches':>9} {'VisTok':>8}"
    )
    print("-" * 76)
    for label, dur, fps, fh, fw, prof in vid_cases:
        v = calc_video_tokens(
            dur, fps, fh, fw, prof, max_frame_pixels=256 * prof.factor * prof.factor
        )
        print(
            f"{label:<32} {v.sampled_frames:>6} {v.temporal_grids:>6} "
            f"{v.frame_h}x{v.frame_w:<5} {v.raw_patches:>9} {v.visual_tokens:>8}"
        )


def print_mem_scenario() -> None:
    print("\n=== Scenario 2: Three-Part VLM Memory Ledger (TP=1) ===")
    p3 = PROFILES["qwen3-vl-32b"]
    p3_hd = PROFILES["qwen3-vl-32b-hd"]
    p4 = PROFILES["qwen4-vl-35b"]

    ocr_img = calc_image_tokens(3508, 2480, p3_hd)
    qa_img = calc_image_tokens(1024, 1024, p3)
    vid = calc_video_tokens(120.0, 1.0, 448, 448, p3, max_frame_pixels=256 * 28 * 28)
    gui_img = calc_image_tokens(720, 1280, p3)
    ocr_q4 = calc_image_tokens(3508, 2480, p4)

    ledgers = [
        calc_memory_ledger(
            "doc_ocr (2pg HD)",
            p3_hd,
            concurrency=16,
            text_tokens_per_req=256,
            visual_tokens_per_req=ocr_img.visual_tokens * 2,
            raw_patches_per_req=ocr_img.raw_patches * 2,
            encoder_cache_tokens=65536,
        ),
        calc_memory_ledger(
            "multi_img_qa (6img)",
            p3,
            concurrency=16,
            text_tokens_per_req=512,
            visual_tokens_per_req=qa_img.visual_tokens * 6,
            raw_patches_per_req=qa_img.raw_patches * 6,
            encoder_cache_tokens=65536,
        ),
        calc_memory_ledger(
            "long_video (120f)",
            p3,
            concurrency=8,
            text_tokens_per_req=384,
            visual_tokens_per_req=vid.visual_tokens,
            raw_patches_per_req=vid.raw_patches,
            vit_batch_reqs=1,
            encoder_cache_tokens=65536,
        ),
        calc_memory_ledger(
            "gui_agent (4-turn)",
            p3,
            concurrency=16,
            text_tokens_per_req=1200,
            visual_tokens_per_req=gui_img.visual_tokens * 4,
            raw_patches_per_req=gui_img.raw_patches,
            encoder_cache_tokens=65536,
        ),
        calc_memory_ledger(
            "doc_ocr Qwen4-NVFP4",
            p4,
            concurrency=16,
            text_tokens_per_req=256,
            visual_tokens_per_req=ocr_q4.visual_tokens * 2,
            raw_patches_per_req=ocr_q4.raw_patches * 2,
            encoder_cache_tokens=65536,
        ),
    ]
    print(
        f"{'Workload':<21} {'Conc':>4} {'VisTok':>7} {'ViT-FA':>8} {'ViT-Eag':>9} "
        f"{'EncCache':>9} {'KV-Txt':>8} {'KV-All':>9} {'DynTot':>9} {'UnderEst':>8}"
    )
    print(
        f"{'':<21} {'':>4} {'/req':>7} {'(MiB)':>8} {'(MiB)':>9} "
        f"{'(MiB)':>9} {'(MiB)':>8} {'(MiB)':>9} {'(MiB)':>9} {'Ratio':>8}"
    )
    print("-" * 102)
    for lg in ledgers:
        print(
            f"{lg.workload_name:<21} {lg.concurrency:>4} {lg.visual_tokens_per_req:>7} "
            f"{lg.vit_flash_act_mib:>8.1f} {lg.vit_eager_act_mib:>9.1f} "
            f"{lg.mm_encoder_cache_mib:>9.1f} {lg.llm_kv_text_only_mib:>8.1f} "
            f"{lg.llm_kv_total_mib:>9.1f} {lg.total_gpu_dynamic_mib:>9.1f} "
            f"{lg.text_only_underestimate_ratio:>7.1f}x"
        )


def print_pipeline_scenario() -> None:
    print("\n=== Scenario 3: Four VLM Workloads Pipeline Simulation (Qwen3-VL-32B, 40 reqs) ===")
    p3 = PROFILES["qwen3-vl-32b"]
    print(
        f"{'Workload':<14} {'AvgVis':>7} {'AvgTxt':>6} {'EncHit':>7} {'Evict':>5} "
        f"{'AvgViT':>7} {'AvgQ':>7} {'AvgPF':>7} {'P50':>7} {'P99':>7} {'Defer':>5} {'Req/s':>6}"
    )
    print(
        f"{'':<14} {'(tok)':>7} {'(tok)':>6} {'(%)':>7} {'':>5} "
        f"{'(ms)':>7} {'(ms)':>7} {'(ms)':>7} {'(ms)':>7} {'(ms)':>7} {'':>5} {'':>6}"
    )
    print("-" * 99)
    for wl in ("doc_ocr", "multi_img_qa", "long_video", "gui_agent"):
        m = simulate_pipeline(wl, p3, max_num_batched_tokens=4096, encoder_cache_tokens=65536)
        print(
            f"{m.workload:<14} {m.avg_visual_tokens:>7.0f} {m.avg_text_tokens:>6.0f} "
            f"{m.encoder_hit_rate * 100:>6.1f}% {m.encoder_evictions:>5} "
            f"{m.avg_vit_ms:>7.1f} {m.avg_queue_ms:>7.1f} {m.avg_prefill_ms:>7.1f} "
            f"{m.ttft_p50_ms:>7.1f} {m.ttft_p99_ms:>7.1f} {m.boundary_deferrals:>5} "
            f"{m.throughput_req_s:>6.2f}"
        )


def print_compare_scenario() -> None:
    print("\n=== Scenario 4: Encoder Cache OFF vs ON vs EC-Disaggregated ===")
    p3 = PROFILES["qwen3-vl-32b"]
    print(
        f"{'Workload':<14} {'Mode':<11} {'EncHit':>7} {'AvgViT':>8} {'AvgQ':>8} "
        f"{'TTFT-P50':>9} {'TTFT-P99':>9} {'Req/s':>7}"
    )
    print("-" * 80)
    for wl in ("doc_ocr", "multi_img_qa", "long_video", "gui_agent"):
        configs = [
            (0, False),
            (65536, False),
            (65536, True),
        ]
        for cap, ec in configs:
            m = simulate_pipeline(
                wl,
                p3,
                max_num_batched_tokens=4096,
                encoder_cache_tokens=cap,
                ec_disaggregated=ec,
            )
            print(
                f"{m.workload:<14} {m.mode:<11} {m.encoder_hit_rate * 100:>6.1f}% "
                f"{m.avg_vit_ms:>7.1f}ms {m.avg_queue_ms:>7.1f}ms "
                f"{m.ttft_p50_ms:>8.1f}ms {m.ttft_p99_ms:>8.1f}ms {m.throughput_req_s:>7.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="vLLM V1 Multimodal VLM budget and pipeline simulator (CPU)."
    )
    parser.add_argument(
        "--scenario",
        choices=("all", "tokens", "mem", "pipeline", "compare"),
        default="all",
        help="Scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "tokens"):
        print_tokens_scenario()
    if args.scenario in ("all", "mem"):
        print_mem_scenario()
    if args.scenario in ("all", "pipeline"):
        print_pipeline_scenario()
    if args.scenario in ("all", "compare"):
        print_compare_scenario()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
