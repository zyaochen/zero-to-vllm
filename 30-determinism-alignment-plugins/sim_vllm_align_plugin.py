#!/usr/bin/env python3
"""Pure-stdlib CPU simulator for VLLM-30:
vLLM V1 Batch-Invariant Determinism, Layer-Wise Alignment (Eager vs Piecewise
Compiled), Auditable Capacity Pareto/Goodput & Multi-Stream Trace Interval-Union,
DBO/DCP Overlap & LSE Merge, and vLLM Plugin Entry-Point Resolution + OOT CustomOp.

Baseline: Python 3.11+ stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence


# ---------------------------------------------------------------------------
# 1. Batch-Invariant Determinism & Compilation Tier Drift
# ---------------------------------------------------------------------------

def simulate_split_kv_drift(
    seq_len: int = 2048, splits_a: int = 1, splits_b: int = 16
) -> dict[str, float | bool]:
    """Compare single-pass vs split-KV logsumexp reduction order in IEEE-754 float."""
    # Synthetic deterministic query-key logits with varied magnitudes
    scores = [
        math.sin(i * 0.137) * 6.0 + math.cos(i * 0.029) * 3.5
        for i in range(seq_len)
    ]
    vals = [math.cos(i * 0.071) for i in range(seq_len)]

    def reduce_with_splits(k: int) -> float:
        chunk = seq_len // k
        local_o: list[float] = []
        local_lse: list[float] = []
        for r in range(k):
            s = r * chunk
            e = seq_len if r == k - 1 else (r + 1) * chunk
            sub_s = scores[s:e]
            sub_v = vals[s:e]
            m = max(sub_s)
            exps = [math.exp(x - m) for x in sub_s]
            denom = sum(exps)
            local_lse.append(m + math.log(denom))
            local_o.append(sum(w * v for w, v in zip(exps, sub_v)) / denom)
        max_l = max(local_lse)
        g_lse = max_l + math.log(sum(math.exp(l - max_l) for l in local_lse))
        return sum(math.exp(l - g_lse) * o for l, o in zip(local_lse, local_o))

    out_a = reduce_with_splits(splits_a)
    out_b = reduce_with_splits(splits_b)
    return {
        "out_single": out_a,
        "out_split": out_b,
        "abs_drift": abs(out_a - out_b),
        "bit_identical": out_a == out_b,
    }


def teacher_forcing_binary_locate(
    layer_rel_l2: Sequence[float], tol: float = 0.01
) -> tuple[int | None, int]:
    """Binary-search first divergent layer between Eager (-O0) and Piecewise compiled run."""
    lo, hi = 0, len(layer_rel_l2) - 1
    first_bad: int | None = None
    probes = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        probes += 1
        if layer_rel_l2[mid] > tol:
            first_bad = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return first_bad, probes


def quantization_two_stage_split(
    fp_logits: Sequence[float],
    quant_ref_logits: Sequence[float],
    vllm_kernel_logits: Sequence[float],
) -> dict[str, float]:
    """Separate algorithm scheme loss from vLLM quantization kernel/packing error."""

    def rel_l2_and_kl(ref: Sequence[float], test: Sequence[float]) -> tuple[float, float]:
        eps = 1e-12
        diff = math.sqrt(sum((a - b) ** 2 for a, b in zip(ref, test)))
        norm = math.sqrt(sum(a * a for a in ref))
        mr, mt = max(ref), max(test)
        pr = [math.exp(x - mr) for x in ref]
        pt = [math.exp(x - mt) for x in test]
        sr, st = sum(pr), sum(pt)
        pr = [x / sr for x in pr]
        pt = [x / st for x in pt]
        kl = sum(p * math.log((p + eps) / (q + eps)) for p, q in zip(pr, pt))
        return diff / (norm + eps), kl

    s_l2, s_kl = rel_l2_and_kl(fp_logits, quant_ref_logits)
    i_l2, i_kl = rel_l2_and_kl(quant_ref_logits, vllm_kernel_logits)
    t_l2, t_kl = rel_l2_and_kl(fp_logits, vllm_kernel_logits)
    return {
        "scheme_rel_l2": s_l2,
        "scheme_kl": s_kl,
        "impl_rel_l2": i_l2,
        "impl_kl": i_kl,
        "total_rel_l2": t_l2,
        "total_kl": t_kl,
    }


# ---------------------------------------------------------------------------
# 2. Auditable Pareto Frontier, Goodput & Multi-Stream Trace Interval-Union
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchPoint:
    concurrency: int
    output_tok_s: float
    p99_tpot_ms: float
    good_fraction: float
    goodput_req_s: float


def extract_pareto_frontier(points: Sequence[BenchPoint]) -> list[BenchPoint]:
    """Drop points strictly dominated on (throughput, p99_tpot_ms)."""
    keep: list[BenchPoint] = []
    for p in points:
        dominated = any(
            (q.output_tok_s >= p.output_tok_s and q.p99_tpot_ms <= p.p99_tpot_ms)
            and (q.output_tok_s > p.output_tok_s or q.p99_tpot_ms < p.p99_tpot_ms)
            for q in points
        )
        if not dominated:
            keep.append(p)
    return sorted(keep, key=lambda x: x.concurrency)


@dataclass(frozen=True)
class StreamSpan:
    op: str
    stream: str
    start_us: float
    end_us: float

    @property
    def dur_us(self) -> float:
        return self.end_us - self.start_us


def trace_interval_union(spans: Sequence[StreamSpan]) -> dict[str, float]:
    """Compute true GPU active duration via closed interval union across concurrent streams."""
    if not spans:
        raise ValueError("spans must be non-empty")
    window_us = max(s.end_us for s in spans) - min(s.start_us for s in spans)
    raw_sum_us = sum(s.dur_us for s in spans)

    intervals = sorted((s.start_us, s.end_us) for s in spans)
    cur_s, cur_e = intervals[0]
    union_us = 0.0
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            union_us += cur_e - cur_s
            cur_s, cur_e = s, e
    union_us += cur_e - cur_s
    return {
        "window_us": window_us,
        "raw_sum_us": raw_sum_us,
        "union_us": union_us,
        "overlap_us": raw_sum_us - union_us,
        "raw_pct": 100.0 * raw_sum_us / window_us,
        "union_pct": 100.0 * union_us / window_us,
    }


# ---------------------------------------------------------------------------
# 3. vLLM V1 DBO (Dual-Batch Overlap) Inflection & DCP (Decode CP) LSE Merge
# ---------------------------------------------------------------------------

def dbo_decode_delta_pct(tokens_per_gpu: int) -> float:
    """Empirical piecewise throughput delta (%) for Dual-Batch Overlap in Decode."""
    pts = [(16, -32.0), (32, -24.5), (64, -3.5), (128, 12.0), (256, 24.8), (512, 28.5)]
    if tokens_per_gpu <= pts[0][0]:
        return pts[0][1]
    if tokens_per_gpu >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= tokens_per_gpu <= x1:
            return y0 + (y1 - y0) * (tokens_per_gpu - x0) / (x1 - x0)
    return 0.0


def dcp_global_lse_merge(
    q: Sequence[float],
    ks: Sequence[Sequence[float]],
    vs: Sequence[Sequence[float]],
    dcp_size: int,
) -> tuple[list[float], float]:
    """Verify exactness of Decode Context Parallel (DCP) global logsumexp merge."""
    scale = 1.0 / math.sqrt(len(q))

    def attn(sub_k: Sequence[Sequence[float]], sub_v: Sequence[Sequence[float]]) -> tuple[list[float], float]:
        sc = [sum(a * b for a, b in zip(q, k)) * scale for k in sub_k]
        m = max(sc)
        ex = [math.exp(x - m) for x in sc]
        den = sum(ex)
        lse = m + math.log(den)
        out = [0.0] * len(sub_v[0])
        for w, v in zip(ex, sub_v):
            p = w / den
            for j, vj in enumerate(v):
                out[j] += p * vj
        return out, lse

    ref_out, _ = attn(ks, vs)
    chunk = len(ks) // dcp_size
    outs, lses = [], []
    for r in range(dcp_size):
        s = r * chunk
        e = len(ks) if r == dcp_size - 1 else (r + 1) * chunk
        o, lse = attn(ks[s:e], vs[s:e])
        outs.append(o)
        lses.append(lse)

    ml = max(lses)
    g_lse = ml + math.log(sum(math.exp(l - ml) for l in lses))
    merged = [0.0] * len(vs[0])
    for o, lse in zip(outs, lses):
        a = math.exp(lse - g_lse)
        for j, oj in enumerate(o):
            merged[j] += a * oj
    err = max(abs(a - b) for a, b in zip(ref_out, merged))
    return merged, err


# ---------------------------------------------------------------------------
# 4. vLLM Plugin Entry-Point Discovery, OOT CustomOp & FakeTensor Check
# ---------------------------------------------------------------------------

@dataclass
class PluginEntry:
    group: str
    name: str
    target: str
    activate: Callable[[], str]
    priority: int = 0
    requires_hw: str | None = None


@dataclass
class CustomOpRegistration:
    op_name: str
    has_fake_tensor_impl: bool
    uses_current_stream: bool
    oot_override: str | None = None


@dataclass
class VllmPluginLoader:
    entries: list[PluginEntry]
    detected_hw: set[str] = field(default_factory=set)
    imported: list[str] = field(default_factory=list)

    def load_platform(self, allow_env: str | None = None) -> str | None:
        """Select highest-priority platform plugin whose hardware probe succeeds."""
        allowed = (
            {x.strip() for x in allow_env.split(",") if x.strip()}
            if allow_env is not None
            else None
        )
        cands = [
            e
            for e in self.entries
            if e.group == "vllm.platform_plugins"
            and (allowed is None or e.name in allowed)
            and (e.requires_hw is None or e.requires_hw in self.detected_hw)
        ]
        if not cands:
            return None
        winner = max(cands, key=lambda e: e.priority)
        self.imported.append(winner.target)
        return winner.activate()

    def load_general_plugins(self, allow_env: str | None = None) -> list[str]:
        """Load gated vllm.general_plugins without importing filtered entries."""
        allowed = (
            {x.strip() for x in allow_env.split(",") if x.strip()}
            if allow_env is not None
            else None
        )
        out: list[str] = []
        for e in self.entries:
            if e.group != "vllm.general_plugins":
                continue
            if allowed is not None and e.name not in allowed:
                continue
            self.imported.append(e.target)
            out.append(e.activate())
        return out


def validate_oot_op_for_compile(op: CustomOpRegistration) -> list[str]:
    """Validate whether an out-of-tree CustomOp is safe under torch.compile + CUDA Graph."""
    issues: list[str] = []
    if not op.has_fake_tensor_impl:
        issues.append(
            f"{op.op_name}: missing register_fake() -> causes graph break or crash in FULL_AND_PIECEWISE"
        )
    if not op.uses_current_stream:
        issues.append(
            f"{op.op_name}: hardcoded default stream -> breaks CUDA Graph capture/replay"
        )
    return issues


def main() -> None:
    print("=== 1. Split-KV Drift, Layer Localization & Quantization Error Split ===")
    dr = simulate_split_kv_drift(seq_len=2048, splits_a=1, splits_b=16)
    print(
        f"Split-KV (1 vs 16 splits): single={dr['out_single']:.15f}, "
        f"split={dr['out_split']:.15f}, drift={dr['abs_drift']:.3e}, bit_eq={dr['bit_identical']}"
    )
    errs = [0.0003 + 0.0001 * i for i in range(23)] + [0.019 * (1.07 ** (i - 23)) for i in range(23, 36)]
    bad, probes = teacher_forcing_binary_locate(errs, tol=0.01)
    print(f"36-layer Eager(-O0) vs Piecewise localization: first_bad_layer={bad}, probes={probes} (linear=36)")

    fp = [11.2, 10.7, 7.5, 4.8, 2.1]
    qref = [11.16, 10.73, 7.47, 4.82, 2.08]
    buggy = [10.82, 10.95, 7.35, 4.91, 2.30]
    qs = quantization_two_stage_split(fp, qref, buggy)
    print(
        f"Quantization split -> scheme rel_l2={qs['scheme_rel_l2']:.4f} (KL={qs['scheme_kl']:.5f}) | "
        f"impl rel_l2={qs['impl_rel_l2']:.4f} (KL={qs['impl_kl']:.5f})"
    )

    print("\n=== 2. Pareto Frontier, Goodput & Multi-Stream Trace Interval-Union ===")
    pts = [
        BenchPoint(8, 760.0, 19.5, 1.00, 1.48),
        BenchPoint(16, 1420.0, 26.8, 0.99, 2.75),
        BenchPoint(32, 2340.0, 38.4, 0.96, 4.41),
        BenchPoint(48, 2210.0, 58.2, 0.58, 2.52),  # Dominated by 32
        BenchPoint(64, 2410.0, 79.0, 0.31, 1.46),
    ]
    pf = extract_pareto_frontier(pts)
    print(
        "Pareto concurrencies:",
        [p.concurrency for p in pf],
        "| dropped:",
        [p.concurrency for p in pts if p not in pf],
    )
    spans = [
        StreamSpan("piecewise_gemm", "compute", 0.0, 48.0),
        StreamSpan("nccl_allreduce", "comm", 14.0, 66.0),
        StreamSpan("nixl_kv_dma", "kv_transfer", 20.0, 58.0),
        StreamSpan("unified_attn", "compute", 52.0, 105.0),
        StreamSpan("fused_moe", "compute", 108.0, 140.0),
    ]
    tr = trace_interval_union(spans)
    print(
        f"3-Stream Trace (compute + comm + KV DMA): window={tr['window_us']:.1f} us | "
        f"raw_sum={tr['raw_sum_us']:.1f} us ({tr['raw_pct']:.1f}% OVERCOUNT) | "
        f"union={tr['union_us']:.1f} us ({tr['union_pct']:.1f}%)"
    )

    print("\n=== 3. DBO Decode Inflection & DCP Global LSE Exact Merge ===")
    for b in (32, 64, 128, 256):
        print(f"  DBO Decode {b:3d} tok/GPU -> delta: {dbo_decode_delta_pct(b):+.1f}%")
    q = [0.4, -0.3, 0.9, 0.1]
    ks = [[math.sin(i * 0.6 + j) for j in range(4)] for i in range(64)]
    vs = [[math.cos(i * 0.3 - j) for j in range(4)] for i in range(64)]
    _, lse_err = dcp_global_lse_merge(q, ks, vs, dcp_size=4)
    print(f"DCP=4 global LSE merge max abs err vs full attn: {lse_err:.3e}")

    print("\n=== 4. vLLM Plugin Discovery & OOT CustomOp Compile Safety ===")
    loader = VllmPluginLoader(
        entries=[
            PluginEntry("vllm.platform_plugins", "cuda_default", "vllm.platforms.cuda:CudaPlatform", lambda: "cuda", priority=10, requires_hw="cuda"),
            PluginEntry("vllm.platform_plugins", "custom_npu", "npu_vllm.platform:NpuPlatform", lambda: "npu", priority=50, requires_hw="npu"),
            PluginEntry("vllm.general_plugins", "custom_model", "my_pkg.models:register", lambda: "model:ok"),
            PluginEntry("vllm.general_plugins", "unused_heavy", "heavy.gpu:register", lambda: "heavy:ok"),
        ],
        detected_hw={"cuda"},
    )
    plat = loader.load_platform()
    gens = loader.load_general_plugins(allow_env="custom_model")
    print(f"Loaded platform={plat}, general={gens} | imported={loader.imported}")

    bad_op = CustomOpRegistration("oot::fused_rmsnorm", has_fake_tensor_impl=False, uses_current_stream=False)
    good_op = CustomOpRegistration("oot::fused_rmsnorm", has_fake_tensor_impl=True, uses_current_stream=True, oot_override="FastRMSNorm")
    print(f"Compile check bad_op -> {len(validate_oot_op_for_compile(bad_op))} issues")
    print(f"Compile check good_op -> {len(validate_oot_op_for_compile(good_op))} issues")


if __name__ == "__main__":
    main()
