#!/usr/bin/env python3
"""Offline CPU simulator for Agentic Serving & Prefix-Aware Cluster Routing.

Models four core engineering pieces of multi-turn Agentic LLM serving:
1. Tool Pause KV retention breakeven: Keep in HBM vs Host Offload vs Recompute.
2. 8-instance cluster routing across 60 multi-turn Agent sessions comparing
   Round-Robin, Least-Loaded, Prefix-Only, and Composite-EPP (llm-d style).
3. Sub-agent fan-out hotspot stress test (shared 16k-token prefix storm).
4. Multi-tier Agent SLO priority scheduling with anti-starvation aging.

Zero third-party dependencies (Python 3.11+ standard library only).
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
import statistics
from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class PauseBreakevenResult:
    context_tokens: int
    kv_mib: float
    recompute_ms: float
    pcie_reload_ms: float
    keep_vs_recompute_s: float
    keep_vs_offload_s: float
    best_at_1_5s: str
    best_at_5s: str
    best_at_15s_no_offload: str


def calc_tool_pause_breakeven(
    context_tokens: int,
    *,
    kv_bytes_per_token: float = 262144.0,  # Qwen3-32B BF16 KV = 256 KiB/tok
    gpu_kv_pool_gib: float = 40.0,
    prefill_tok_per_s: float = 16000.0,
    quad_attn_ms_per_16k_sq: float = 35.0,
    pcie_bw_gib_s: float = 24.0,
    host_cost_ratio: float = 0.05,
) -> PauseBreakevenResult:
    """Derive exact breakeven pause thresholds for Keep-HBM vs Offload vs Recompute.

    Models HBM opportunity cost in GPU-equivalent seconds:
        cost_keep(t)    = (KV_size / GPU_KV_pool) * t
        cost_recompute  = t_recompute(L)
        cost_offload(t) = 1.25 * t_reload(L) + host_cost_ratio * (KV_size / GPU_KV_pool) * t
    """
    if context_tokens <= 0:
        raise ValueError("context_tokens must be positive")
    mib = 1024.0 * 1024.0
    gib = 1024.0 * mib
    kv_bytes = context_tokens * kv_bytes_per_token
    kv_mib = kv_bytes / mib
    kv_gib = kv_bytes / gib
    pool_frac = kv_gib / gpu_kv_pool_gib

    # Prefill recomputation time includes linear projection + quadratic attention term.
    recompute_s = (context_tokens / prefill_tok_per_s) + (
        (quad_attn_ms_per_16k_sq / 1000.0) * ((context_tokens / 16384.0) ** 2)
    )
    reload_s = kv_gib / pcie_bw_gib_s
    # Dumping to host RAM overlaps partially with decode (~25% extra GPU-equivalent overhead).
    offload_fixed_s = reload_s * 1.25

    # Breakeven t* where Keep HBM == Recompute: pool_frac * t* = recompute_s
    t_keep_vs_recompute = recompute_s / max(pool_frac, 1e-9)

    # Breakeven t* where Keep HBM == Offload:
    # pool_frac * t* = offload_fixed_s + host_cost_ratio * pool_frac * t*
    denom = max(pool_frac * (1.0 - host_cost_ratio), 1e-9)
    t_keep_vs_offload = offload_fixed_s / denom

    def pick_policy(t_tool: float, *, allow_offload: bool = True) -> str:
        c_keep = pool_frac * t_tool
        c_recomp = recompute_s
        candidates = [(c_keep, "keep_hbm"), (c_recomp, "recompute")]
        if allow_offload:
            c_offload = offload_fixed_s + host_cost_ratio * pool_frac * t_tool
            candidates.append((c_offload, "offload_host"))
        return min(candidates)[1]

    return PauseBreakevenResult(
        context_tokens=context_tokens,
        kv_mib=kv_mib,
        recompute_ms=recompute_s * 1000.0,
        pcie_reload_ms=reload_s * 1000.0,
        keep_vs_recompute_s=t_keep_vs_recompute,
        keep_vs_offload_s=t_keep_vs_offload,
        best_at_1_5s=pick_policy(1.5, allow_offload=True),
        best_at_5s=pick_policy(5.0, allow_offload=True),
        best_at_15s_no_offload=pick_policy(15.0, allow_offload=False),
    )


class InstanceKVCache:
    """Block-level prefix LRU cache on a single vLLM instance."""

    def __init__(self, instance_id: int, capacity_blocks: int, block_size: int = 16) -> None:
        self.instance_id = instance_id
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self._blocks: OrderedDict[str, None] = OrderedDict()
        self.busy_until_ms = 0.0
        self.inflight_finish_times: list[float] = []
        self.total_reqs = 0
        self.total_evictions = 0

    def active_queue_depth(self, now_ms: float) -> int:
        self.inflight_finish_times = [t for t in self.inflight_finish_times if t > now_ms]
        return len(self.inflight_finish_times)

    @property
    def kv_utilization(self) -> float:
        return len(self._blocks) / max(1, self.capacity_blocks)

    def prefix_match_blocks(self, block_hashes: tuple[str, ...]) -> int:
        """Count longest contiguous cached prefix (matches vLLM chained block hash)."""
        matched = 0
        for bh in block_hashes:
            if bh in self._blocks:
                matched += 1
            else:
                break
        return matched

    def touch_and_insert(self, block_hashes: tuple[str, ...]) -> int:
        """Promote hit prefix blocks and insert newly computed blocks with LRU eviction."""
        hits = 0
        prefix_alive = True
        for bh in block_hashes:
            if prefix_alive and bh in self._blocks:
                self._blocks.move_to_end(bh)
                hits += 1
            else:
                prefix_alive = False
                if bh in self._blocks:
                    self._blocks.move_to_end(bh)
                else:
                    if len(self._blocks) >= self.capacity_blocks:
                        self._blocks.popitem(last=False)
                        self.total_evictions += 1
                    self._blocks[bh] = None
        return hits


@dataclass(frozen=True)
class AgentTurnRequest:
    req_id: int
    session_id: int
    turn: int
    arrival_ms: float
    block_hashes: tuple[str, ...]
    input_tokens: int
    output_tokens: int
    tier: str = "interactive"


def build_agent_workload(
    num_sessions: int = 60,
    turns_per_session: int = 6,
    block_size: int = 16,
    seed: int = 42,
) -> list[AgentTurnRequest]:
    """Generate 60 multi-turn Agent sessions (360 requests) with >20:1 I/O ratio."""
    rng = random.Random(seed)
    reqs: list[AgentTurnRequest] = []
    req_id = 0

    # 3 shared system + tool-schema personas (2,048 tokens = 128 blocks each)
    persona_blocks = [
        tuple(f"sys_p{p}_b{b}" for b in range(128)) for p in range(3)
    ]

    for sess in range(num_sessions):
        persona = persona_blocks[sess % 3]
        t_ms = float(sess * 180 + rng.randint(0, 90))
        history_blocks = list(persona)

        for turn in range(1, turns_per_session + 1):
            # Each turn appends 80-112 new blocks (1,280-1,792 tokens) of tool stdout + reasoning
            delta_blocks = rng.choice((80, 96, 112))
            for b in range(delta_blocks):
                history_blocks.append(f"s{sess}_t{turn}_b{b}")

            input_tokens = len(history_blocks) * block_size
            output_tokens = rng.choice((96, 128, 160))

            reqs.append(
                AgentTurnRequest(
                    req_id=req_id,
                    session_id=sess,
                    turn=turn,
                    arrival_ms=t_ms,
                    block_hashes=tuple(history_blocks),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )
            req_id += 1

            # Tool execution pause: 1.5s to 7.0s between consecutive turns
            tool_pause_ms = float(rng.randint(1500, 7000))
            t_ms += tool_pause_ms

    reqs.sort(key=lambda r: (r.arrival_ms, r.req_id))
    return reqs


def build_hotspot_fanout_workload(
    fanout_branches: int = 24,
    shared_prefix_blocks: int = 1024,  # 16,384 tokens
    branch_delta_blocks: int = 64,  # 1,024 tokens
    block_size: int = 16,
) -> list[AgentTurnRequest]:
    """Generate a parent prompt followed by 24 concurrent sub-agent fan-out calls."""
    shared = tuple(f"repo_ctx_b{b}" for b in range(shared_prefix_blocks))
    reqs: list[AgentTurnRequest] = [
        AgentTurnRequest(
            req_id=0,
            session_id=0,
            turn=1,
            arrival_ms=0.0,
            block_hashes=shared,
            input_tokens=shared_prefix_blocks * block_size,
            output_tokens=128,
        )
    ]
    # Sub-agent storm arrives 1.5s later in a 720ms burst across 24 branches
    for idx in range(fanout_branches):
        delta = tuple(f"branch_{idx}_b{b}" for b in range(branch_delta_blocks))
        full = shared + delta
        reqs.append(
            AgentTurnRequest(
                req_id=idx + 1,
                session_id=100 + idx,
                turn=2,
                arrival_ms=1500.0 + idx * 30.0,
                block_hashes=full,
                input_tokens=len(full) * block_size,
                output_tokens=128,
            )
        )
    return reqs


@dataclass(frozen=True)
class RouterMetrics:
    policy: str
    requests: int
    avg_io_ratio: float
    prefix_hit_rate: float
    recomputed_token_ratio: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    max_load_ratio: float  # max_reqs / avg_reqs across instances
    load_cv: float
    total_evictions: int
    throughput_req_s: float


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def _epp_score(
    inst: InstanceKVCache,
    block_hashes: tuple[str, ...],
    total_blocks: int,
    qd: int,
    q_denom: int,
    w_prefix: float,
    w_queue: float,
    w_kv: float,
    hotspot_queue_cap: int,
) -> float:
    prefix_score = inst.prefix_match_blocks(block_hashes) / total_blocks
    queue_score = qd / q_denom
    kv_score = inst.kv_utilization
    overload_penalty = 0.0
    if qd >= hotspot_queue_cap:
        overload_penalty += 0.45 * (qd - hotspot_queue_cap + 1)
    if kv_score > 0.88:
        overload_penalty += 0.30 * ((kv_score - 0.88) / 0.12)
    return (
        w_prefix * prefix_score
        - w_queue * queue_score
        - w_kv * kv_score
        - overload_penalty
    )


def simulate_cluster_routing(
    requests: list[AgentTurnRequest],
    policy: str,
    *,
    num_instances: int = 8,
    capacity_blocks_per_inst: int = 8192,  # 131,072 tokens per instance
    block_size: int = 16,
    prefill_tok_per_s: float = 16000.0,
    decode_tok_per_s: float = 65.0,
    w_prefix: float = 0.50,
    w_queue: float = 0.35,
    w_kv: float = 0.15,
    queue_norm_floor: int = 8,
    hotspot_queue_cap: int = 2,
) -> RouterMetrics:
    """Simulate an 8-instance vLLM cluster under 4 routing policies."""
    instances = [
        InstanceKVCache(i, capacity_blocks_per_inst, block_size=block_size)
        for i in range(num_instances)
    ]

    ttfts: list[float] = []
    total_input_tokens = 0
    total_cached_tokens = 0
    total_output_tokens = 0
    rr_cursor = 0
    last_finish_ms = 0.0

    for req in requests:
        now = req.arrival_ms
        total_blocks = max(1, len(req.block_hashes))

        if policy == "round_robin":
            chosen = instances[rr_cursor % num_instances]
            rr_cursor += 1
        elif policy == "least_loaded":
            chosen = min(
                instances,
                key=lambda inst: (
                    inst.active_queue_depth(now),
                    max(0.0, inst.busy_until_ms - now),
                    inst.kv_utilization,
                    inst.instance_id,
                ),
            )
        elif policy == "prefix_only":
            chosen = max(
                instances,
                key=lambda inst: (
                    inst.prefix_match_blocks(req.block_hashes),
                    -inst.active_queue_depth(now),
                    -inst.instance_id,
                ),
            )
        elif policy == "composite_epp":
            # Gateway API Inference Extension / llm-d EPP multi-scorer selection
            q_depths = [inst.active_queue_depth(now) for inst in instances]
            q_denom = max(max(q_depths), queue_norm_floor)
            chosen = max(
                instances,
                key=lambda inst: (
                    _epp_score(
                        inst,
                        req.block_hashes,
                        total_blocks,
                        inst.active_queue_depth(now),
                        q_denom,
                        w_prefix,
                        w_queue,
                        w_kv,
                        hotspot_queue_cap,
                    ),
                    -inst.busy_until_ms,
                    -inst.instance_id,
                ),
            )
        else:
            raise ValueError(f"unknown routing policy: {policy}")

        # Execute request on chosen instance
        hit_blocks = chosen.touch_and_insert(req.block_hashes)
        cached_tokens = hit_blocks * block_size
        recompute_tokens = max(block_size, req.input_tokens - cached_tokens)

        prefill_ms = (recompute_tokens / prefill_tok_per_s) * 1000.0 + 12.0
        start_ms = max(now, chosen.busy_until_ms)
        prefill_done_ms = start_ms + prefill_ms
        decode_ms = (req.output_tokens / decode_tok_per_s) * 1000.0
        chosen.busy_until_ms = prefill_done_ms + decode_ms * 0.12
        # Track prefill/waiting queue depth (mirrors vllm:num_requests_waiting used by llm-d EPP)
        chosen.inflight_finish_times.append(prefill_done_ms)
        chosen.total_reqs += 1

        ttft_ms = prefill_done_ms - now
        ttfts.append(ttft_ms)
        total_input_tokens += req.input_tokens
        total_cached_tokens += cached_tokens
        total_output_tokens += req.output_tokens
        last_finish_ms = max(last_finish_ms, prefill_done_ms + decode_ms)

    counts = [inst.total_reqs for inst in instances]
    avg_reqs = statistics.mean(counts)
    max_load_ratio = max(counts) / max(avg_reqs, 1e-9)
    load_cv = statistics.pstdev(counts) / max(avg_reqs, 1e-9)
    hit_rate = total_cached_tokens / max(1, total_input_tokens)
    wall_s = max(0.001, (last_finish_ms - requests[0].arrival_ms) / 1000.0)

    return RouterMetrics(
        policy=policy,
        requests=len(requests),
        avg_io_ratio=total_input_tokens / max(1, total_output_tokens),
        prefix_hit_rate=hit_rate,
        recomputed_token_ratio=1.0 - hit_rate,
        ttft_p50_ms=_percentile(ttfts, 50.0),
        ttft_p99_ms=_percentile(ttfts, 99.0),
        max_load_ratio=max_load_ratio,
        load_cv=load_cv,
        total_evictions=sum(inst.total_evictions for inst in instances),
        throughput_req_s=len(requests) / wall_s,
    )


@dataclass(frozen=True)
class SLOMetrics:
    scheduler: str
    interactive_p99_ms: float
    interactive_slo_pass_pct: float
    planner_p99_ms: float
    batch_max_wait_ms: float
    batch_p99_ms: float


def simulate_slo_scheduling(use_priority_aging: bool) -> SLOMetrics:
    """Compare FIFO vs Priority+Aging across 3 Agent traffic tiers under burst load."""
    rng = random.Random(7)
    events: list[tuple[float, int, str, float]] = []
    for i in range(120):
        t = i * 85.0 + rng.uniform(0.0, 20.0)
        mod = i % 10
        if mod < 3:
            tier, svc = "interactive", 65.0
        elif mod < 6:
            tier, svc = "planner", 110.0
        else:
            tier, svc = "batch_eval", 130.0
        events.append((t, i, tier, svc))
    events.sort()

    base_prio = {"interactive": 0, "planner": 1, "batch_eval": 2}
    aging_window_ms = 900.0

    now = 0.0
    idx = 0
    ready: list[tuple[float, int, float, str, float]] = []
    waits: dict[str, list[float]] = {"interactive": [], "planner": [], "batch_eval": []}
    ttfts: dict[str, list[float]] = {"interactive": [], "planner": [], "batch_eval": []}

    while idx < len(events) or ready:
        if not ready and idx < len(events):
            now = max(now, events[idx][0])
        while idx < len(events) and events[idx][0] <= now:
            arr, rid, tier, svc = events[idx]
            ready.append((float(base_prio[tier]), rid, arr, tier, svc))
            idx += 1

        if use_priority_aging:
            scored = []
            for _, rid, arr, tier, svc in ready:
                wait_ms = max(0.0, now - arr)
                eff = base_prio[tier] - (wait_ms / aging_window_ms)
                scored.append((eff, arr, rid, tier, svc))
            heapq.heapify(scored)
            _, arr, rid, tier, svc = heapq.heappop(scored)
            ready = [(float(base_prio[t]), r, a, t, s) for _, a, r, t, s in scored]
        else:
            ready.sort(key=lambda x: (x[2], x[1]))
            _, rid, arr, tier, svc = ready.pop(0)

        wait_ms = max(0.0, now - arr)
        now += svc
        waits[tier].append(wait_ms)
        ttfts[tier].append(wait_ms + svc)

    inter_pass = sum(1 for x in ttfts["interactive"] if x <= 500.0) / len(ttfts["interactive"]) * 100.0
    return SLOMetrics(
        scheduler="Priority+Aging" if use_priority_aging else "FIFO",
        interactive_p99_ms=_percentile(ttfts["interactive"], 99.0),
        interactive_slo_pass_pct=inter_pass,
        planner_p99_ms=_percentile(ttfts["planner"], 99.0),
        batch_max_wait_ms=max(waits["batch_eval"]),
        batch_p99_ms=_percentile(ttfts["batch_eval"], 99.0),
    )


def print_pause_scenario() -> None:
    print("=== Scenario 1: Tool Pause KV Retention Breakeven (Qwen3-32B BF16 KV, 40 GiB Pool) ===")
    print(
        f"{'CtxTok':>7} {'KV(MiB)':>8} {'Recomp':>8} {'PCIeRd':>8} "
        f"{'Keep=Rec':>9} {'Keep=Off':>9} {'@1.5s':<10} {'@5s':<13} {'@15s(NoOff)':<11}"
    )
    print("-" * 92)
    for ctx in (4096, 8192, 16384, 32768, 65536):
        r = calc_tool_pause_breakeven(ctx)
        print(
            f"{r.context_tokens:>7} {r.kv_mib:>8.1f} {r.recompute_ms:>6.1f}ms "
            f"{r.pcie_reload_ms:>6.1f}ms {r.keep_vs_recompute_s:>7.2f}s "
            f"{r.keep_vs_offload_s:>7.2f}s {r.best_at_1_5s:<10} "
            f"{r.best_at_5s:<13} {r.best_at_15s_no_offload:<11}"
        )


def print_route_scenario() -> None:
    print("\n=== Scenario 2: 8-Instance Cluster Routing (60 Agent Sessions x 6 Turns = 360 Reqs) ===")
    reqs = build_agent_workload(num_sessions=60, turns_per_session=6)
    print(
        f"{'Policy':<15} {'I/O':>5} {'Hit%':>7} {'Recomp%':>8} "
        f"{'P50(ms)':>8} {'P99(ms)':>8} {'Max/Avg':>8} {'CV':>6} {'Evict':>7} {'Req/s':>6}"
    )
    print("-" * 87)
    for pol in ("round_robin", "least_loaded", "prefix_only", "composite_epp"):
        m = simulate_cluster_routing(reqs, pol)
        print(
            f"{m.policy:<15} {m.avg_io_ratio:>4.1f}x {m.prefix_hit_rate * 100:>6.1f}% "
            f"{m.recomputed_token_ratio * 100:>7.1f}% {m.ttft_p50_ms:>8.1f} "
            f"{m.ttft_p99_ms:>8.1f} {m.max_load_ratio:>7.2f}x {m.load_cv:>6.2f} "
            f"{m.total_evictions:>7} {m.throughput_req_s:>6.2f}"
        )


def print_hotspot_scenario() -> None:
    print("\n=== Scenario 3: Sub-Agent Fan-Out Hotspot Storm (1 Parent + 24 Branches, 16k Prefix) ===")
    reqs = build_hotspot_fanout_workload(fanout_branches=24)
    print(
        f"{'Policy':<15} {'Hit%':>7} {'P50(ms)':>9} {'P99(ms)':>9} "
        f"{'Max/Avg':>8} {'LoadCV':>7} {'Req/s':>7}"
    )
    print("-" * 68)
    for pol in ("round_robin", "least_loaded", "prefix_only", "composite_epp"):
        m = simulate_cluster_routing(reqs, pol, hotspot_queue_cap=2)
        print(
            f"{m.policy:<15} {m.prefix_hit_rate * 100:>6.1f}% {m.ttft_p50_ms:>9.1f} "
            f"{m.ttft_p99_ms:>9.1f} {m.max_load_ratio:>7.2f}x {m.load_cv:>7.2f} "
            f"{m.throughput_req_s:>7.2f}"
        )


def print_slo_scenario() -> None:
    print("\n=== Scenario 4: Agent Multi-Tier SLO Scheduling (FIFO vs Priority+Aging) ===")
    print(
        f"{'Scheduler':<16} {'Inter-P99':>10} {'SLO<=500ms':>11} "
        f"{'Plan-P99':>10} {'BatchMaxW':>10} {'Batch-P99':>10}"
    )
    print("-" * 72)
    for use_prio in (False, True):
        s = simulate_slo_scheduling(use_prio)
        print(
            f"{s.scheduler:<16} {s.interactive_p99_ms:>8.1f}ms {s.interactive_slo_pass_pct:>10.1f}% "
            f"{s.planner_p99_ms:>8.1f}ms {s.batch_max_wait_ms:>8.1f}ms {s.batch_p99_ms:>8.1f}ms"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Agentic Serving & Prefix-Aware Cluster Routing simulator (CPU)."
    )
    parser.add_argument(
        "--scenario",
        choices=("all", "pause", "route", "hotspot", "slo"),
        default="all",
        help="Scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "pause"):
        print_pause_scenario()
    if args.scenario in ("all", "route"):
        print_route_scenario()
    if args.scenario in ("all", "hotspot"):
        print_hotspot_scenario()
    if args.scenario in ("all", "slo"):
        print_slo_scenario()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
