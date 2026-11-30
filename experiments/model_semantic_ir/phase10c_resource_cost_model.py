"""Phase 10c: Neural HLS Resource Allocation & Deterministic Cost Model.

Unifies exact static resource accounting (params, static_memory_bytes, FLOPs,
T8-certified reserved dead-lane capacity) across CPWL MLP and Transformer `tensor_graph`
synthesis and sequential partial re-synthesis, with explicit pre-synthesis feasibility
checking and zero silent truncation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SynthesisResourceCost:
    model_kind: str
    param_count: int
    activation_floats: int
    static_memory_bytes: int
    estimated_flops: int
    reserved_dead_lanes: int


@dataclass(frozen=True)
class ResourceBudget:
    max_memory_bytes: int | None = None
    max_params: int | None = None
    max_flops: int | None = None
    min_reserved_dead_lanes: int = 0

    def __post_init__(self) -> None:
        if self.max_memory_bytes is not None and self.max_memory_bytes < 0:
            raise ValueError("max_memory_bytes must be >= 0")
        if self.max_params is not None and self.max_params < 0:
            raise ValueError("max_params must be >= 0")
        if self.max_flops is not None and self.max_flops < 0:
            raise ValueError("max_flops must be >= 0")
        if self.min_reserved_dead_lanes < 0:
            raise ValueError("min_reserved_dead_lanes must be >= 0")


def estimate_cpwl_mlp_synthesis_cost(
    d_in: int,
    n_hinges: int,
    has_affine_base: bool = True,
    reserved_dead_lanes: int = 0,
) -> SynthesisResourceCost:
    """Exact resource cost for compiling a 1-layer CPWL SemanticIR into a ReLU MLP."""
    if d_in < 1 or n_hinges < 0 or reserved_dead_lanes < 0:
        raise ValueError(
            f"Invalid CPWL dims: d_in={d_in}, n_hinges={n_hinges}, dead={reserved_dead_lanes}"
        )
    affine_units = 2 if has_affine_base else 0
    hidden_dim = affine_units + n_hinges + reserved_dead_lanes
    # w1: [H, d_in], b1: [H], w2: [H], b2: [1]
    params = hidden_dim * d_in + hidden_dim + hidden_dim + 1
    # x: [d_in], pre/act: [H], out: [1]
    acts = d_in + hidden_dim + 1
    # FLOPs: H * (2 * d_in + 1) + 2 * H
    flops = hidden_dim * (2 * d_in + 3)
    return SynthesisResourceCost(
        model_kind="cpwl_1layer",
        param_count=params,
        activation_floats=acts,
        static_memory_bytes=(params + acts) * 8,
        estimated_flops=flops,
        reserved_dead_lanes=reserved_dead_lanes,
    )


def estimate_neir_v2_tensor_graph_cost(doc: dict[str, Any]) -> SynthesisResourceCost:
    """Exact static resource cost matching Rust `NeirV2Document::estimate_resource_cost`
    to the single byte and single FLOP."""
    if doc.get("ir_kind") != "tensor_graph":
        raise ValueError(f"Expected tensor_graph, got {doc.get('ir_kind')}")
    nodes = doc["body"]["nodes"]
    shapes: dict[str, list[int]] = {}
    params = 0
    acts = 0
    flops = 0

    for node in nodes:
        nid = node["id"]
        sh = [int(s) for s in node["shape"]]
        numel = 1
        for s in sh:
            numel *= s
        op = node["op"]["op"]
        if op == "constant":
            params += numel
        else:
            acts += numel

        if op == "mat_mul":
            sh_a = shapes[node["inputs"][0]]
            sh_b = shapes[node["inputs"][1]]
            m, k, n = sh_a[0], sh_a[1], sh_b[1]
            flops += 2 * m * k * n
        elif op in ("add", "mul", "scale", "activation"):
            flops += numel
        elif op in ("layer_norm", "rms_norm", "softmax"):
            flops += 5 * numel
        elif op in ("scaled_dot_product_attention", "causal_scaled_dot_product_attention"):
            sh_q = shapes[node["inputs"][0]]
            sh_k = shapes[node["inputs"][1]]
            sh_v = shapes[node["inputs"][2]]
            sq, dk, sk, dv = sh_q[0], sh_q[1], sh_k[0], sh_v[1]
            flops += 2 * sq * sk * dk + 5 * sq * sk + 2 * sq * sk * dv
        shapes[nid] = sh

    return SynthesisResourceCost(
        model_kind="tensor_graph",
        param_count=params,
        activation_floats=acts,
        static_memory_bytes=(params + acts) * 8,
        estimated_flops=flops,
        reserved_dead_lanes=0,
    )


def check_budget_feasibility(cost: SynthesisResourceCost, budget: ResourceBudget) -> dict[str, Any]:
    """Deterministic pre-synthesis feasibility checker (explicit violation diagnostics)."""
    violations: list[str] = []
    if budget.max_memory_bytes is not None and cost.static_memory_bytes > budget.max_memory_bytes:
        violations.append(
            f"memory_exceeded: required={cost.static_memory_bytes} B > budget={budget.max_memory_bytes} B"
        )
    if budget.max_params is not None and cost.param_count > budget.max_params:
        violations.append(
            f"params_exceeded: required={cost.param_count} > budget={budget.max_params}"
        )
    if budget.max_flops is not None and cost.estimated_flops > budget.max_flops:
        violations.append(
            f"flops_exceeded: required={cost.estimated_flops} > budget={budget.max_flops}"
        )
    if cost.reserved_dead_lanes < budget.min_reserved_dead_lanes:
        violations.append(
            f"dead_lanes_insufficient: available={cost.reserved_dead_lanes} < required={budget.min_reserved_dead_lanes}"
        )
    return {
        "feasible": len(violations) == 0,
        "violations": violations,
        "headroom_memory_bytes": (
            budget.max_memory_bytes - cost.static_memory_bytes
            if budget.max_memory_bytes is not None
            else None
        ),
    }


def plan_sequential_dead_lane_allocations(
    initial_dead_lanes: int, edit_ops: list[str]
) -> dict[str, Any]:
    """Statically simulates dead-lane consumption across a sequence of partial re-synthesis edits.
    - 'direct_bundle_patch': consumes 0 dead lanes
    - 'certified_dead_alloc': consumes 1 dead lane (rejected explicitly on exhaustion)."""
    if initial_dead_lanes < 0:
        raise ValueError(f"initial_dead_lanes must be >= 0, got {initial_dead_lanes}")
    rem = initial_dead_lanes
    trace: list[dict[str, Any]] = []
    exhausted_at: int | None = None
    for idx, op in enumerate(edit_ops):
        if op == "direct_bundle_patch":
            trace.append({"step": idx, "op": op, "accepted": True, "remaining_dead_lanes": rem})
        elif op == "certified_dead_alloc":
            if rem >= 1:
                rem -= 1
                trace.append({"step": idx, "op": op, "accepted": True, "remaining_dead_lanes": rem})
            else:
                exhausted_at = idx
                trace.append(
                    {
                        "step": idx,
                        "op": op,
                        "accepted": False,
                        "remaining_dead_lanes": 0,
                        "reason": "dead_lane_exhausted",
                    }
                )
                break
        else:
            raise ValueError(f"Unsupported edit op `{op}`")
    return {
        "initial_dead_lanes": initial_dead_lanes,
        "final_remaining_dead_lanes": rem,
        "all_accepted": exhausted_at is None,
        "exhausted_at_step": exhausted_at,
        "trace": trace,
    }
