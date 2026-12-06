"""Unused FFN slot pool management, 64-aligned pool expansion, and spherical cosine separation helpers.

Provides low-level slot allocation primitives shared by the static module linker,
stateful attention latch builder, and bundle auditor.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bundle_runtime import FastF32CausalLM  # noqa: E402
from phase8b_multilayer_causal_lm import MultiLayerCausalTransformerLM  # noqa: E402


def _spherical_max_safe_cosine(tau1: float, tau2: float) -> float:
    """Theorem T68 spherical Cauchy-Schwarz disjointness threshold on unit ball ||z||_2 <= 1."""
    s1 = float(np.sqrt(max(0.0, 1.0 - tau1 * tau1)))
    s2 = float(np.sqrt(max(0.0, 1.0 - tau2 * tau2)))
    return float(tau1 * tau2 - s1 * s2)


def _find_free_final_dead_lanes(
    model: MultiLayerCausalTransformerLM, allocated_lanes: set[int]
) -> list[int]:
    lay = model.layers[-1]
    free: list[int] = []
    for idx in range(lay.d_ff):
        if idx in allocated_lanes:
            continue
        if (
            float(np.max(np.abs(lay.w_1[:, idx]))) == 0.0
            and float(np.max(np.abs(lay.w_2[idx, :]))) == 0.0
            and float(lay.b_1[idx]) <= 0.0
        ):
            free.append(idx)
    return free


def _append_reserved_dead_lane_all_layers(model: MultiLayerCausalTransformerLM) -> int:
    """Appends 1 canonical dead FFN lane (w1=0, b1=-50, w2=0) across all layers (zero output change)."""
    new_idx = model.d_ff
    for lay in model.layers:
        lay.w_1 = np.concatenate([lay.w_1, np.zeros((lay.d_model, 1), dtype=np.float64)], axis=1)
        lay.b_1 = np.concatenate([lay.b_1, np.asarray([-50.0], dtype=np.float64)], axis=0)
        lay.w_2 = np.concatenate([lay.w_2, np.zeros((1, lay.d_model), dtype=np.float64)], axis=0)
        lay.d_ff += 1
    model.d_ff += 1
    return new_idx


def _find_free_f32_dead_lanes(
    m: FastF32CausalLM, used_lanes: set[int], layer_idx: int = -1
) -> list[int]:
    lay = m.layers[layer_idx]
    free: list[int] = []
    for idx in range(lay.w_1.shape[1]):
        if idx in used_lanes:
            continue
        if (
            float(np.max(np.abs(lay.w_1[:, idx]))) == 0.0
            and float(np.max(np.abs(lay.w_2[idx, :]))) == 0.0
            and float(lay.b_1[idx]) <= 0.0
        ):
            free.append(idx)
    return free


def _expand_f32_dead_pool_layer(
    m: FastF32CausalLM, layer_idx: int, extra_lanes: int
) -> list[int]:
    """Appends `extra_lanes` canonical dead FFN lanes (`w1=0, b1=-50, w2=0`) to ONE layer only.

    Leaving untouched layers at their original `d_ff` cuts memory and FLOP overhead by ~6x-10x
    at 50-100 skills while keeping `0.0` exact contribution on every added lane.
    """
    if extra_lanes <= 0:
        return []
    li = layer_idx if layer_idx >= 0 else (m.n_layers + layer_idx)
    lay = m.layers[li]
    start = int(lay.w_1.shape[1])
    lay.w_1 = np.concatenate(
        [lay.w_1, np.zeros((m.d_model, extra_lanes), dtype=np.float32)], axis=1
    )
    lay.b_1 = np.concatenate(
        [lay.b_1, np.full((extra_lanes,), -50.0, dtype=np.float32)], axis=0
    )
    lay.w_2 = np.concatenate(
        [lay.w_2, np.zeros((extra_lanes, m.d_model), dtype=np.float32)], axis=0
    )
    m.layer_d_ff[li] = start + extra_lanes
    m.d_ff = int(m.layer_d_ff[-1])
    return list(range(start, start + extra_lanes))


def _expand_f32_dead_pool(m: FastF32CausalLM, extra_lanes: int) -> list[int]:
    """Appends `extra_lanes` canonical dead FFN lanes (`w1=0, b1=-50, w2=0`) across all layers."""
    if extra_lanes <= 0:
        return []
    out: list[int] = []
    for li in range(m.n_layers):
        out = _expand_f32_dead_pool_layer(m, li, extra_lanes)
    return out


def _collect_used_lanes_by_layer(
    m: FastF32CausalLM,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> dict[int, set[int]]:
    used: dict[int, set[int]] = {li: set() for li in range(m.n_layers)}
    final_li = m.n_layers - 1
    for s in skills:
        used[final_li].add(int(s["lane_idx"]))
    for ph in phrases:
        used[final_li].update(int(l) for l in ph["lanes"])
    for pp in pipelines:
        used[int(pp["detector_layer"])].update(int(l) for l in pp["detector_lanes"])
        used[int(pp["generator_layer"])].update(int(l) for l in pp["generator_lanes"])
        if pp.get("multiturn_detector_layer") is not None and pp.get("multiturn_detector_lanes"):
            used[int(pp["multiturn_detector_layer"])].update(int(l) for l in pp["multiturn_detector_lanes"])
    return used


def _ensure_free_lanes_on_layer(
    m: FastF32CausalLM,
    used_lanes: set[int],
    needed: int,
    layer_idx: int,
    align_pool_multiple: int = 64,
    per_layer: bool = True,
) -> tuple[list[int], bool]:
    li = layer_idx if layer_idx >= 0 else (m.n_layers + layer_idx)
    free = _find_free_f32_dead_lanes(m, used_lanes, layer_idx=li)
    expanded = False
    if len(free) < needed:
        deficit = needed - len(free)
        cur_dff = int(m.layer_d_ff[li])
        if align_pool_multiple > 1:
            target_d_ff = (
                (cur_dff + deficit + align_pool_multiple - 1) // align_pool_multiple
            ) * align_pool_multiple
            extra = target_d_ff - cur_dff
        else:
            extra = deficit
        if per_layer:
            free.extend(_expand_f32_dead_pool_layer(m, li, extra))
        else:
            free.extend(_expand_f32_dead_pool(m, extra))
        expanded = True
    return free[:needed], expanded


def _collect_existing_keys_on_layer(
    layer_idx: int,
    n_layers: int,
    skills: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    pipelines: list[dict[str, Any]],
) -> list[tuple[str, float, np.ndarray]]:
    keys: list[tuple[str, float, np.ndarray]] = []
    if layer_idx == n_layers - 1:
        for s in skills:
            keys.append(
                (s["symbol"], float(s["cosine_threshold"]), np.asarray(s["trigger_unit_key"], dtype=np.float64))
            )
        for ph in phrases:
            for st in ph.get("steps", []):
                keys.append(
                    (ph["symbol"], float(st["threshold"]), np.asarray(st["unit_key"], dtype=np.float64))
                )
    for pp in pipelines:
        if int(pp["detector_layer"]) == layer_idx:
            for st in pp.get("detector_steps", []):
                keys.append(
                    (pp["symbol"], float(st["tau_low"]), np.asarray(st["unit_key"], dtype=np.float64))
                )
        if int(pp["generator_layer"]) == layer_idx:
            for st in pp.get("generator_steps", []):
                keys.append(
                    (pp["symbol"], float(st["threshold"]), np.asarray(st["unit_key"], dtype=np.float64))
                )
    return keys
