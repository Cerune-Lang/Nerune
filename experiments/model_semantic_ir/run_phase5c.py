"""Run Phase 5c: Depth scaling (L = 1, 2, 3, 4 hidden layers) & deep dead-channel routing.

Saves unrounded float64 observations to observations_phase5c.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from phase5a_noisy_curved import sample_ood_shell_nd
from phase5c_deep_layers import (
    DeepReLUMLP,
    apply_deep_dead_channel_chain,
    apply_deep_ft_replay,
    apply_deep_readout_only,
    apply_deep_symmetry,
    audit_deep_ibp_and_regions,
    canonicalize_deep_mlp,
    evaluate_deep_on_frozen,
    freeze_deep_eib,
    make_2d_tasks_for_depth,
    score_layer1_alignment,
    train_deep_relu_mlp,
)


def main() -> None:
    print("=== Running Phase 5c: Depth Scaling (L = 1, 2, 3, 4) & Deep Dead-Channel Routing ===")
    tasks = make_2d_tasks_for_depth()
    depths = [1, 2, 3, 4]
    width = 8
    seeds = [5501, 5502, 5503]

    X_probe = np.random.default_rng(20265501).uniform(-1.0, 1.0, size=(4096, 2))
    X_id = np.random.default_rng(20265502).uniform(-1.0, 1.0, size=(3000, 2))
    X_ood = sample_ood_shell_nd(3000, d=2, seed=20265503)

    task_records: list[dict[str, Any]] = []
    for t_idx, task in enumerate(tasks):
        by_depth: list[dict[str, Any]] = []
        for L in depths:
            dims = [2] + [width] * L + [1]
            runs: list[dict[str, Any]] = []
            for seed in seeds:
                model, train_info = train_deep_relu_mlp(
                    oracle_fn=task["oracle_fn"],
                    layer_dims=dims,
                    seed=seed + L * 50 + t_idx * 300,
                )

                # 1. L-layer symmetry canonicalization audit
                sym_rng = np.random.default_rng(seed + L * 777)
                perms = [sym_rng.permutation(width) for _ in range(L)]
                scales = [sym_rng.uniform(0.5, 2.2, size=(width,)) for _ in range(L)]
                m_sym = apply_deep_symmetry(model, perms, scales)
                c1 = canonicalize_deep_mlp(model)
                c2 = canonicalize_deep_mlp(m_sym)
                sym_out_diff = float(np.max(np.abs(c1.forward(X_id) - c2.forward(X_id))))
                sym_param_diff = float(
                    max(
                        max(float(np.max(np.abs(W1 - W2))), float(np.max(np.abs(b1 - b2))))
                        for W1, W2, b1, b2 in zip(c1.weights, c2.weights, c1.biases, c2.biases)
                    )
                )

                # 2. IBP dead certification vs empirical unfired + independent region table
                audit = audit_deep_ibp_and_regions(model, X_probe, X_id, domain_radius=1.0)
                l1_align = score_layer1_alignment(model, task["true_normals"], task["true_offsets"])

                # 3. Pre-frozen (E, I, B) write-back comparison (ID & OOD)
                n_ed = task["edit_normal"]
                c_ed = task["edit_offset"]
                ds_ed = task["delta_slope"]
                f_id = freeze_deep_eib(model, n_ed, c_ed, ds_ed, X_id)
                f_ood = freeze_deep_eib(model, n_ed, c_ed, ds_ed, X_ood)

                # 3a. Natural IBP dead-channel chain
                m_chain, meta_chain = apply_deep_dead_channel_chain(
                    model, audit["ibp_dead_per_layer"], n_ed, c_ed, ds_ed
                )
                r_chain_id = evaluate_deep_on_frozen(model, m_chain, f_id) if m_chain is not None else None
                r_chain_ood = evaluate_deep_on_frozen(model, m_chain, f_ood) if m_chain is not None else None

                # 3b. Reserved-channel architectural test (+1 spare IBP-dead unit per layer,
                #     testing whether intentional dead-channel capacity scales cleanly across L=1..4)
                aug_weights: list[np.ndarray] = []
                aug_biases: list[np.ndarray] = []
                for l in range(L):
                    W = model.weights[l]
                    b = model.biases[l]
                    if l == 0:
                        W_new = np.vstack([W, np.zeros((1, W.shape[1]), dtype=np.float64)])
                    else:
                        W_new = np.zeros((W.shape[0] + 1, W.shape[1] + 1), dtype=np.float64)
                        W_new[: W.shape[0], : W.shape[1]] = W
                    b_new = np.concatenate([b, np.array([-50.0], dtype=np.float64)])
                    aug_weights.append(W_new)
                    aug_biases.append(b_new)
                W_last = np.hstack([model.weights[L], np.zeros((1, 1), dtype=np.float64)])
                aug_weights.append(W_last)
                aug_biases.append(model.biases[L].copy())
                m_reserved = DeepReLUMLP(aug_weights, aug_biases)
                res_dead = [[width] for _ in range(L)]
                m_res_ed, meta_res_ed = apply_deep_dead_channel_chain(
                    m_reserved, res_dead, n_ed, c_ed, ds_ed
                )
                assert m_res_ed is not None
                r_res_id = evaluate_deep_on_frozen(m_reserved, m_res_ed, f_id)
                r_res_ood = evaluate_deep_on_frozen(m_reserved, m_res_ed, f_ood)

                # 3c. Readout-only (last layer closed-form ridge)
                m_ro, meta_ro = apply_deep_readout_only(
                    model, n_ed, c_ed, ds_ed, anchor_seed=888100 + seed + L * 10
                )
                r_ro_id = evaluate_deep_on_frozen(model, m_ro, f_id)
                r_ro_ood = evaluate_deep_on_frozen(model, m_ro, f_ood)

                # 3d. Full-network FT with replay
                m_ft, meta_ft = apply_deep_ft_replay(
                    model, n_ed, c_ed, ds_ed, data_seed=888500 + seed + L * 10
                )
                r_ft_id = evaluate_deep_on_frozen(model, m_ft, f_id)
                r_ft_ood = evaluate_deep_on_frozen(model, m_ft, f_ood)

                runs.append(
                    {
                        "seed": seed,
                        "train_info": train_info,
                        "sym_out_diff": sym_out_diff,
                        "sym_param_diff": sym_param_diff,
                        "audit": audit,
                        "l1_alignment": l1_align,
                        "natural_dead_chain": {
                            "meta": meta_chain,
                            "id": r_chain_id,
                            "ood": r_chain_ood,
                        },
                        "reserved_dead_chain": {
                            "meta": meta_res_ed,
                            "id": r_res_id,
                            "ood": r_res_ood,
                        },
                        "readout_only": {"meta": meta_ro, "id": r_ro_id, "ood": r_ro_ood},
                        "ft_with_replay": {"meta": meta_ft, "id": r_ft_id, "ood": r_ft_ood},
                    }
                )

            nat_appl = [r for r in runs if r["natural_dead_chain"]["id"] is not None]
            total_ibp_dead = int(
                sum(ls["ibp_certified_dead"] for r in runs for ls in r["audit"]["layer_dead_stats"])
            )
            total_emp_unfired = int(
                sum(ls["empirically_unfired"] for r in runs for ls in r["audit"]["layer_dead_stats"])
            )
            total_gap = int(
                sum(ls["ibp_relaxation_gap"] for r in runs for ls in r["audit"]["layer_dead_stats"])
            )
            summary = {
                "task_name": task["name"],
                "depth_L": L,
                "mean_val_mae": float(np.mean([r["train_info"]["val_mae"] for r in runs])),
                "max_sym_out_diff": float(max(r["sym_out_diff"] for r in runs)),
                "ibp_sound_violations": int(sum(r["audit"]["ibp_sound_violations"] for r in runs)),
                "mean_observed_regions": float(
                    np.mean([r["audit"]["num_probe_observed_regions"] for r in runs])
                ),
                "max_observed_regions": int(
                    max(r["audit"]["num_probe_observed_regions"] for r in runs)
                ),
                "mean_unknown_region_rate": float(
                    np.mean([r["audit"]["unknown_region_rate"] for r in runs])
                ),
                "max_unknown_region_rate": float(
                    max(r["audit"]["unknown_region_rate"] for r in runs)
                ),
                "mean_l1_recall": float(np.mean([r["l1_alignment"]["l1_recall"] for r in runs])),
                "total_ibp_certified_dead": total_ibp_dead,
                "total_empirically_unfired": total_emp_unfired,
                "total_ibp_relaxation_gap": total_gap,
                "natural_dead_chain_applicable": len(nat_appl),
                "natural_dead_chain_id_pass": int(
                    sum(1 for r in nat_appl if r["natural_dead_chain"]["id"]["passed"])
                ),
                "natural_dead_chain_ood_pass": int(
                    sum(1 for r in nat_appl if r["natural_dead_chain"]["ood"]["passed"])
                ),
                "reserved_dead_chain_id_pass": int(
                    sum(1 for r in runs if r["reserved_dead_chain"]["id"]["passed"])
                ),
                "reserved_dead_chain_ood_pass": int(
                    sum(1 for r in runs if r["reserved_dead_chain"]["ood"]["passed"])
                ),
                "reserved_dead_chain_max_ood_mae_I": float(
                    max(r["reserved_dead_chain"]["ood"]["mae_I"]["value"] for r in runs)
                ),
                "readout_id_pass": int(sum(1 for r in runs if r["readout_only"]["id"]["passed"])),
                "readout_ood_pass": int(sum(1 for r in runs if r["readout_only"]["ood"]["passed"])),
                "ft_id_pass": int(sum(1 for r in runs if r["ft_with_replay"]["id"]["passed"])),
                "ft_ood_pass": int(sum(1 for r in runs if r["ft_with_replay"]["ood"]["passed"])),
                "ft_mean_ood_mae_I": float(
                    np.mean([r["ft_with_replay"]["ood"]["mae_I"]["value"] for r in runs])
                ),
            }
            print(
                f"[{task['name']:19s} L={L}] val={summary['mean_val_mae']:.4f} "
                f"reg={summary['mean_observed_regions']:6.1f} "
                f"unk={summary['mean_unknown_region_rate']*100:5.2f}% "
                f"L1Rec={summary['mean_l1_recall']:.2f} "
                f"IBPdead={total_ibp_dead}/emp={total_emp_unfired}(gap={total_gap}) "
                f"NatChain={summary['natural_dead_chain_id_pass']}/{summary['natural_dead_chain_applicable']} "
                f"ResChain={summary['reserved_dead_chain_id_pass']}/3(OOD_I={summary['reserved_dead_chain_max_ood_mae_I']:.1e}) "
                f"RO={summary['readout_id_pass']}/3(OOD={summary['readout_ood_pass']}/3) "
                f"FT={summary['ft_id_pass']}/3(OOD={summary['ft_ood_pass']}/3)"
            )
            by_depth.append({"summary": summary, "runs": runs})
        task_records.append({"task_name": task["name"], "by_depth": by_depth})

    out = {
        "phase": "5c_deep_compositional_layers",
        "tasks": task_records,
    }
    out_path = Path(__file__).parent / "observations_phase5c.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved unrounded observations to {out_path}")


if __name__ == "__main__":
    main()
