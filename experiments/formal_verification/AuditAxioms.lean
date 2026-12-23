import NeruneVerify

-- Axiom audit for all NeruneVerify theorems and counterexamples.
-- Every theorem must depend ONLY on standard Lean 4 kernel axioms
-- (empty, `propext`, `Classical.choice`, `Quot.sound`) and NEVER on `sorryAx` or custom axioms.

-- Priority #1 & #2: Semantic Preservation (HIR/IR -> NN & NN -> IR)
#print axioms NeruneVerify.lower_ir_to_mlp_exact
#print axioms NeruneVerify.unit_positive_scale_invariant
#print axioms NeruneVerify.dead_unit_eval_zero
#print axioms NeruneVerify.constant_active_unit_eval
#print axioms NeruneVerify.always_on_unit_eval
#print axioms NeruneVerify.zero_output_unit_eval
#print axioms NeruneVerify.nested_2layer_skip_exact

-- Priority #3 & #5: Dead-Unit / Deep Chain Certification, IBP & Rounding Safety Margin
#print axioms NeruneVerify.ibp_dense_relu_sound
#print axioms NeruneVerify.ibp_dead_unit_sound
#print axioms NeruneVerify.deep_chain_step_sound
#print axioms NeruneVerify.deep_chain_readout_exact
#print axioms NeruneVerify.rounded_dead_cert_margin_sound

-- Priority #4: Partial Compilation Edit Contract (E / I / B)
#print axioms NeruneVerify.direct_bundle_patch_eib_exact
#print axioms NeruneVerify.certified_dead_alloc_eib_exact
#print axioms NeruneVerify.deleted_hinge_cancel_exact

-- Priority #6: Smooth Activation Symmetry & Quasi-Dead Error Upper Bounds
#print axioms NeruneVerify.odd_gate_linear_gap_symmetry
#print axioms NeruneVerify.smooth_quasi_dead_patch_i_bound_sound
#print axioms NeruneVerify.smooth_quasi_dead_patch_e_bound_sound

-- Phase 6a & 6b: Transformer Circuits, Multi-Head Causal Attention & Counterexamples
#print axioms NeruneVerify.ov_bilinear_gauge_invariant
#print axioms NeruneVerify.qk_bilinear_gauge_invariant
#print axioms NeruneVerify.residual_ffn_dead_lane_eib_exact
#print axioms NeruneVerify.mha_head_swap_invariant
#print axioms NeruneVerify.causal_prefix_invariant
#print axioms NeruneVerify.reserved_dead_head_additive_isolation
#print axioms NeruneVerify.layernorm_eps_breaks_scale_invariance_counterexample
#print axioms NeruneVerify.layernorm_cross_coordinate_coupling_counterexample
#print axioms NeruneVerify.unmasked_future_token_leakage_counterexample

-- Phase 7a: VAE Latent Symmetries, Collapsed Channels, Reparameterization & CE7
#print axioms NeruneVerify.vae_orthogonal_latent_gauge_invariant
#print axioms NeruneVerify.vae_collapsed_latent_channel_zero_contrib
#print axioms NeruneVerify.vae_reparam_deterministic_zero_noise
#print axioms NeruneVerify.vae_kl_quadratic_nonneg_core
#print axioms NeruneVerify.anisotropic_diagonal_sigma_breaks_orthogonal_symmetry

-- Phase 7b: GAN Equilibrium, Composition Invariance, Dirac-GAN Instability & CE8
#print axioms NeruneVerify.gan_equilibrium_discriminator_half
#print axioms NeruneVerify.gan_generator_dead_lane_preserves_discriminator
#print axioms NeruneVerify.dirac_gan_simultaneous_gda_radius_expansion
#print axioms NeruneVerify.dirac_gan_divergence_counterexample

-- Phase 7c: Diffusion (DDPM / DDIM) Recovery, Step Invariant, Error Amplification & CE9
#print axioms NeruneVerify.ddim_exact_x0_recovery
#print axioms NeruneVerify.ddim_exact_step_invariant
#print axioms NeruneVerify.ddim_x0_error_amplification_exact
#print axioms NeruneVerify.ddim_high_noise_error_amplification_counterexample

-- Phase 8a: Trained Causal Transformer LM Contract & CE10
#print axioms NeruneVerify.lm_head_logit_shift_invariance
#print axioms NeruneVerify.trained_residual_dead_lane_lm_head_isolation
#print axioms NeruneVerify.final_layernorm_cross_vocab_coupling_counterexample

-- Phase 8b: Multi-Layer Causal Transformer Composition, Final-Layer Isolation & CE11
#print axioms NeruneVerify.multilayer_causal_prefix_invariant
#print axioms NeruneVerify.final_layer_dead_lane_isolated_from_earlier_layers
#print axioms NeruneVerify.intermediate_layer_edit_propagates_to_future_via_attention

-- Phase 9a & 9b: High-Level Semantic IR via Causal Abstraction, DAS Subspace & CE12
#print axioms NeruneVerify.causal_abstraction_interchange_sound
#print axioms NeruneVerify.orthogonal_subspace_interchange_sound
#print axioms NeruneVerify.unaligned_abstraction_interchange_failure_counterexample

-- Phase 10c: Neural HLS Resource Budget Monotonicity & Dead-Lane Conservation
#print axioms NeruneVerify.resource_budget_monotonicity
#print axioms NeruneVerify.dead_lane_allocation_conservation_and_exhaustion

-- Phase 10d: Neural HLS Budget-Guarded High-Level Synthesis Soundness
#print axioms NeruneVerify.synthesized_associative_recall_exact
#print axioms NeruneVerify.budget_guarded_synthesis_sound

-- Phase 10e: Neural HLS Reverse Synthesis, Semantic Equivalence Checking & Causal Refusal
#print axioms NeruneVerify.reverse_synthesis_sec_sound
#print axioms NeruneVerify.sec_rejects_non_causal_memorizer

-- Phase 10f: Neural HLS Algorithm-Level Partial Re-Synthesis E/I Exactness
#print axioms NeruneVerify.key_remap_partial_resynth_eib_exact
#print axioms NeruneVerify.final_layer_dead_lane_override_eib_exact

-- Phase 10g: Neural HLS Cross-Model Semantic Transfer & LayerNorm Orthogonal Equivariance
#print axioms NeruneVerify.layernorm_mean_preserving_orthogonal_equivariance
#print axioms NeruneVerify.cross_model_semantic_transfer_sound

-- Phase 10h: Integrated End-to-End Neural HLS Pipeline Soundness, Fail-Closed Safety & Rounding Bridge
#print axioms NeruneVerify.neural_hls_end_to_end_pipeline_sound
#print axioms NeruneVerify.neural_hls_pipeline_fail_closed
#print axioms NeruneVerify.f64_rounding_margin_preserves_partial_resynth_invariant

-- Phase 11b: Tokenizer Semantics (Byte Round-Trip, BPE Preservation/Termination, Invalid ID Rejection)
#print axioms NeruneVerify.byte_tokenizer_roundtrip_exact
#print axioms NeruneVerify.bpe_merge_step_preserves_decode_and_terminates
#print axioms NeruneVerify.bpe_multi_pass_decode_exact
#print axioms NeruneVerify.tokenizer_rejects_invalid_token_id

-- Phase 11d: Autoregressive Generation & Persistent KV-Cache Stop Contracts
#print axioms NeruneVerify.kv_cache_incremental_prefix_and_memory_bound
#print axioms NeruneVerify.autoregressive_stop_contract_bounded_and_eos_halts

-- Phase 11e: Natural-Language Semantic Extraction (Probe vs Causal IIA Separation & Text Composition)
#print axioms NeruneVerify.correlation_probe_does_not_imply_causal_iia
#print axioms NeruneVerify.text_level_causal_abstraction_sound

-- Phase 11f: Natural-Language Partial Re-Synthesis (4-Layer Preservation Hierarchy & Override E/I/B)
#print axioms NeruneVerify.four_layer_preservation_hierarchy
#print axioms NeruneVerify.string_override_eib_boundary_sound

-- Phase 11g: Cross-Tokenizer String-Level SEC & Boundary-Fusion Counterexample
#print axioms NeruneVerify.cross_tokenizer_string_sec_sound
#print axioms NeruneVerify.boundary_fusion_breaks_fixed_slot_length

-- Phase 11h: End-to-End Natural-Language Neural HLS Integrated Soundness & Fail-Closed Safety
#print axioms NeruneVerify.natural_language_hls_end_to_end_sound
#print axioms NeruneVerify.natural_language_hls_fail_closed

-- Neural Linker, Semantic Allocator & NABI Latch/SR-Latch (T64–T72)
#print axioms NeruneVerify.neural_linker_disjoint_composition_sound
#print axioms NeruneVerify.semantic_deallocate_exact_restoration
#print axioms NeruneVerify.orthogonal_basis_relocation_preserves_plane
#print axioms NeruneVerify.analytic_farkas_l1_disjoint_planes_sound
#print axioms NeruneVerify.spherical_triggers_disjoint_sound
#print axioms NeruneVerify.serial_pipeline_layer_composition_sound
#print axioms NeruneVerify.bos_sink_latch_sound
#print axioms NeruneVerify.sr_latch_turn_reset_sound
#print axioms NeruneVerify.recency_clock_sr_latch_sound

-- Machine-checked Counterexamples
#print axioms NeruneVerify.ood_dead_wakeup_counterexample
#print axioms NeruneVerify.non_isolated_chain_leakage_counterexample
#print axioms NeruneVerify.naive_zero_margin_roundoff_counterexample

-- Pillars 1–4 Foundational Theory & Semantics H2–H6 Bounds & Counterexamples
#print axioms NeruneVerify.two_stage_diagonal_disturbance_bound
#print axioms NeruneVerify.unconstrained_geom_mean_outlier_counterexample
#print axioms NeruneVerify.homogeneous_gate_nonpos_scale_invariant
#print axioms NeruneVerify.rmsnorm_jacobian_radial_null
#print axioms NeruneVerify.additive_bias_norm_spike_counterexample
#print axioms NeruneVerify.bus_latch_linear_value_leak_exact
#print axioms NeruneVerify.bus_latch_zero_rail_sink_bound
#print axioms NeruneVerify.self_cancelling_decoy_zero_residual_delta
#print axioms NeruneVerify.logit_shift_gauge_preserves_margin
#print axioms NeruneVerify.approx_s2_residual_monotonicity
#print axioms NeruneVerify.approx_s2_residual_additive_bound
#print axioms NeruneVerify.orthogonal_rank1_interventions_commute
#print axioms NeruneVerify.oblique_rank1_interventions_noncommute_counterexample
#print axioms NeruneVerify.two_hop_bridge_substitution_exact
#print axioms NeruneVerify.unseen_entity_orthogonal_subspace_zero_patch
#print axioms NeruneVerify.rayleigh_causal_vs_nuisance_cross_bound
#print axioms NeruneVerify.novel_compositional_flip_witness

-- Model Semantic IR & Bidirectional Differential Verification (T86–T91, CE17–CE19)
#print axioms NeruneVerify.arbitrary_depth_skip_passthrough_exact
#print axioms NeruneVerify.diff_ibp_relu_sound
#print axioms NeruneVerify.sism_scaled_relu_residual_sound
#print axioms NeruneVerify.margin_certified_top1_equivalence
#print axioms NeruneVerify.tropical_max_affine_relu_decomp
#print axioms NeruneVerify.alphaedit_nullspace_exact_preservation
#print axioms NeruneVerify.naive_independent_ibp_wrapping_counterexample
#print axioms NeruneVerify.deep_relu_hidden_symmetry_counterexample
#print axioms NeruneVerify.nullspace_ood_leakage_counterexample

-- Smooth Activation & Read-Only SwiGLU Overlay Differential Verification (T92–T95, CE20)
#print axioms NeruneVerify.mvt_coupled_smooth_diff_ibp_sound
#print axioms NeruneVerify.mvt_centered_linear_diff_zonotope_sound
#print axioms NeruneVerify.readonly_swiglu_overlay_exact_cancellation_and_bound
#print axioms NeruneVerify.homogeneous_swiglu_norm_spike_tail_contraction
#print axioms NeruneVerify.relu_unit_slope_unsound_for_smooth_activations_counterexample

-- Looped / Recurrent-Depth Transformer & Verified-iWSP (T96–T100, CE21–CE22)
#print axioms NeruneVerify.looped_perturbation_geometric_bound
#print axioms NeruneVerify.looped_contraction_uniform_bound
#print axioms NeruneVerify.looped_residual_step_lipschitz_sound
#print axioms NeruneVerify.looped_exit_gate_error_bound
#print axioms NeruneVerify.looped_input_injection_exact_preservation
#print axioms NeruneVerify.looped_unscaled_residual_exponential_blowup_counterexample
#print axioms NeruneVerify.iwsp_finite_grid_overfit_continuous_refutation_counterexample

-- Semantic-IR Equivalence Simplification, Two-Tier IR & Predicted Counterexamples (T101–T108, CE23–CE27)
#print axioms NeruneVerify.clipped_relu_exact_depth_collapse
#print axioms NeruneVerify.shifted_relu_exact_depth_collapse
#print axioms NeruneVerify.hat_ridge_exact_depth_collapse
#print axioms NeruneVerify.hemisphere_flip_relu_exact
#print axioms NeruneVerify.collinear_bundle_merge_and_cancel_exact
#print axioms NeruneVerify.rewrite_and_certify_triangle_sound
#print axioms NeruneVerify.parameterized_zero_offset_slot_exact
#print axioms NeruneVerify.two_tier_eval_param_roundtrip_sound
#print axioms NeruneVerify.zero_offset_elision_freezes_knot_counterexample
#print axioms NeruneVerify.cancelled_knot_bloat_and_zonotope_overapprox_counterexample
#print axioms NeruneVerify.cross_norm_s1_additive_transfer_vs_s2_homogeneous_counterexample
#print axioms NeruneVerify.elastic_depth_loop_aliasing_divergence_counterexample
#print axioms NeruneVerify.cegis_local_patch_complexity_inflation_counterexample

-- Cycle 3: HI-SISM, VarPro Active-Set Elimination, Multi-Branch SwiGLU Cone & Deflation (T109–T112, CE28–CE29)
#print axioms NeruneVerify.hi_sism_antiparallel_relu_residual_sound
#print axioms NeruneVerify.varpro_active_set_affine_elimination_exact
#print axioms NeruneVerify.multibranch_swiglu_negative_cone_margin_contraction
#print axioms NeruneVerify.sequential_orthogonal_deflation_preserves_remaining_factors
#print axioms NeruneVerify.multibranch_cone_widening_ood_spillover_counterexample
#print axioms NeruneVerify.nuisance_variance_dominates_blind_deflation_pc1_counterexample
