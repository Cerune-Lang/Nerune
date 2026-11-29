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

-- Machine-checked Counterexamples
#print axioms NeruneVerify.ood_dead_wakeup_counterexample
#print axioms NeruneVerify.non_isolated_chain_leakage_counterexample
#print axioms NeruneVerify.naive_zero_margin_roundoff_counterexample
