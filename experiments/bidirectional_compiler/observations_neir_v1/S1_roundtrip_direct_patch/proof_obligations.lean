import NeruneVerify

/-!
# Generated Nerune Observation Proof Obligations (`S1_roundtrip_direct_patch`)

Bound artifact digests (SHA-256):
  - NEIR (`extracted.neir`) : `sha256:a02c8fbfe8339ab54a2ae71ac485cc0ae003f29618a61537eb3a94c5518c30c8`
  - Model (`original.model.json`) : `sha256:89e25897c738f63da4ea1becffad959de594d6a9393051546c73254fb5d39fd7`
  - Certificate (`certificate.json`) : `sha256:b1cc814aec288ce3d80de3ed4fafe0abec597286ac4422be659085f79358fba1`
  - Guarantee status : `algebraic_core_proved_runtime_open`
  - Domain radius (ID) : `[-1, 1]^2` (OOD = unknown)

NOTE: Importing `NeruneVerify` checks the universal algebraic core theorems
(T1, T2, T3a-d, T8, T9, T10, T11) with ZERO `sorry`. Runtime / floating-point
obligations listed below remain explicitly OPEN and are NOT claimed as proven:
  - OPEN-1: Full Cerune HIR/Source operational semantics <-> NEIR
  - OPEN-3: FloatLib ExecFloat.Binary 11 52 bias-first left-fold roundoff
  - OPEN-4: Cerune 4-route (IR/MIR/SSA/VM) f64 equivalence
-/

namespace NeruneBundleCheck

-- Compile-time checks that every referenced universal theorem exists in NeruneVerify:
#check @NeruneVerify.lower_ir_to_mlp_exact
#check @NeruneVerify.unit_positive_scale_invariant
#check @NeruneVerify.dead_unit_eval_zero
#check @NeruneVerify.rounded_dead_cert_margin_sound
#check @NeruneVerify.direct_bundle_patch_eib_exact
#check @NeruneVerify.certified_dead_alloc_eib_exact
#check @NeruneVerify.deleted_hinge_cancel_exact
#check @NeruneVerify.ood_dead_wakeup_counterexample
#check @NeruneVerify.naive_zero_margin_roundoff_counterexample

end NeruneBundleCheck
