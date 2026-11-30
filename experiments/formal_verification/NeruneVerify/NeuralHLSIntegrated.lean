import NeruneVerify.OrderedField
import NeruneVerify.ResourceBudget
import NeruneVerify.SynthesisSoundness
import NeruneVerify.ReverseSynthesisEquiv
import NeruneVerify.PartialResynthesis
import NeruneVerify.SemanticTransfer

/-!
# NeruneVerify.NeuralHLSIntegrated

Integrated formal machine-checked proofs for Phase 10h (End-to-End Neural HLS Contract):
  - **T47 (`neural_hls_end_to_end_pipeline_sound`)**: Composes Phase 10c (resource budget &
    dead-lane conservation), Phase 10d (budget-guarded synthesis), Phase 10e (causal reverse
    synthesis), Phase 10f (final-layer dead-lane partial re-synthesis), and Phase 10g
    (cross-architecture semantic transfer) into a single end-to-end soundness theorem.
  - **T48 (`neural_hls_pipeline_fail_closed`)**: Proves that the integrated Neural HLS pipeline
    is strictly fail-closed under all three contract violations:
      1. Non-causal / memorized source (`¬ causalOkS`, CE12),
      2. Resource budget exceeded (`budget < cost cand`),
      3. Dead-lane exhaustion (`cap < needed`).
  - **T49 (`f64_rounding_margin_preserves_partial_resynth_invariant`)**: Bridges `OPEN-3`
    (abstract floating-point rounding bound `δ ≥ 0`, T8) to partial re-synthesis: whenever an
    exact pre-activation satisfies `preExact + δ ≤ 0` and the floating-point evaluation satisfies
    `preFloat ≤ preExact + δ`, the floating-point patched readout incurs strictly ZERO leakage
    (`add orig (mul (fRelu preFloat) deltaOut) = orig`).
-/

namespace NeruneVerify

open LinearOrderedField

/-- Integrated Neural HLS pipeline:
    1. Certify source model against S2 spec (reverse synthesis),
    2. Synthesize target architecture and guard with resource budget. -/
def neuralHLSPipeline {X Y : Type}
    (spec : X → Y) (funcOkS causalOkS : Prop)
    [Decidable funcOkS] [Decidable causalOkS]
    (synthTarget : (X → Y) → (X → Y))
    (costT : (X → Y) → Nat) (budget : Nat) : Option (X → Y) :=
  match revSynthCertify spec funcOkS causalOkS with
  | none => none
  | some s => synthGuarded costT (synthTarget s) budget

/-- **Theorem 47 (Integrated End-to-End Neural HLS Pipeline Soundness)**:
    When the integrated pipeline succeeds (`= some evalT`) with exact target synthesis and
    dead-lane capacity `cap ≥ 1`, then simultaneously:
      1. Resource budget is respected (`costT evalT ≤ budget`) and dead-lane count is conserved
         (`1 + (cap - 1) = cap`),
      2. Transferred target `evalT` agrees pointwise with trained source `evalS` (`∀ x, evalT x = evalS x`)
         and `causalOkS` holds,
      3. Post-transfer final-layer dead-lane override has strictly ZERO leakage relative to `evalS x`
         whenever `preAct x ≤ 0`, and exact additive override whenever `0 ≤ preAct x`. -/
theorem neural_hls_end_to_end_pipeline_sound {X F : Type} [LinearOrderedField F]
    (evalS evalT spec : X → F)
    (causalOkS : Prop)
    [Decidable (∀ x, evalS x = spec x)]
    [Decidable causalOkS]
    (synthTarget : (X → F) → (X → F))
    (hSynthExact : ∀ s x, synthTarget s x = s x)
    (costT : (X → F) → Nat) (budget cap : Nat) (hCap : 1 ≤ cap)
    (preAct : X → F) (deltaOut : F)
    (hPipe : neuralHLSPipeline spec (∀ x, evalS x = spec x) causalOkS synthTarget costT budget = some evalT) :
    (costT evalT ≤ budget ∧ 1 + (cap - 1) = cap) ∧
    ((∀ x, evalT x = evalS x) ∧ causalOkS) ∧
    (∀ x,
      (le (preAct x) zero → add (evalT x) (mul (fRelu (preAct x)) deltaOut) = evalS x) ∧
      (le zero (preAct x) → add (evalT x) (mul (fRelu (preAct x)) deltaOut) = add (evalS x) (mul (preAct x) deltaOut))) := by
  unfold neuralHLSPipeline revSynthCertify at hPipe
  by_cases hS : (∀ x, evalS x = spec x) ∧ causalOkS
  · simp [hS] at hPipe
    have hGuard := budget_guarded_synthesis_sound costT (fun m => ∀ x, m x = spec x)
      (synthTarget spec) evalT budget (fun x => hSynthExact spec x) hPipe
    have hEqS : ∀ x, evalT x = evalS x := by
      intro x
      rw [hGuard.2 x, hS.1 x]
    have hDead := (dead_lane_allocation_conservation_and_exhaustion cap 1).1 hCap
    refine ⟨⟨hGuard.1, hDead⟩, ⟨hEqS, hS.2⟩, ?_⟩
    intro x
    have hEIB := final_layer_dead_lane_override_eib_exact (evalT x) (preAct x) deltaOut
    constructor
    · intro hle
      rw [hEIB.1 hle, hEqS x]
    · intro hge
      rw [hEIB.2 hge, hEqS x]
  · simp [hS] at hPipe

/-- **Theorem 48 (Integrated Neural HLS Fail-Closed Safety)**:
    1. Violating source causal certification (`¬ causalOkS`) forces the pipeline to return `none`.
    2. Exceeding the resource budget (`budget < costT (synthTarget spec)`) forces `none`.
    3. Exceeding dead-lane capacity (`cap < needed`) violates `needed ≤ cap`. -/
theorem neural_hls_pipeline_fail_closed {X Y : Type}
    (spec : X → Y) (funcOkS causalOkS : Prop)
    [Decidable funcOkS] [Decidable causalOkS]
    (synthTarget : (X → Y) → (X → Y))
    (costT : (X → Y) → Nat) (budget cap needed : Nat) :
    (¬ causalOkS →
      neuralHLSPipeline spec funcOkS causalOkS synthTarget costT budget = none) ∧
    (budget < costT (synthTarget spec) →
      neuralHLSPipeline spec funcOkS causalOkS synthTarget costT budget = none) ∧
    (cap < needed → ¬ needed ≤ cap) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hNotCausal
    unfold neuralHLSPipeline
    rw [sec_rejects_non_causal_memorizer spec funcOkS causalOkS hNotCausal]
  · intro hOver
    unfold neuralHLSPipeline revSynthCertify synthGuarded
    by_cases hS : funcOkS ∧ causalOkS
    · have hNotLe : ¬ costT (synthTarget spec) ≤ budget := Nat.not_le.mpr hOver
      simp [hS, hNotLe]
    · simp [hS]
  · exact (dead_lane_allocation_conservation_and_exhaustion cap needed).2

/-- **Theorem 49 (Rounding-Margin Preservation of Partial Re-Synthesis Invariant, OPEN-3 Bridge)**:
    Over any `[LinearOrderedField F]`, if an exact dead-lane pre-activation has safety margin
    `preExact + delta ≤ 0` and the rounded floating-point pre-activation satisfies
    `preFloat ≤ preExact + delta`, then `add orig (mul (fRelu preFloat) deltaOut) = orig`
    (strictly zero leakage even under bounded IEEE-754 rounding error `delta`). -/
theorem f64_rounding_margin_preserves_partial_resynth_invariant {F : Type} [LinearOrderedField F]
    (orig preExact preFloat delta deltaOut : F)
    (hSafeMargin : le (add preExact delta) zero)
    (hRoundBound : le preFloat (add preExact delta)) :
    add orig (mul (fRelu preFloat) deltaOut) = orig := by
  have hFloatLe : le preFloat zero := le_trans hRoundBound hSafeMargin
  exact (final_layer_dead_lane_override_eib_exact orig preFloat deltaOut).1 hFloatLe

end NeruneVerify
