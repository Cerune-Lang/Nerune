/-!
# NeruneVerify.ReverseSynthesisEquiv

Formal machine-checked proofs for Phase 10e (Neural HLS Reverse Synthesis & Semantic Equivalence Checking):
  - **T41 (`reverse_synthesis_sec_sound`)**: If two models `evalA`, `evalB` (potentially with
    completely different architectures, widths, head counts, or bases) are both causally certified
    against the same S2 specification `spec : X → Y`, then:
      1. `∀ x, evalA x = evalB x` (cross-architecture functional semantic equivalence),
      2. both causal certificates hold (`causalOkA ∧ causalOkB`), and
      3. any forward-synthesized round-trip model `evalRT` satisfying `∀ x, evalRT x = spec x`
         agrees pointwise with `evalB` (`∀ x, evalRT x = evalB x`).
  - **T42 (`sec_rejects_non_causal_memorizer`)**: If a model fails its causal interchange obligation
    (`¬ causalOk`, as in CE12 memorized lookup models with 100% training accuracy but ~5% IIA),
    then `revSynthCertify` strictly returns `none` (explicit refusal, preventing false-positive SEC).
-/

namespace NeruneVerify

/-- Abstract S2 reverse-synthesis certifier: returns `some spec` if and only if
    both functional exactness (`funcOk`) and causal interchange soundness (`causalOk`) hold. -/
def revSynthCertify {S : Type} (spec : S) (funcOk causalOk : Prop)
    [Decidable funcOk] [Decidable causalOk] : Option S :=
  if funcOk ∧ causalOk then some spec else none

/-- **Theorem 41 (Reverse-Synthesis Semantic Equivalence Checking & B4 Round-Trip Soundness)**:
    Whenever `modelA` and `modelB` are both certified against the same S2 specification `spec`
    (with functional exactness and causal interchange soundness), they are functionally equivalent
    for all inputs `x : X`, both causal certificates hold, and any exact forward re-synthesis
    `evalRT` of `spec` matches `evalB` for all `x : X`. -/
theorem reverse_synthesis_sec_sound {X Y : Type}
    (evalA evalB evalRT spec : X → Y)
    (causalOkA causalOkB : Prop)
    [Decidable (∀ x, evalA x = spec x)]
    [Decidable (∀ x, evalB x = spec x)]
    [Decidable causalOkA] [Decidable causalOkB]
    (hCertA : revSynthCertify spec (∀ x, evalA x = spec x) causalOkA = some spec)
    (hCertB : revSynthCertify spec (∀ x, evalB x = spec x) causalOkB = some spec)
    (hRT : ∀ x, evalRT x = spec x) :
    (∀ x, evalA x = evalB x) ∧ (causalOkA ∧ causalOkB) ∧ (∀ x, evalRT x = evalB x) := by
  unfold revSynthCertify at hCertA hCertB
  split at hCertA
  · rename_i hA
    split at hCertB
    · rename_i hB
      refine ⟨?_, ⟨hA.2, hB.2⟩, ?_⟩
      · intro x
        rw [hA.1 x, hB.1 x]
      · intro x
        rw [hRT x, hB.1 x]
    · cases hCertB
  · cases hCertA

/-- **Theorem 42 (Causal Refusal of Non-Causal / Memorized Models)**:
    Even if a model achieves exact functional agreement (`funcOk`), violating the causal
    interchange obligation (`¬ causalOk`) forces `revSynthCertify` to return `none`. -/
theorem sec_rejects_non_causal_memorizer {S : Type}
    (spec : S) (funcOk causalOk : Prop)
    [Decidable funcOk] [Decidable causalOk]
    (hNotCausal : ¬ causalOk) :
    revSynthCertify spec funcOk causalOk = none := by
  unfold revSynthCertify
  split
  · rename_i hBoth
    exact False.elim (hNotCausal hBoth.2)
  · rfl

end NeruneVerify
