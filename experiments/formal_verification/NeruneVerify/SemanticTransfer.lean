import NeruneVerify.OrderedField
import NeruneVerify.Vectors
import NeruneVerify.ReverseSynthesisEquiv

/-!
# NeruneVerify.SemanticTransfer

Formal machine-checked proofs for Phase 10g (Neural HLS Cross-Model Semantic Transfer):
  - **T45 (`layernorm_mean_preserving_orthogonal_equivariance`)**: Over any `[LinearOrderedField F]`,
    if a linear basis change `Q : (Fin d → F) → (Fin d → F)` preserves coordinate means
    (`μ (Q x) = μ x`), preserves constant vectors (`Q (fun _ => c) = fun _ => c`), is linear on
    differences (`Q (fun i => x i - y i) = fun i => Q x i - Q y i`), and preserves Euclidean
    squared norms (`dot (Q u) (Q u) = dot u u`), then:
      1. Centering is strictly equivariant: `center (Q x) = Q (center x)`, and
      2. Variance numerator is strictly invariant: `dot (center (Q x)) (center (Q x)) = dot (center x) (center x)`.
    This formally justifies LayerNorm-equivariant orthogonal basis transfer (`Q^T Q = I, Q 1 = 1`).
  - **T46 (`cross_model_semantic_transfer_sound`)**: Universal soundness and refusal safety of
    cross-architecture semantic transfer:
      1. If source model `evalS` is causally certified for S2 spec `spec` and target synthesis
         produces `evalT` satisfying `∀ x, evalT x = spec x` and `causalOkT`, then
         `∀ x, evalT x = evalS x ∧ causalOkT`.
      2. If source certification returns `none` (e.g., CE12 memorizer), transfer returns `none`.
-/

namespace NeruneVerify

open LinearOrderedField

/-- Coordinate-wise subtraction `x - y` over `[LinearOrderedField F]`. -/
def vecSub {F : Type} [LinearOrderedField F] {d : Nat} (x y : Fin d → F) : Fin d → F :=
  fun i => add (x i) (neg (y i))

/-- Centered vector `x - μ · 1` given scalar mean `μ`. -/
def vecCenter {F : Type} [LinearOrderedField F] {d : Nat} (x : Fin d → F) (mu : F) : Fin d → F :=
  vecSub x (fun _ => mu)

/-- **Theorem 45 (LayerNorm Mean-Preserving Orthogonal Basis Equivariance)**:
    Under any mean-preserving orthogonal basis change `Q` (`Q^T Q = I, Q 1 = 1`),
    centering commutes with `Q` and centered squared norm (variance numerator) is invariant. -/
theorem layernorm_mean_preserving_orthogonal_equivariance {F : Type} [LinearOrderedField F] {d : Nat}
    (Q : (Fin d → F) → (Fin d → F))
    (meanOf : (Fin d → F) → F)
    (x : Fin d → F)
    (hMeanPres : meanOf (Q x) = meanOf x)
    (hFixConst : ∀ c : F, Q (fun _ => c) = (fun _ => c))
    (hLinSub : ∀ u v : Fin d → F, Q (vecSub u v) = vecSub (Q u) (Q v))
    (hOrthoNorm : ∀ u : Fin d → F, dot (Q u) (Q u) = dot u u) :
    (vecCenter (Q x) (meanOf (Q x)) = Q (vecCenter x (meanOf x))) ∧
    (dot (vecCenter (Q x) (meanOf (Q x))) (vecCenter (Q x) (meanOf (Q x))) =
     dot (vecCenter x (meanOf x)) (vecCenter x (meanOf x))) := by
  have hCenter : vecCenter (Q x) (meanOf (Q x)) = Q (vecCenter x (meanOf x)) := by
    unfold vecCenter
    rw [hMeanPres, hLinSub, hFixConst]
  constructor
  · exact hCenter
  · rw [hCenter, hOrthoNorm]

/-- Abstract S2 cross-model transfer operator: succeeds iff source certification succeeds. -/
def transferViaSpec {S T : Type} (sourceCert : Option S) (synthTarget : S → T) : Option T :=
  match sourceCert with
  | none => none
  | some s => some (synthTarget s)

/-- **Theorem 46 (Cross-Model Semantic Transfer Soundness & Refusal Safety)**:
    1. When source `evalS` is causally certified for `spec` and target synthesizer `synthTarget`
       produces an architecture `evalT` satisfying `∀ x, evalT x = spec x` and `causalOkT`,
       transferred model `evalT` agrees with `evalS` on all inputs `x : X` and preserves `causalOkT`.
    2. When source certification returns `none`, transfer strictly returns `none`. -/
theorem cross_model_semantic_transfer_sound {X Y : Type}
    (evalS spec : X → Y)
    (causalOkS causalOkT : Prop)
    [Decidable (∀ x, evalS x = spec x)]
    [Decidable causalOkS]
    (synthTarget : (X → Y) → (X → Y))
    (hSynthExact : ∀ s x, synthTarget s x = s x) :
    (∀ evalT,
      transferViaSpec (revSynthCertify spec (∀ x, evalS x = spec x) causalOkS) synthTarget = some evalT →
      causalOkT →
      (∀ x, evalT x = evalS x) ∧ causalOkS ∧ causalOkT) ∧
    (transferViaSpec (none : Option (X → Y)) synthTarget = none) := by
  constructor
  · intro evalT hTrans hCausalT
    unfold transferViaSpec revSynthCertify at hTrans
    by_cases hS : (∀ x, evalS x = spec x) ∧ causalOkS
    · simp [hS] at hTrans
      subst hTrans
      refine ⟨?_, hS.2, hCausalT⟩
      intro x
      rw [hSynthExact spec x, hS.1 x]
    · simp [hS] at hTrans
  · rfl

end NeruneVerify
