import NeruneVerify.SemanticPreservation

/-!
# NeruneVerify.NeuralLinker

Formal machine-checked proofs for Nerune's Neural Linker & Semantic Allocator
(Issues #2, #3, #4):
  - **T64 (`neural_linker_disjoint_composition_sound`)**:
    Static linking of two relocatable neural objects onto a base ReLU MLP yields exact
    additive composition, mutual non-interference when each object is inactive on the
    other's edit region, and exact zero leakage on the joint invariant region `I_A ∩ I_B`.
  - **T65 (`semantic_deallocate_exact_restoration`)**:
    Deallocating an object by scrubbing its owned slots to canonical `Reserved` dead
    lanes (`w1 = 0, w2 = 0`) and restoring `b2` recovers `evalMLP base x` identically
    for ALL `x ∈ F^d` (globally across `ℝ^d`, zero OOD wake-up).
  - **T66 (`orthogonal_basis_relocation_preserves_plane`)**:
    Any inner-product-preserving basis relocation `R` preserves boundary-plane semantics
    identically (`evalPlane (relocate R p) (R x) = evalPlane p x`) for ALL `x ∈ F^d`.
  - **T67 (`analytic_farkas_l1_disjoint_planes_sound`)**:
    The O(d) analytic l1-Farkas certificate `R * ‖n1 + n2‖_1 + (c1 + c2) ≤ 0` guarantees
    that two half-spaces CANNOT simultaneously fire at ANY point `x ∈ [-R, R]^d`, in
    any dimension `d`, ruling out rare-corner sampling blind spots.
-/

namespace NeruneVerify

open LinearOrderedField

section NeuralLinker

variable {F : Type} [LinearOrderedField F]

/-- Canonical `Reserved` dead unit (`w1 = 0, w2 = 0`, arbitrary bias e.g. `-50`). -/
def reservedDeadUnit {d : Nat} (deadBias : F) : ReLUUnit F d :=
  { w1 := fun _ => zero, b1 := deadBias, w2 := zero }

theorem reservedDeadUnit_eval_zero {d : Nat} (deadBias : F) (x : Fin d → F) :
    evalUnit (reservedDeadUnit deadBias) x = zero := by
  unfold evalUnit reservedDeadUnit
  exact zero_mul _

theorem evalUnits_all_reserved_zero {d : Nat} (x : Fin d → F) :
    ∀ (biases : List F),
      evalUnits (biases.map (reservedDeadUnit (d := d))) x = zero
  | [] => rfl
  | b :: bs => by
      change evalUnits ([reservedDeadUnit b] ++ bs.map (reservedDeadUnit (d := d))) x = zero
      rw [evalUnits_append, evalUnits_all_reserved_zero x bs, add_zero]
      unfold evalUnits
      simp only [List.foldl]
      rw [zero_add, reservedDeadUnit_eval_zero]

/-- Link two relocatable unit lists (`objA`, `objB`) onto `base` (with zero bias shift). -/
def linkTwoObjects {d : Nat}
    (base : ReLUMLP F d)
    (objA objB : List (ReLUUnit F d)) : ReLUMLP F d :=
  { units := base.units ++ objA ++ objB, b2 := base.b2 }

/-- **Theorem 64 (`neural_linker_disjoint_composition_sound`)**:
    Linking two relocatable neural objects `objA` and `objB` onto `base` satisfies:
      1. Exact global additive decomposition for all `x ∈ F^d`.
      2. On any `x` where `objB` is inactive (`I_B`), `objA`'s effect is preserved with zero cross-talk.
      3. On any `x` where `objA` is inactive (`I_A`), `objB`'s effect is preserved with zero cross-talk.
      4. On the joint invariant region `I_A ∩ I_B`, output equals `evalMLP base x` identically. -/
theorem neural_linker_disjoint_composition_sound {d : Nat}
    (base : ReLUMLP F d)
    (objA objB : List (ReLUUnit F d))
    (x : Fin d → F) :
    evalMLP (linkTwoObjects base objA objB) x =
      add (evalMLP base x) (add (evalUnits objA x) (evalUnits objB x)) ∧
    (evalUnits objB x = zero →
      evalMLP (linkTwoObjects base objA objB) x = add (evalMLP base x) (evalUnits objA x)) ∧
    (evalUnits objA x = zero →
      evalMLP (linkTwoObjects base objA objB) x = add (evalMLP base x) (evalUnits objB x)) ∧
    (evalUnits objA x = zero → evalUnits objB x = zero →
      evalMLP (linkTwoObjects base objA objB) x = evalMLP base x) := by
  have hmain :
      evalMLP (linkTwoObjects base objA objB) x =
        add (evalMLP base x) (add (evalUnits objA x) (evalUnits objB x)) := by
    unfold evalMLP linkTwoObjects
    rw [evalUnits_append, evalUnits_append, add_assoc, add_assoc]
  refine ⟨hmain, ?_, ?_, ?_⟩
  · intro hB
    rw [hmain, hB, add_zero]
  · intro hA
    rw [hmain, hA, zero_add]
  · intro hA hB
    rw [hmain, hA, hB, add_zero, add_zero]

/-- **Theorem 65 (`semantic_deallocate_exact_restoration`)**:
    Scrubbing an allocated object's slots to canonical `Reserved` dead lanes (`w1 = 0, w2 = 0`)
    and restoring `b2` recovers `evalMLP base x` identically across ALL `x ∈ F^d` (no OOD wake-up). -/
theorem semantic_deallocate_exact_restoration {d : Nat}
    (base : ReLUMLP F d)
    (scrubbedBiases : List F)
    (x : Fin d → F) :
    evalMLP
      { units := base.units ++ scrubbedBiases.map (reservedDeadUnit (d := d)), b2 := base.b2 }
      x = evalMLP base x := by
  unfold evalMLP
  rw [evalUnits_append, evalUnits_all_reserved_zero, add_zero]

/-- Relocate a boundary plane by a basis transformation `R : (Fin d → F) → (Fin d → F)`. -/
def relocatePlane {d : Nat}
    (R : (Fin d → F) → (Fin d → F))
    (p : BoundaryPlane F d) : BoundaryPlane F d :=
  { normal := R p.normal, offset := p.offset, slope := p.slope }

/-- **Theorem 66 (`orthogonal_basis_relocation_preserves_plane`)**:
    If `R` preserves inner products (`dot (R u) (R v) = dot u v`), relocating any plane `p`
    preserves its evaluation identically on rotated inputs `R x` for ALL `x ∈ F^d`. -/
theorem orthogonal_basis_relocation_preserves_plane {d : Nat}
    (R : (Fin d → F) → (Fin d → F))
    (hOrtho : ∀ u v : Fin d → F, dot (R u) (R v) = dot u v)
    (p : BoundaryPlane F d)
    (x : Fin d → F) :
    evalPlane (relocatePlane R p) (R x) = evalPlane p x := by
  unfold evalPlane relocatePlane
  rw [hOrtho p.normal x]

/-- **Theorem 67 (`analytic_farkas_l1_disjoint_planes_sound`)**:
    If the O(d) analytic l1-Farkas certificate holds on hypercube `[-R, R]^d`:
      `R * ‖n1 + n2‖_1 + (c1 + c2) ≤ 0`,
    then for EVERY `x ∈ [-R, R]^d`, both half-spaces CANNOT simultaneously be strictly
    positive (`¬ le (dot n1 x + c1) 0 ∧ ¬ le (dot n2 x + c2) 0` is impossible), and
    consequently at least one of the two ReLU planes evaluates to exact `zero` at `x`. -/
theorem analytic_farkas_l1_disjoint_planes_sound {d : Nat}
    (p1 p2 : BoundaryPlane F d)
    (R : F) (hR : le zero R)
    (hCert : le (add (mul R (l1Norm (fun i => add (p1.normal i) (p2.normal i))))
                     (add p1.offset p2.offset)) zero)
    (x : Fin d → F) (hx : inBox x R) :
    ¬ (¬ le (add (dot p1.normal x) p1.offset) zero ∧
       ¬ le (add (dot p2.normal x) p2.offset) zero) ∧
    (evalPlane p1 x = zero ∨ evalPlane p2 x = zero) := by
  have hsum_le :
      le (add (add (dot p1.normal x) p1.offset) (add (dot p2.normal x) p2.offset)) zero := by
    have hdot := dot_le_l1_box (w := fun i => add (p1.normal i) (p2.normal i)) hR hx
    rw [dot_add_left] at hdot
    have hrearr :
        add (add (dot p1.normal x) p1.offset) (add (dot p2.normal x) p2.offset) =
        add (add (dot p1.normal x) (dot p2.normal x)) (add p1.offset p2.offset) := by
      rw [add_assoc, ← add_assoc p1.offset (dot p2.normal x) p2.offset,
          add_comm p1.offset (dot p2.normal x),
          add_assoc (dot p2.normal x) p1.offset p2.offset, ← add_assoc]
    rw [hrearr]
    exact le_trans (add_le_add_right hdot (add p1.offset p2.offset)) hCert
  have hnotboth :
      ¬ (¬ le (add (dot p1.normal x) p1.offset) zero ∧
         ¬ le (add (dot p2.normal x) p2.offset) zero) := by
    intro ⟨h1, h2⟩
    have h2nonneg : le zero (add (dot p2.normal x) p2.offset) :=
      match le_total (add (dot p2.normal x) p2.offset) zero with
      | Or.inl hle => absurd hle h2
      | Or.inr hge => hge
    have hstep := add_le_add_left h2nonneg (add (dot p1.normal x) p1.offset)
    rw [add_zero] at hstep
    exact h1 (le_trans hstep hsum_le)
  refine ⟨hnotboth, ?_⟩
  by_cases h1 : le (add (dot p1.normal x) p1.offset) zero
  · left
    unfold evalPlane
    rw [relu_of_nonpos h1, mul_zero]
  · right
    by_cases h2 : le (add (dot p2.normal x) p2.offset) zero
    · unfold evalPlane
      rw [relu_of_nonpos h2, mul_zero]
    · exact absurd ⟨h1, h2⟩ hnotboth

end NeuralLinker

end NeruneVerify
