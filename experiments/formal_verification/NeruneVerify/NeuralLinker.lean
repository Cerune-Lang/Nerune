import NeruneVerify.SemanticPreservation
import NeruneVerify.DeadAndIBP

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

/-! ### Algebraic Cauchy-Schwarz & Theorem 68 (Spherical Trigger Disjointness) -/

theorem sq_nonneg (a : F) : le zero (mul a a) := by
  by_cases ha : le zero a
  · exact mul_nonneg ha ha
  · have hna : le zero (neg a) := nonneg_of_neg_nonpos (le_of_not_le ha)
    have h := mul_nonneg hna hna
    rw [neg_mul_neg] at h
    exact h

theorem dot_self_nonneg {d : Nat} (v : Fin d → F) : le zero (dot v v) :=
  finSum_nonneg (fun i => sq_nonneg (v i))

theorem dot_comm {d : Nat} (u v : Fin d → F) : dot u v = dot v u := by
  unfold dot
  exact finSum_congr (fun i => mul_comm (u i) (v i))

theorem dot_add_right {d : Nat} (u v w : Fin d → F) :
    dot u (fun i => add (v i) (w i)) = add (dot u v) (dot u w) := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_scale_right {d : Nat} (s : F) (u v : Fin d → F) :
    dot u (fun i => mul s (v i)) = mul s (dot u v) := by
  rw [dot_comm, dot_scale_left, dot_comm v u]

theorem dot_neg_right {d : Nat} (u v : Fin d → F) :
    dot u (fun i => neg (v i)) = neg (dot u v) := by
  rw [dot_comm, dot_neg_left, dot_comm v u]

private theorem finSum_eq_zero_of_nonneg : ∀ {n : Nat} {f : Fin n → F},
    (∀ i, le zero (f i)) → finSum f = zero → ∀ i, f i = zero
  | 0, _, _, _, i => Fin.elim0 i
  | m + 1, f, hnn, hsum, i => by
      simp only [finSum] at hsum
      have hhead_nn : le zero (finSum (fun j : Fin m => f j.castSucc)) :=
        finSum_nonneg (fun j => hnn j.castSucc)
      have hlast_nn : le zero (f (Fin.last m)) := hnn (Fin.last m)
      have hlast_le : le (f (Fin.last m)) zero := by
        have h := add_le_add_right hhead_nn (f (Fin.last m))
        rw [zero_add, hsum] at h
        exact h
      have hlast_eq : f (Fin.last m) = zero := le_antisymm hlast_le hlast_nn
      rw [hlast_eq, add_zero] at hsum
      by_cases hi : i = Fin.last m
      · subst hi; exact hlast_eq
      · have hlt : i.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt)
          (fun heq => hi (Fin.ext heq))
        let j : Fin m := ⟨i.val, hlt⟩
        have hji : j.castSucc = i := Fin.ext rfl
        rw [← hji]
        exact finSum_eq_zero_of_nonneg (fun k => hnn k.castSucc) hsum j

private theorem eq_zero_of_mul_self_eq_zero {a : F} (h : mul a a = zero) : a = zero := by
  by_cases ha : a = zero
  · exact ha
  · have h1 := congrArg (fun t => mul t (inv a)) h
    rw [zero_mul, mul_assoc, mul_inv_cancel ha, mul_one] at h1
    exact h1

private theorem mul_pos_of_pos {a b : F} (ha : ¬ le a zero) (hb : ¬ le b zero) :
    ¬ le (mul a b) zero := by
  intro hab
  have ha0 : le zero a := le_of_not_le ha
  have hb0 : le zero b := le_of_not_le hb
  have hge : le zero (mul a b) := mul_nonneg ha0 hb0
  have heq : mul a b = zero := le_antisymm hab hge
  have ha_ne : a ≠ zero := fun h => ha (by rw [h]; exact le_refl zero)
  have h1 := congrArg (fun t => mul (inv a) t) heq
  rw [mul_zero, ← mul_assoc, inv_mul_cancel ha_ne, one_mul] at h1
  exact hb (by rw [h1]; exact le_refl zero)

/-- Pure algebraic Cauchy-Schwarz inequality over any `[LinearOrderedField F]`:
    `(v · z)^2 ≤ (v · v) * (z · z)` for ALL `v, z ∈ F^d`. -/
theorem cauchy_schwarz_sq {d : Nat} (v z : Fin d → F) :
    le (mul (dot v z) (dot v z)) (mul (dot v v) (dot z z)) := by
  by_cases hz0 : dot z z = zero
  · have hzi : ∀ i, z i = zero := fun i =>
      eq_zero_of_mul_self_eq_zero
        (finSum_eq_zero_of_nonneg (fun j => sq_nonneg (z j)) hz0 i)
    have hvz : dot v z = zero := by
      unfold dot
      rw [finSum_congr (fun i => by rw [hzi i, mul_zero])]
      exact finSum_zero
    rw [hvz, hz0, mul_zero, mul_zero]
    exact le_refl zero
  · let a := dot z z
    let b := dot v z
    let w : Fin d → F := fun i => add (mul a (v i)) (neg (mul b (z i)))
    have hww : le zero (dot w w) := dot_self_nonneg w
    have hexpand : dot w w = mul a (fSub (mul a (dot v v)) (mul b b)) := by
      change dot (fun i => add (mul a (v i)) (neg (mul b (z i))))
                 (fun i => add (mul a (v i)) (neg (mul b (z i)))) = _
      rw [dot_add_left, dot_add_right, dot_add_right]
      rw [dot_scale_left, dot_scale_right, dot_neg_right, dot_scale_left, dot_scale_right]
      rw [dot_neg_left, dot_scale_left, dot_scale_right, dot_neg_left, dot_neg_right,
          neg_neg, dot_scale_left, dot_scale_right]
      have hcomm_vz : dot z v = b := dot_comm z v
      change add (add (mul a (mul a (dot v v))) (neg (mul a (mul b b))))
                 (add (neg (mul b (mul a (dot z v)))) (mul b (mul b a))) =
             mul a (fSub (mul a (dot v v)) (mul b b))
      rw [hcomm_vz]
      have hterm2 : mul b (mul a b) = mul a (mul b b) := by
        rw [← mul_assoc, mul_comm b a, mul_assoc]
      have hterm3 : mul b (mul b a) = mul a (mul b b) := by
        rw [← mul_assoc, mul_comm (mul b b) a]
      rw [hterm2, hterm3, add_assoc, ← add_assoc (neg (mul a (mul b b))) (neg (mul a (mul b b))),
          add_assoc (neg (mul a (mul b b))) (neg (mul a (mul b b))) (mul a (mul b b)),
          neg_add, add_zero]
      unfold fSub
      rw [left_distrib, mul_neg]
    rw [hexpand] at hww
    have ha_nn : le zero a := dot_self_nonneg z
    have hinv_nn : le zero (inv a) := by
      by_cases hinv : le zero (inv a)
      · exact hinv
      · have hneg := mul_le_mul_of_nonpos_left ha_nn (le_of_not_le hinv)
        rw [mul_zero, inv_mul_cancel hz0] at hneg
        have h1_nn : le zero (one (F := F)) := by
          have := sq_nonneg (one (F := F)); rw [one_mul] at this; exact this
        have h10 : (one (F := F)) = zero := le_antisymm hneg h1_nn
        have : a = zero := by rw [← mul_one a, h10, mul_zero]
        exact absurd this hz0
    have hscaled := mul_le_mul_of_nonneg_left hww hinv_nn
    rw [mul_zero, ← mul_assoc, inv_mul_cancel hz0, one_mul] at hscaled
    have hle := le_of_sub_nonneg hscaled
    rw [mul_comm a (dot v v)] at hle
    exact hle

/-- **Theorem 68 (`spherical_triggers_disjoint_sound`)**:
    For ANY two trigger keys `u1, u2` in the unit ball (`u1·u1 ≤ 1`, `u2·u2 ≤ 1`) and
    threshold `τ ≥ 0`, if the O(d) spherical disjointness certificate holds:
      `2 + 2*(u1 · u2) ≤ (2τ)^2`   (equivalently `u1 · u2 ≤ 2τ^2 - 1`),
    then for EVERY vector `z` in the unit ball (`z · z ≤ 1`, which includes all
    Pre-Norm `LN(h) / √d` even for `ε > 0`), it is mathematically IMPOSSIBLE for
    both `u1 · z > τ` and `u2 · z > τ` to fire simultaneously! -/
theorem spherical_triggers_disjoint_sound {d : Nat}
    (u1 u2 : Fin d → F) (tau : F)
    (htau : le zero tau)
    (hu1 : le (dot u1 u1) one)
    (hu2 : le (dot u2 u2) one)
    (hCert : le (add (add one one) (add (dot u1 u2) (dot u1 u2)))
                (mul (add tau tau) (add tau tau)))
    (z : Fin d → F) (hz : le (dot z z) one) :
    ¬ (¬ le (dot u1 z) tau ∧ ¬ le (dot u2 z) tau) ∧
    (fRelu (fSub (dot u1 z) tau) = zero ∨ fRelu (fSub (dot u2 z) tau) = zero) := by
  have hnotboth : ¬ (¬ le (dot u1 z) tau ∧ ¬ le (dot u2 z) tau) := by
    intro ⟨h1, h2⟩
    let s := dot (fun i => add (u1 i) (u2 i)) z
    let t2 := add tau tau
    have hs_eq : s = add (dot u1 z) (dot u2 z) := dot_add_left u1 u2 z
    have h1_ge : le tau (dot u1 z) := le_of_not_le h1
    have h2_ge : le tau (dot u2 z) := le_of_not_le h2
    have ht2_nn : le zero t2 := by
      have := add_le_add htau htau; rw [add_zero] at this; exact this
    have hs_gt_t2 : ¬ le s t2 := by
      intro hle
      rw [hs_eq] at hle
      have htmp := add_le_add_left h2_ge (dot u1 z)
      have htr := le_trans htmp hle
      have hcan := add_le_add_right htr (neg tau)
      rw [add_assoc, add_neg, add_zero, add_assoc, add_neg, add_zero] at hcan
      exact h1 hcan
    have hdiff_pos : ¬ le (fSub s t2) zero := by
      intro hsub
      have h1' := add_le_add_right hsub t2
      rw [zero_add] at h1'
      unfold fSub at h1'
      rw [add_assoc, neg_add, add_zero] at h1'
      exact hs_gt_t2 h1'
    have hsum_pos : ¬ le (add s t2) zero := by
      intro hle
      have hs_ge_t2 : le t2 s := le_of_not_le hs_gt_t2
      have hge := add_le_add ht2_nn ht2_nn
      rw [add_zero] at hge
      have hst_ge : le t2 (add s t2) := by
        have := add_le_add_left ht2_nn s
        rw [add_zero] at this
        exact le_trans hs_ge_t2 this
      have hle_s : le s zero := by
        have := add_le_add_left ht2_nn s
        rw [add_zero] at this
        exact le_trans this hle
      exact hs_gt_t2 (le_trans hle_s ht2_nn)
    have hsq_gt : ¬ le (mul s s) (mul t2 t2) := by
      intro hsq_le
      have hprod_pos := mul_pos_of_pos hdiff_pos hsum_pos
      have hfactor : mul (fSub s t2) (add s t2) = fSub (mul s s) (mul t2 t2) := by
        unfold fSub
        rw [right_distrib, neg_mul, left_distrib s s t2, left_distrib t2 s t2,
            neg_add_distrib, mul_comm t2 s, add_assoc,
            ← add_assoc (mul s t2) (neg (mul s t2)), add_neg, zero_add]
      rw [hfactor] at hprod_pos
      have hsub_le : le (fSub (mul s s) (mul t2 t2)) zero := by
        have h := add_le_add_right hsq_le (neg (mul t2 t2))
        rw [add_neg] at h
        exact h
      exact hprod_pos hsub_le
    -- Upper bound `s^2 ≤ (u1+u2)·(u1+u2) * (z·z) ≤ (2 + 2 u1·u2) ≤ (2τ)^2`
    let v : Fin d → F := fun i => add (u1 i) (u2 i)
    have hcs : le (mul s s) (mul (dot v v) (dot z z)) := cauchy_schwarz_sq v z
    have hvv_eq : dot v v = add (add (dot u1 u1) (dot u2 u2)) (add (dot u1 u2) (dot u1 u2)) := by
      change dot (fun i => add (u1 i) (u2 i)) (fun i => add (u1 i) (u2 i)) = _
      rw [dot_add_left, dot_add_right, dot_add_right, dot_comm u2 u1]
      rw [add_assoc, ← add_assoc (dot u1 u2) (dot u1 u2) (dot u2 u2),
          add_comm (add (dot u1 u2) (dot u1 u2)) (dot u2 u2),
          ← add_assoc]
    have hvv_le : le (dot v v) (add (add one one) (add (dot u1 u2) (dot u1 u2))) := by
      rw [hvv_eq]
      exact add_le_add_right (add_le_add hu1 hu2) (add (dot u1 u2) (dot u1 u2))
    have hvv_nn : le zero (dot v v) := dot_self_nonneg v
    have hmul_z : le (mul (dot v v) (dot z z)) (dot v v) := by
      have h := mul_le_mul_of_nonneg_left hz hvv_nn
      rw [mul_one] at h
      exact h
    have hsq_le : le (mul s s) (mul t2 t2) :=
      le_trans hcs (le_trans hmul_z (le_trans hvv_le hCert))
    exact hsq_gt hsq_le
  refine ⟨hnotboth, ?_⟩
  by_cases h1 : le (dot u1 z) tau
  · left
    have hsub : le (fSub (dot u1 z) tau) zero := by
      have h := add_le_add_right h1 (neg tau); rw [add_neg] at h; exact h
    exact relu_of_nonpos hsub
  · right
    by_cases h2 : le (dot u2 z) tau
    · have hsub : le (fSub (dot u2 z) tau) zero := by
        have h := add_le_add_right h2 (neg tau); rw [add_neg] at h; exact h
      exact relu_of_nonpos hsub
    · exact absurd ⟨h1, h2⟩ hnotboth

/-- **Theorem 69 (`serial_pipeline_layer_composition_sound`)**:
    Linking a Layer-0 feature provider `p` (into a column-isolated reserved slot `dPrev`)
    and a Layer-1 consumer `c` (into a reserved slot `dNext` reading ONLY `dPrev` with
    weight `w`, bias `b`, and output slope `s`) preserves every base Layer-1 neuron
    identically (`zero` cross-talk) while adding the exact 2-layer nested composition
    `s * ReLU(w * ReLU(p_pre) + b)` to the network output. -/
theorem serial_pipeline_layer_composition_sound {inD outD : Nat}
    (lay lay' : DenseLayer F inD outD)
    (x x' : Fin inD → F) (dPrev : Fin inD) (dNext : Fin outD)
    (pPre wImp bImp sOut : F)
    (hagree : ∀ c, c ≠ dPrev → x' c = x c)
    (hprov : x' dPrev = fRelu pPre)
    (hrows : ∀ r, r ≠ dNext → lay'.weight r = lay.weight r ∧ lay'.bias r = lay.bias r)
    (hcol : ∀ r, r ≠ dNext → lay.weight r dPrev = zero)
    (hcons_w : lay'.weight dNext dPrev = wImp)
    (hcons_other : ∀ c, c ≠ dPrev → lay'.weight dNext c = zero)
    (hcons_b : lay'.bias dNext = bImp) :
    (∀ r, r ≠ dNext → evalDenseRelu lay' x' r = evalDenseRelu lay x r) ∧
    mul sOut (evalDenseRelu lay' x' dNext) =
      mul sOut (fRelu (add (mul wImp (fRelu pPre)) bImp)) := by
  constructor
  · intro r hr
    have hrow := hrows r hr
    unfold evalDenseRelu evalDensePre dot
    rw [hrow.1, hrow.2]
    have hsum : finSum (fun c => mul (lay.weight r c) (x' c)) =
                finSum (fun c => mul (lay.weight r c) (x c)) := by
      apply finSum_congr
      intro c
      by_cases hc : c = dPrev
      · subst hc; rw [hcol r hr, zero_mul, zero_mul]
      · rw [hagree c hc]
    rw [hsum]
  · unfold evalDenseRelu evalDensePre dot
    have hsingle : finSum (fun c => mul (lay'.weight dNext c) (x' c)) =
        mul (lay'.weight dNext dPrev) (x' dPrev) := by
      apply finSum_eq_single dPrev
      intro c hc
      rw [hcons_other c hc, zero_mul]
    rw [hsingle, hcons_w, hcons_b, hprov]

end NeuralLinker

end NeruneVerify
