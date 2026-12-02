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

/-- Weighted value mixture `∑_i w_i * V_i` of an attention head. -/
def attnMix {n d : Nat} (w : Fin n → F) (V : Fin n → Fin d → F) : Fin d → F :=
  fun c => finSum (fun i => mul (w i) (V i c))

/-- Linearly projected causal attention head output `(∑_i w_i * V_i) @ W_O^T`. -/
def attnHeadOut {n d m : Nat}
    (w : Fin n → F) (V : Fin n → Fin d → F) (Wo : Fin m → Fin d → F) : Fin m → F :=
  fun r => dot (Wo r) (attnMix w V)

private theorem finSum_split_at {n : Nat} (k : Fin n) (f : Fin n → F) :
    finSum f = add (f k) (finSum (fun i => if i = k then zero else f i)) := by
  have hpoint : ∀ i, f i = add (if i = k then f k else zero) (if i = k then zero else f i) := by
    intro i
    by_cases h : i = k
    · subst h; simp only [ite_true, add_zero]
    · simp only [h, ite_false, zero_add]
  rw [finSum_congr hpoint, finSum_add]
  have hsingle : finSum (fun i => if i = k then f k else zero) = f k := by
    have hs := finSum_eq_single k (fun i => if i = k then f k else zero) (fun i hi => by
      simp only [hi, ite_false])
    simp only [ite_true] at hs
    exact hs
  rw [hsingle]

private theorem simplex_peak_others_zero {n : Nat} {w : Fin n → F} {k : Fin n}
    (hw_nn : ∀ i, le zero (w i)) (hw_sum : finSum w = one) (hw_k : w k = one) :
    ∀ i, i ≠ k → w i = zero := by
  let wRest : Fin n → F := fun i => if i = k then zero else w i
  have hsplit : finSum w = add (w k) (finSum wRest) := finSum_split_at k w
  have hrest_zero : finSum wRest = zero := by
    have h1 : add (w k) (finSum wRest) = add (w k) zero := by
      rw [add_zero, ← hsplit, hw_sum, hw_k]
    exact add_left_cancel h1
  intro j hjk
  have hj_nn : le zero (wRest j) := by
    change le zero (if j = k then zero else w j)
    simp only [hjk, ite_false]
    exact hw_nn j
  have hrest2_nn : le zero (finSum (fun i => if i = j then zero else wRest i)) := by
    apply finSum_nonneg
    intro i
    by_cases hij : i = j
    · simp only [hij, ite_true]; exact le_refl zero
    · simp only [hij, ite_false]
      change le zero (if i = k then zero else w i)
      by_cases hik : i = k
      · simp only [hik, ite_true]; exact le_refl zero
      · simp only [hik, ite_false]; exact hw_nn i
  have hsplit2 := finSum_split_at j wRest
  rw [hrest_zero] at hsplit2
  have hj_le : le (wRest j) zero := by
    have hadd := add_le_add_left hrest2_nn (wRest j)
    rw [add_zero, ← hsplit2] at hadd
    exact hadd
  have hj_eq : wRest j = zero := le_antisymm hj_le hj_nn
  change (if j = k then zero else w j) = zero at hj_eq
  simp only [hjk, ite_false] at hj_eq
  exact hj_eq

private theorem attnHeadOut_concentrated {n d m : Nat}
    {w : Fin n → F} {V : Fin n → Fin d → F} {Wo : Fin m → Fin d → F} {k : Fin n}
    (hw_nn : ∀ i, le zero (w i)) (hw_sum : finSum w = one) (hw_k : w k = one) :
    ∀ r, attnHeadOut w V Wo r = dot (Wo r) (V k) := by
  have hzeros := simplex_peak_others_zero hw_nn hw_sum hw_k
  intro r
  unfold attnHeadOut attnMix
  have hmix : (fun c => finSum (fun i => mul (w i) (V i c))) = V k := by
    funext c
    have hs := finSum_eq_single k (fun i => mul (w i) (V i c)) (fun i hi => by
      rw [hzeros i hi, zero_mul])
    rw [hs, hw_k, one_mul]
  rw [hmix]

/-- **Theorem 70 (`bos_sink_latch_sound`)**:
    For a causal BOS-Sink Persistent Bus Latch head (`V 0 = 0`) over any sequence
    length `n + 1`, head dimension `d`, and model dimension `m` over `[LinearOrderedField F]`:
      1. **Exact Idle Zero Gate**: when attention concentrates on BOS (`w 0 = 1`),
         the head writes exact `zero` across all `m` model dimensions.
      2. **Sharp Softmax Perturbation Bound**: whenever BOS captures at least `1 - eps`
         mass (`1 - eps ≤ w 0`) and all value entries satisfy `|V i c| ≤ M`, every
         output dimension `r` satisfies `|out_r| ≤ (eps * M) * ‖W_O[r]‖_1`.
      3. **Exact Persistent Latch Broadcast**: when attention concentrates on any
         trigger position `p` (`w p = 1`), the head broadcasts exact `V p @ W_O^T`
         at every subsequent generation step `t ≥ p`. -/
theorem bos_sink_latch_sound {n d m : Nat}
    (w : Fin (n + 1) → F) (V : Fin (n + 1) → Fin d → F) (Wo : Fin m → Fin d → F)
    (eps M : F)
    (hw_nn : ∀ i, le zero (w i))
    (hw_sum : finSum w = one)
    (hbos_zero : ∀ c, V 0 c = zero)
    (heps_nn : le zero eps)
    (hM_nn : le zero M)
    (hV_bound : ∀ i c, le (fAbs (V i c)) M) :
    (w 0 = one → ∀ r, attnHeadOut w V Wo r = zero) ∧
    (le (fSub one eps) (w 0) →
      ∀ r, le (fAbs (attnHeadOut w V Wo r)) (mul (mul eps M) (l1Norm (Wo r)))) ∧
    (∀ p : Fin (n + 1), w p = one → ∀ r, attnHeadOut w V Wo r = dot (Wo r) (V p)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hw0 r
    rw [attnHeadOut_concentrated hw_nn hw_sum hw0 r]
    unfold dot
    rw [finSum_congr (fun c => by rw [hbos_zero c, mul_zero])]
    exact finSum_zero
  · intro hbos_mass r
    let wRest : Fin (n + 1) → F := fun i => if i = 0 then zero else w i
    have hsplit : finSum w = add (w 0) (finSum wRest) := finSum_split_at 0 w
    have hrest_eq : finSum wRest = fSub one (w 0) := by
      unfold fSub
      apply add_left_cancel (a := w 0)
      rw [← hsplit, hw_sum, add_comm (w 0), add_assoc, neg_add, add_zero]
    have hrest_le : le (finSum wRest) eps := by
      rw [hrest_eq]
      have h1 := neg_le_neg hbos_mass
      have h2 := add_le_add_left h1 one
      unfold fSub at h2 ⊢
      rw [neg_add_distrib, neg_neg, ← add_assoc, add_neg, zero_add] at h2
      exact h2
    have hmix_box : inBox (attnMix w V) (mul eps M) := by
      intro c
      unfold attnMix
      have hrew : (fun i => mul (w i) (V i c)) = (fun i => mul (wRest i) (V i c)) := by
        funext i
        by_cases hi : i = 0
        · subst hi; simp only [wRest, ite_true, hbos_zero c, mul_zero]
        · simp only [wRest, hi, ite_false]
      rw [hrew]
      have h1 := finSum_abs_le (fun i => mul (wRest i) (V i c))
      have h2 : le (finSum (fun i => fAbs (mul (wRest i) (V i c))))
          (finSum (fun i => mul (wRest i) M)) := by
        apply finSum_le_finSum
        intro i
        rw [abs_mul]
        have hwi_nn : le zero (wRest i) := by
          by_cases hi : i = 0
          · simp only [wRest, hi, ite_true]; exact le_refl zero
          · simp only [wRest, hi, ite_false]; exact hw_nn i
        have habs_wi : fAbs (wRest i) = wRest i := by
          unfold fAbs
          simp only [hwi_nn, ite_true]
        rw [habs_wi]
        exact mul_le_mul_of_nonneg_left (hV_bound i c) hwi_nn
      have h3 : finSum (fun i => mul (wRest i) M) = mul (finSum wRest) M := by
        rw [finSum_congr (fun i => mul_comm (wRest i) M), finSum_scale_left, mul_comm]
      have h4 : le (mul (finSum wRest) M) (mul eps M) :=
        mul_le_mul_of_nonneg_right hrest_le hM_nn
      exact le_trans h1 (le_trans h2 (by rw [h3]; exact h4))
    have hdot := dot_abs_le_l1_box (w := Wo r) (x := attnMix w V) (mul_nonneg heps_nn hM_nn) hmix_box
    exact hdot
  · intro p hwp r
    exact attnHeadOut_concentrated hw_nn hw_sum hwp r

/-- Strict inequality `a < b` in `[LinearOrderedField F]`. -/
def fLt (a b : F) : Prop := le a b ∧ a ≠ b

private theorem fLt_trans {a b c : F} (h1 : fLt a b) (h2 : fLt b c) : fLt a c := by
  refine ⟨le_trans h1.1 h2.1, ?_⟩
  intro heq
  subst heq
  exact h1.2 (le_antisymm h1.1 h2.1)

private theorem fLt_of_le_of_lt {a b c : F} (h1 : le a b) (h2 : fLt b c) : fLt a c := by
  refine ⟨le_trans h1 h2.1, ?_⟩
  intro heq
  subst heq
  exact h2.2 (le_antisymm h2.1 h1)

/-- **Theorem 71 (`sr_latch_turn_reset_sound`)**:
    Multi-Turn NABI SR-Latch Priority & Turn-Reset Soundness.
    Given strict attention-logit priority `sNoise < sBos < sSet < sReset` and
    zero-value sinks at BOS (`V 0 = 0`) and Turn-Reset (`V u = 0`):
      1. **Idle / Non-Linked Turn** (no SET, no RESET): BOS `0` is the unique strict
         score maximizer and any weight concentrating on it outputs exact `zero`.
      2. **Active Latched Turn 1** (SET at `p ≠ 0`, no RESET): `p` is the unique strict
         score maximizer and broadcasts exact `V p @ W_O^T` persistently.
      3. **Unlatched Turn 2** (SET at `p ≠ 0`, RESET at `u ≠ 0, u ≠ p`): `u` strictly
         dominates both `p` and `0` as the unique maximizer, and because `V u = 0`,
         the latch cleanly resets its residual write back to exact `zero`. -/
theorem sr_latch_turn_reset_sound {t d m : Nat}
    (s : Fin (t + 1) → F)
    (w : Fin (t + 1) → F)
    (V : Fin (t + 1) → Fin d → F)
    (Wo : Fin m → Fin d → F)
    (sNoise sBos sSet sReset : F)
    (hord1 : fLt sNoise sBos)
    (hord2 : fLt sBos sSet)
    (hord3 : fLt sSet sReset)
    (hw_nn : ∀ i, le zero (w i))
    (hw_sum : finSum w = one)
    (hbos_zero : ∀ c, V 0 c = zero) :
    ((s 0 = sBos ∧ ∀ i, i ≠ 0 → le (s i) sNoise) →
      (∀ i, i ≠ 0 → fLt (s i) (s 0)) ∧
      (w 0 = one → ∀ r, attnHeadOut w V Wo r = zero)) ∧
    (∀ p : Fin (t + 1), p ≠ 0 →
      (s 0 = sBos ∧ s p = sSet ∧ ∀ i, i ≠ 0 → i ≠ p → le (s i) sNoise) →
      (∀ i, i ≠ p → fLt (s i) (s p)) ∧
      (w p = one → ∀ r, attnHeadOut w V Wo r = dot (Wo r) (V p))) ∧
    (∀ p u : Fin (t + 1), p ≠ 0 → u ≠ 0 → u ≠ p → (∀ c, V u c = zero) →
      (s 0 = sBos ∧ s p = sSet ∧ s u = sReset ∧
        ∀ i, i ≠ 0 → i ≠ p → i ≠ u → le (s i) sNoise) →
      (∀ i, i ≠ u → fLt (s i) (s u)) ∧
      (w u = one → ∀ r, attnHeadOut w V Wo r = zero)) := by
  have hNoise_lt_Set : fLt sNoise sSet := fLt_trans hord1 hord2
  have hBos_lt_Reset : fLt sBos sReset := fLt_trans hord2 hord3
  have hNoise_lt_Reset : fLt sNoise sReset := fLt_trans hNoise_lt_Set hord3
  refine ⟨?_, ?_, ?_⟩
  · rintro ⟨hs0, hrest⟩
    refine ⟨?_, ?_⟩
    · intro i hi
      rw [hs0]
      exact fLt_of_le_of_lt (hrest i hi) hord1
    · intro hw0 r
      rw [attnHeadOut_concentrated hw_nn hw_sum hw0 r]
      unfold dot
      rw [finSum_congr (fun c => by rw [hbos_zero c, mul_zero])]
      exact finSum_zero
  · rintro p _ ⟨hs0, hsp, hrest⟩
    refine ⟨?_, ?_⟩
    · intro i hip
      rw [hsp]
      by_cases hi0 : i = 0
      · subst hi0; rw [hs0]; exact hord2
      · exact fLt_of_le_of_lt (hrest i hi0 hip) hNoise_lt_Set
    · intro hwp r
      exact attnHeadOut_concentrated hw_nn hw_sum hwp r
  · rintro p u _ _ _ hVu_zero ⟨hs0, hsp, hsu, hrest⟩
    refine ⟨?_, ?_⟩
    · intro i hiu
      rw [hsu]
      by_cases hi0 : i = 0
      · subst hi0; rw [hs0]; exact hBos_lt_Reset
      · by_cases hip : i = p
        · subst hip; rw [hsp]; exact hord3
        · exact fLt_of_le_of_lt (hrest i hi0 hip hiu) hNoise_lt_Reset
    · intro hwu r
      rw [attnHeadOut_concentrated hw_nn hw_sum hwu r]
      unfold dot
      rw [finSum_congr (fun c => by rw [hVu_zero c, mul_zero])]
      exact finSum_zero

private theorem fLt_mul_pos {a b : F} (ha : fLt zero a) (hb : fLt zero b) :
    fLt zero (mul a b) := by
  refine ⟨mul_nonneg ha.1 hb.1, ?_⟩
  intro hzero
  have h1 : mul (inv a) (mul a b) = zero := by
    rw [← hzero, mul_zero]
  rw [← mul_assoc, inv_mul_cancel (Ne.symm ha.2), one_mul] at h1
  exact hb.2 h1.symm

private theorem fLt_inv_pos {a : F} (h01 : fLt (zero (F := F)) one) (ha : fLt zero a) :
    fLt zero (inv a) := by
  have hnn : le zero (inv a) := by
    by_cases h : le zero (inv a)
    · exact h
    · have hle : le (inv a) zero := le_of_not_le h
      have hmul := mul_le_mul_of_nonneg_left hle ha.1
      rw [mul_inv_cancel (Ne.symm ha.2), mul_zero] at hmul
      exact absurd (le_antisymm h01.1 hmul) h01.2
  refine ⟨hnn, ?_⟩
  intro heq
  have hmul : mul a (inv a) = zero := by rw [← heq, mul_zero]
  rw [mul_inv_cancel (Ne.symm ha.2)] at hmul
  exact h01.2 hmul.symm

private theorem fLt_sub_pos_of_fLt {a b : F} (h : fLt a b) : fLt zero (fSub b a) := by
  refine ⟨sub_nonneg_of_le h.1, ?_⟩
  intro hzero
  have heq : add (fSub b a) a = add zero a := congrArg (fun z => add z a) hzero.symm
  unfold fSub at heq
  rw [add_assoc, neg_add, add_zero, zero_add] at heq
  exact h.2 heq.symm

private theorem fLt_of_sub_pos {a b : F} (h : fLt zero (fSub b a)) : fLt a b := by
  refine ⟨le_of_sub_nonneg h.1, ?_⟩
  intro heq
  subst heq
  rw [sub_self] at h
  exact h.2 rfl

private theorem fLt_add_left {a b : F} (c : F) (h : fLt a b) : fLt (add c a) (add c b) := by
  refine ⟨add_le_add_left h.1 c, ?_⟩
  intro heq
  exact h.2 (add_left_cancel heq)

/-- Exact universal monotonicity of the Uniform Causal BOS-Clock `clock(i) = 1 - p1 / (i + 1)`:
    for ANY `p1 > 0` and ANY `0 < a < b` over `[LinearOrderedField F]`,
    `1 - p1 / a < 1 - p1 / b` (strictly increasing for all sequence lengths `T → ∞`). -/
theorem bos_clock_strictly_monotone
    (h01 : fLt (zero (F := F)) one)
    {p1 a b : F} (hp1 : fLt zero p1) (ha : fLt zero a) (hb : fLt zero b) (hab : fLt a b) :
    fLt (fSub one (fDiv p1 a)) (fSub one (fDiv p1 b)) := by
  have hia : fLt zero (inv a) := fLt_inv_pos h01 ha
  have hib : fLt zero (inv b) := fLt_inv_pos h01 hb
  have hba : fLt zero (fSub b a) := fLt_sub_pos_of_fLt hab
  have hprod : fLt zero (mul p1 (mul (fSub b a) (mul (inv a) (inv b)))) :=
    fLt_mul_pos hp1 (fLt_mul_pos hba (fLt_mul_pos hia hib))
  have halg :
      fSub (fSub one (fDiv p1 b)) (fSub one (fDiv p1 a)) =
      mul p1 (mul (fSub b a) (mul (inv a) (inv b))) := by
    unfold fSub fDiv
    rw [neg_add_distrib, neg_neg]
    have hstep1 : add (add one (neg (mul p1 (inv b)))) (add (neg one) (mul p1 (inv a))) =
        add (mul p1 (inv a)) (neg (mul p1 (inv b))) := by
      rw [add_assoc one, ← add_assoc (neg (mul p1 (inv b))) (neg one),
          add_comm (neg (mul p1 (inv b))) (neg one),
          add_assoc (neg one), ← add_assoc one (neg one), add_neg, zero_add, add_comm]
    rw [hstep1]
    have hstep2 : mul (add b (neg a)) (mul (inv a) (inv b)) = add (inv a) (neg (inv b)) := by
      rw [right_distrib]
      have hb_term : mul b (mul (inv a) (inv b)) = inv a := by
        rw [mul_comm (inv a) (inv b), ← mul_assoc, mul_inv_cancel (Ne.symm hb.2), one_mul]
      have ha_term : mul (neg a) (mul (inv a) (inv b)) = neg (inv b) := by
        rw [neg_mul, ← mul_assoc, mul_inv_cancel (Ne.symm ha.2), one_mul]
      rw [hb_term, ha_term]
    rw [hstep2, left_distrib, mul_neg]
  apply fLt_of_sub_pos
  rw [halg]
  exact hprod

/-- **Theorem 72 (`recency_clock_sr_latch_sound`)**:
    5-Stage Recency-Aware Multi-Turn NABI SR-Latch Soundness with Uniform Causal BOS-Clock.
    Given `0 < 1`, `p1 > 0`, strictly increasing event positions `0 < a_p1 < a_u2 < a_p2 < a_u3`
    (representing `p1 + 1 < u2 + 1 < p2 + 1 < u3 + 1`), clock scores `c(a) = 1 - p1 / a`,
    equal event base score `sEvt` (`SET` and norm-matched `RESET`), BOS score `sBos`,
    noise ceiling `sNoise < sBos < sEvt + c(a_p1)`, and zero-value sinks `V 0 = 0`, `V u2 = 0`, `V u3 = 0`:
      1. **BOS-Clock Strict Monotonicity**: `c(a_p1) < c(a_u2) < c(a_p2) < c(a_u3)`.
      2. **Idle (no events)**: `0` is the unique strict maximizer → outputs exact `zero`.
      3. **Turn 1 Latched (`p1`)**: `p1` is the unique strict maximizer → broadcasts `V p1 @ W_O^T` (Skill A).
      4. **Turn 2 Unlatched (`p1, u2`)**: `u2` strictly beats `p1` → outputs exact `zero`.
      5. **Turn 2 Re-Latched (`p1, u2, p2`)**: `p2` strictly beats both `u2` and `p1` → broadcasts `V p2 @ W_O^T` (Skill B).
      6. **Turn 3 Unlatched (`p1, u2, p2, u3`)**: `u3` strictly beats `p2, u2, p1` → outputs exact `zero`. -/
theorem recency_clock_sr_latch_sound {t d m : Nat}
    (h01 : fLt (zero (F := F)) one)
    (s : Fin (t + 1) → F)
    (w : Fin (t + 1) → F)
    (V : Fin (t + 1) → Fin d → F)
    (Wo : Fin m → Fin d → F)
    (p1_pos a_p1 a_u2 a_p2 a_u3 sNoise sBos sEvt : F)
    (hp1_pos : fLt zero p1_pos)
    (ha1 : fLt zero a_p1)
    (h12 : fLt a_p1 a_u2)
    (h23 : fLt a_u2 a_p2)
    (h34 : fLt a_p2 a_u3)
    (hnb : fLt sNoise sBos)
    (hbe : fLt sBos (add sEvt (fSub one (fDiv p1_pos a_p1))))
    (hw_nn : ∀ i, le zero (w i))
    (hw_sum : finSum w = one)
    (hbos_zero : ∀ c, V 0 c = zero) :
    let c1 := fSub one (fDiv p1_pos a_p1)
    let c2 := fSub one (fDiv p1_pos a_u2)
    let c3 := fSub one (fDiv p1_pos a_p2)
    let c4 := fSub one (fDiv p1_pos a_u3)
    (fLt c1 c2 ∧ fLt c2 c3 ∧ fLt c3 c4) ∧
    ((s 0 = sBos ∧ ∀ i, i ≠ 0 → le (s i) sNoise) →
      (∀ i, i ≠ 0 → fLt (s i) (s 0)) ∧
      (w 0 = one → ∀ r, attnHeadOut w V Wo r = zero)) ∧
    (∀ p1 : Fin (t + 1), p1 ≠ 0 →
      (s 0 = sBos ∧ s p1 = add sEvt c1 ∧ ∀ i, i ≠ 0 → i ≠ p1 → le (s i) sNoise) →
      (∀ i, i ≠ p1 → fLt (s i) (s p1)) ∧
      (w p1 = one → ∀ r, attnHeadOut w V Wo r = dot (Wo r) (V p1))) ∧
    (∀ p1 u2 : Fin (t + 1), p1 ≠ 0 → u2 ≠ 0 → u2 ≠ p1 → (∀ c, V u2 c = zero) →
      (s 0 = sBos ∧ s p1 = add sEvt c1 ∧ s u2 = add sEvt c2 ∧
        ∀ i, i ≠ 0 → i ≠ p1 → i ≠ u2 → le (s i) sNoise) →
      (∀ i, i ≠ u2 → fLt (s i) (s u2)) ∧
      (w u2 = one → ∀ r, attnHeadOut w V Wo r = zero)) ∧
    (∀ p1 u2 p2 : Fin (t + 1),
      p1 ≠ 0 → u2 ≠ 0 → p2 ≠ 0 → u2 ≠ p1 → p2 ≠ p1 → p2 ≠ u2 →
      (s 0 = sBos ∧ s p1 = add sEvt c1 ∧ s u2 = add sEvt c2 ∧ s p2 = add sEvt c3 ∧
        ∀ i, i ≠ 0 → i ≠ p1 → i ≠ u2 → i ≠ p2 → le (s i) sNoise) →
      (∀ i, i ≠ p2 → fLt (s i) (s p2)) ∧
      (w p2 = one → ∀ r, attnHeadOut w V Wo r = dot (Wo r) (V p2))) ∧
    (∀ p1 u2 p2 u3 : Fin (t + 1),
      p1 ≠ 0 → u2 ≠ 0 → p2 ≠ 0 → u3 ≠ 0 →
      u2 ≠ p1 → p2 ≠ p1 → p2 ≠ u2 → u3 ≠ p1 → u3 ≠ u2 → u3 ≠ p2 →
      (∀ c, V u3 c = zero) →
      (s 0 = sBos ∧ s p1 = add sEvt c1 ∧ s u2 = add sEvt c2 ∧
        s p2 = add sEvt c3 ∧ s u3 = add sEvt c4 ∧
        ∀ i, i ≠ 0 → i ≠ p1 → i ≠ u2 → i ≠ p2 → i ≠ u3 → le (s i) sNoise) →
      (∀ i, i ≠ u3 → fLt (s i) (s u3)) ∧
      (w u3 = one → ∀ r, attnHeadOut w V Wo r = zero)) := by
  have ha2 : fLt zero a_u2 := fLt_trans ha1 h12
  have ha3 : fLt zero a_p2 := fLt_trans ha2 h23
  have ha4 : fLt zero a_u3 := fLt_trans ha3 h34
  have hc12 : fLt (fSub one (fDiv p1_pos a_p1)) (fSub one (fDiv p1_pos a_u2)) :=
    bos_clock_strictly_monotone h01 hp1_pos ha1 ha2 h12
  have hc23 : fLt (fSub one (fDiv p1_pos a_u2)) (fSub one (fDiv p1_pos a_p2)) :=
    bos_clock_strictly_monotone h01 hp1_pos ha2 ha3 h23
  have hc34 : fLt (fSub one (fDiv p1_pos a_p2)) (fSub one (fDiv p1_pos a_u3)) :=
    bos_clock_strictly_monotone h01 hp1_pos ha3 ha4 h34
  have hs12 : fLt (add sEvt (fSub one (fDiv p1_pos a_p1))) (add sEvt (fSub one (fDiv p1_pos a_u2))) :=
    fLt_add_left sEvt hc12
  have hs23 : fLt (add sEvt (fSub one (fDiv p1_pos a_u2))) (add sEvt (fSub one (fDiv p1_pos a_p2))) :=
    fLt_add_left sEvt hc23
  have hs34 : fLt (add sEvt (fSub one (fDiv p1_pos a_p2))) (add sEvt (fSub one (fDiv p1_pos a_u3))) :=
    fLt_add_left sEvt hc34
  have hns1 : fLt sNoise (add sEvt (fSub one (fDiv p1_pos a_p1))) := fLt_trans hnb hbe
  have hbs2 : fLt sBos (add sEvt (fSub one (fDiv p1_pos a_u2))) := fLt_trans hbe hs12
  have hns2 : fLt sNoise (add sEvt (fSub one (fDiv p1_pos a_u2))) := fLt_trans hnb hbs2
  have hs13 : fLt (add sEvt (fSub one (fDiv p1_pos a_p1))) (add sEvt (fSub one (fDiv p1_pos a_p2))) :=
    fLt_trans hs12 hs23
  have hbs3 : fLt sBos (add sEvt (fSub one (fDiv p1_pos a_p2))) := fLt_trans hbs2 hs23
  have hns3 : fLt sNoise (add sEvt (fSub one (fDiv p1_pos a_p2))) := fLt_trans hnb hbs3
  have hs14 : fLt (add sEvt (fSub one (fDiv p1_pos a_p1))) (add sEvt (fSub one (fDiv p1_pos a_u3))) :=
    fLt_trans hs13 hs34
  have hs24 : fLt (add sEvt (fSub one (fDiv p1_pos a_u2))) (add sEvt (fSub one (fDiv p1_pos a_u3))) :=
    fLt_trans hs23 hs34
  have hbs4 : fLt sBos (add sEvt (fSub one (fDiv p1_pos a_u3))) := fLt_trans hbs3 hs34
  have hns4 : fLt sNoise (add sEvt (fSub one (fDiv p1_pos a_u3))) := fLt_trans hnb hbs4
  refine ⟨⟨hc12, hc23, hc34⟩, ?_, ?_, ?_, ?_, ?_⟩
  · rintro ⟨hs0, hrest⟩
    refine ⟨fun i hi => by rw [hs0]; exact fLt_of_le_of_lt (hrest i hi) hnb, ?_⟩
    intro hw0 r
    rw [attnHeadOut_concentrated hw_nn hw_sum hw0 r]
    unfold dot
    rw [finSum_congr (fun c => by rw [hbos_zero c, mul_zero])]
    exact finSum_zero
  · rintro p1 _ ⟨hs0, hsp1, hrest⟩
    refine ⟨?_, fun hwp1 r => attnHeadOut_concentrated hw_nn hw_sum hwp1 r⟩
    intro i hi
    rw [hsp1]
    by_cases hi0 : i = 0
    · subst hi0; rw [hs0]; exact hbe
    · exact fLt_of_le_of_lt (hrest i hi0 hi) hns1
  · rintro p1 u2 _ _ _ hVu2 ⟨hs0, hsp1, hsu2, hrest⟩
    refine ⟨?_, ?_⟩
    · intro i hi
      rw [hsu2]
      by_cases hi0 : i = 0
      · subst hi0; rw [hs0]; exact hbs2
      · by_cases hip1 : i = p1
        · subst hip1; rw [hsp1]; exact hs12
        · exact fLt_of_le_of_lt (hrest i hi0 hip1 hi) hns2
    · intro hwu2 r
      rw [attnHeadOut_concentrated hw_nn hw_sum hwu2 r]
      unfold dot
      rw [finSum_congr (fun c => by rw [hVu2 c, mul_zero])]
      exact finSum_zero
  · rintro p1 u2 p2 _ _ _ _ _ _ ⟨hs0, hsp1, hsu2, hsp2, hrest⟩
    refine ⟨?_, fun hwp2 r => attnHeadOut_concentrated hw_nn hw_sum hwp2 r⟩
    intro i hi
    rw [hsp2]
    by_cases hi0 : i = 0
    · subst hi0; rw [hs0]; exact hbs3
    · by_cases hip1 : i = p1
      · subst hip1; rw [hsp1]; exact hs13
      · by_cases hiu2 : i = u2
        · subst hiu2; rw [hsu2]; exact hs23
        · exact fLt_of_le_of_lt (hrest i hi0 hip1 hiu2 hi) hns3
  · rintro p1 u2 p2 u3 _ _ _ _ _ _ _ _ _ _ hVu3 ⟨hs0, hsp1, hsu2, hsp2, hsu3, hrest⟩
    refine ⟨?_, ?_⟩
    · intro i hi
      rw [hsu3]
      by_cases hi0 : i = 0
      · subst hi0; rw [hs0]; exact hbs4
      · by_cases hip1 : i = p1
        · subst hip1; rw [hsp1]; exact hs14
        · by_cases hiu2 : i = u2
          · subst hiu2; rw [hsu2]; exact hs24
          · by_cases hip2 : i = p2
            · subst hip2; rw [hsp2]; exact hs34
            · exact fLt_of_le_of_lt (hrest i hi0 hip1 hiu2 hip2 hi) hns4
    · intro hwu3 r
      rw [attnHeadOut_concentrated hw_nn hw_sum hwu3 r]
      unfold dot
      rw [finSum_congr (fun c => by rw [hVu3 c, mul_zero])]
      exact finSum_zero

end NeuralLinker

end NeruneVerify
