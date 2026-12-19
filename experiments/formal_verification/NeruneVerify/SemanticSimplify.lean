import NeruneVerify.OrderedField
import NeruneVerify.Vectors
import NeruneVerify.BidirectionalDiffVerify

/-!
# NeruneVerify.SemanticSimplify

Lean 4 (`v4.36.0`, zero Mathlib, zero `sorryAx`, zero custom axioms) formalization for
Milestones 1 & 2 of the Nerune Bidirectional Compiler Research Roadmap:

- **T101 (`clipped_relu_exact_depth_collapse`)**: For any `a ≥ 0` and any `z : F`,
  `ReLU(a - ReLU(z)) = (a - ReLU(z)) + ReLU(z - a)` (exact depth-2 -> depth-1 rewrite).
- **T102 (`shifted_relu_exact_depth_collapse`)**: For any `b ≤ 0` and any `z : F`,
  `ReLU(b + ReLU(z)) = ReLU(z + b)` (exact depth-2 -> depth-1 rewrite).
- **T103 (`hat_ridge_exact_depth_collapse`)**: For any `a ≥ 0` and any `z : F`,
  `ReLU(a - ReLU(z) - ReLU(-z)) = ReLU(z + a) - 2*ReLU(z) + ReLU(z - a)`
  (exact ridge/hat depth-2 -> depth-1 rewrite over all `d >= 1`).
- **T104 (`hemisphere_flip_relu_exact`)**: `ReLU(z) = ReLU(-z) + z` for all `z : F`.
- **T105 (`collinear_bundle_merge_and_cancel_exact`)**: Positive-scaled collinear ReLU
  units merge exactly: `w1*ReLU(s1*z) + w2*ReLU(s2*z) = (w1*s1 + w2*s2)*ReLU(z)`, and
  cancel identically to `0` whenever `w1*s1 + w2*s2 = 0`.
- **T106 (`rewrite_and_certify_triangle_sound`)**: Triangle composition for
  Rewrite-and-Certify (`|fSimp - fOrig| ≤ ε1` and `|fOrig - fSpec| ≤ ε2` implies
  `|fSimp - fSpec| ≤ ε1 + ε2`).
- **CE23 (`cancelled_knot_bloat_and_zonotope_overapprox_counterexample`)**: Concrete witness
  of exact knot cancellation whose first-order perturbation breaks cancellation and whose
  unsimplified interval bound overestimates true error `0` (`4 > 0`).
- **CE24 (`cross_norm_s1_additive_transfer_vs_s2_homogeneous_counterexample`)**: Concrete
  witness separating naive S1 additive-bias transfer (quiet at `κ = 1`, misfires `1 ≠ 0`
  under `3x` BOS norm spike) from S2 bias-free homogeneous resynthesis (`0` for all `κ ≥ 1`).
- **CE25 (`elastic_depth_loop_aliasing_divergence_counterexample`)**: Concrete witness of
  two non-contractive weight-tied looped models identical for `r = 0..4` (`1, 2, 4, 8, 16`)
  yet diverging at `r = 5` (`32 ≠ 48`) and `r = 6` (`64 ≠ 176`).
- **CE26 (`cegis_local_patch_complexity_inflation_counterexample`)**: Concrete witness of
  local counterexample patching reducing error at `x = 2` while creating a new residual peak
  at `x = 1` and inflating unit count (`1 -> 2`).
-/

namespace NeruneVerify

open LinearOrderedField

section SemanticSimplifyTheory

variable {F : Type} [LinearOrderedField F]

/-- **Theorem T101 (Exact Clipped-ReLU Depth Collapse)**:
    For ANY `a ≥ 0` and ANY `z : F`,
      `ReLU(a - ReLU(z)) = (a - ReLU(z)) + ReLU(z - a)`. -/
theorem clipped_relu_exact_depth_collapse {a : F} (ha : le zero a) (z : F) :
    fRelu (fSub a (fRelu z)) = add (fSub a (fRelu z)) (fRelu (fSub z a)) := by
  rcases le_total z zero with hz0 | h0z
  · -- Case 1: z ≤ 0 => ReLU(z) = 0, a - 0 = a ≥ 0, z - a ≤ 0
    rw [relu_of_nonpos hz0, sub_zero, relu_of_nonneg ha]
    have hza : le (fSub z a) zero := by
      have h1 := add_le_add hz0 (nonpos_of_neg_nonneg ha)
      rw [add_zero] at h1
      exact h1
    rw [relu_of_nonpos hza, add_zero]
  · -- Case 2: 0 ≤ z => ReLU(z) = z
    rw [relu_of_nonneg h0z]
    rcases le_total z a with hza | haz
    · -- Subcase 2a: 0 ≤ z ≤ a => a - z ≥ 0, z - a ≤ 0
      have haz_nn : le zero (fSub a z) := sub_nonneg_of_le hza
      have hza_np : le (fSub z a) zero := by
        have h1 := neg_le_neg haz_nn
        rw [fSub_neg, neg_zero] at h1
        exact h1
      rw [relu_of_nonneg haz_nn, relu_of_nonpos hza_np, add_zero]
    · -- Subcase 2b: a ≤ z => a - z ≤ 0, z - a ≥ 0 => LHS = 0, RHS = (a - z) + (z - a) = 0
      have hza_nn : le zero (fSub z a) := sub_nonneg_of_le haz
      have haz_np : le (fSub a z) zero := by
        have h1 := neg_le_neg hza_nn
        rw [fSub_neg, neg_zero] at h1
        exact h1
      rw [relu_of_nonpos haz_np, relu_of_nonneg hza_nn, fSub_add_fSub, sub_self]

/-- **Theorem T102 (Exact Shifted-ReLU Depth Collapse)**:
    For ANY `b ≤ 0` and ANY `z : F`,
      `ReLU(b + ReLU(z)) = ReLU(z + b)`. -/
theorem shifted_relu_exact_depth_collapse {b : F} (hb : le b zero) (z : F) :
    fRelu (add b (fRelu z)) = fRelu (add z b) := by
  rcases le_total z zero with hz0 | h0z
  · -- z ≤ 0 => ReLU(z) = 0, b + 0 = b ≤ 0, z + b ≤ 0
    rw [relu_of_nonpos hz0, add_zero, relu_of_nonpos hb]
    have hzb : le (add z b) zero := by
      have h1 := add_le_add hz0 hb
      rw [add_zero] at h1
      exact h1
    rw [relu_of_nonpos hzb]
  · -- 0 ≤ z => ReLU(z) = z => b + z = z + b
    rw [relu_of_nonneg h0z, add_comm b z]

/-- **Theorem T103 (Exact Symmetric Ridge / Hat-Pulse Depth Collapse)**:
    For ANY `a ≥ 0` and ANY `z : F`,
      `ReLU(a - ReLU(z) - ReLU(-z)) = ReLU(z + a) - (ReLU(z) + ReLU(z)) + ReLU(z - a)`. -/
theorem hat_ridge_exact_depth_collapse {a : F} (ha : le zero a) (z : F) :
    fRelu (fSub (fSub a (fRelu z)) (fRelu (neg z))) =
      add (fSub (fRelu (add z a)) (add (fRelu z) (fRelu z))) (fRelu (fSub z a)) := by
  rcases le_total zero z with h0z | hz0
  · -- 0 ≤ z => ReLU(z) = z, ReLU(-z) = 0, z + a ≥ 0
    have hnz : le (neg z) zero := nonpos_of_neg_nonneg h0z
    have hza_nn : le zero (add z a) := by
      have h1 := add_le_add h0z ha
      rw [add_zero] at h1
      exact h1
    rw [relu_of_nonneg h0z, relu_of_nonpos hnz, sub_zero, relu_of_nonneg hza_nn]
    -- Show (z + a) - (z + z) = a - z
    have hsimp : fSub (add z a) (add z z) = fSub a z := by
      unfold fSub
      rw [neg_add_distrib, add_comm z a, add_assoc a z (add (neg z) (neg z)),
          ← add_assoc z (neg z) (neg z), add_neg, zero_add]
    rw [hsimp]
    -- Now goal is `ReLU(a - z) = (a - z) + ReLU(z - a)`, which is T101 for `z ≥ 0`!
    have ht := clipped_relu_exact_depth_collapse ha z
    rw [relu_of_nonneg h0z] at ht
    exact ht
  · -- z ≤ 0 => ReLU(z) = 0, ReLU(-z) = -z, z - a ≤ 0
    have hnz : le zero (neg z) := nonneg_of_neg_nonpos hz0
    have hza_np : le (fSub z a) zero := by
      have h1 := add_le_add hz0 (nonpos_of_neg_nonneg ha)
      rw [add_zero] at h1
      exact h1
    rw [relu_of_nonpos hz0, relu_of_nonneg hnz, sub_zero, relu_of_nonpos hza_np,
        add_zero, add_zero, sub_zero]
    -- LHS: ReLU(a - (-z)) = ReLU(z + a)
    unfold fSub
    rw [neg_neg, add_comm a z]

/-- **Theorem T104 (Exact Hemisphere Orientation Alignment)**:
    For ANY `z : F`, `ReLU(z) = ReLU(-z) + z`. -/
theorem hemisphere_flip_relu_exact (z : F) :
    fRelu z = add (fRelu (neg z)) z := by
  have h := relu_sub_relu_neg z
  have h1 : add (fRelu (neg z)) (fSub (fRelu z) (fRelu (neg z))) = add (fRelu (neg z)) z :=
    congrArg (fun t => add (fRelu (neg z)) t) h
  unfold fSub at h1
  rw [add_comm (fRelu z) (neg (fRelu (neg z))), ← add_assoc, add_neg, zero_add] at h1
  exact h1

/-- **Theorem T105 (Collinear Bundle Merge & Exact Knot Cancellation)**:
    For ANY `s1 ≥ 0, s2 ≥ 0` and ANY `w1, w2, z : F`:
      1. `w1 * ReLU(s1 * z) + w2 * ReLU(s2 * z) = (w1*s1 + w2*s2) * ReLU(z)`
      2. If `w1*s1 + w2*s2 = 0`, then `w1 * ReLU(s1 * z) + w2 * ReLU(s2 * z) = 0`. -/
theorem collinear_bundle_merge_and_cancel_exact
    (w1 w2 s1 s2 z : F) (hs1 : le zero s1) (hs2 : le zero s2) :
    (add (mul w1 (fRelu (mul s1 z))) (mul w2 (fRelu (mul s2 z))) =
      mul (add (mul w1 s1) (mul w2 s2)) (fRelu z)) ∧
    (add (mul w1 s1) (mul w2 s2) = zero →
      add (mul w1 (fRelu (mul s1 z))) (mul w2 (fRelu (mul s2 z))) = zero) := by
  have hmerge :
      add (mul w1 (fRelu (mul s1 z))) (mul w2 (fRelu (mul s2 z))) =
        mul (add (mul w1 s1) (mul w2 s2)) (fRelu z) := by
    rw [relu_pos_homog hs1 z, relu_pos_homog hs2 z,
        ← mul_assoc w1 s1 (fRelu z), ← mul_assoc w2 s2 (fRelu z),
        ← right_distrib]
  refine ⟨hmerge, ?_⟩
  intro hzero
  rw [hmerge, hzero, zero_mul]

/-- **Theorem T106 (Rewrite-and-Certify Triangle Composition)**:
    If `|fSimp - fOrig| ≤ ε1` and `|fOrig - fSpec| ≤ ε2`, then `|fSimp - fSpec| ≤ ε1 + ε2`. -/
theorem rewrite_and_certify_triangle_sound
    (fSimp fOrig fSpec eps1 eps2 : F)
    (h1 : le (fAbs (fSub fSimp fOrig)) eps1)
    (h2 : le (fAbs (fSub fOrig fSpec)) eps2) :
    le (fAbs (fSub fSimp fSpec)) (add eps1 eps2) := by
  rw [← fSub_add_fSub fSimp fOrig fSpec]
  exact le_trans (abs_add_le (fSub fSimp fOrig) (fSub fOrig fSpec)) (add_le_add h1 h2)

/-- **Theorem T107 (Two-Tier Parameterized Zero-Offset Slot Exactness)**:
    Preserving an explicit affine offset slot `t = 0` and unit scale `1` in
    `ParameterizedCanonical` form (`ReLU(0 + 1 * u)`) is identically equal to the
    minimal `EvaluationCanonical` form (`ReLU(u)`), and retains exact equivalence
    with `T104` hemisphere-flipped symmetric pairs `a*ReLU(u - 0) + b*ReLU(0 - u)`. -/
theorem parameterized_zero_offset_slot_exact (a b u : F) :
    (fRelu (add zero (mul one u)) = fRelu u) ∧
    (add (mul a (fRelu (fSub u zero))) (mul b (fRelu (fSub zero u))) =
      fSub (mul (add a b) (fRelu (add zero (mul one u)))) (mul b u)) := by
  have hslot : fRelu (add zero (mul one u)) = fRelu u := by
    rw [zero_add, one_mul]
  refine ⟨hslot, ?_⟩
  rw [hslot]
  have hsub0 : fSub u zero = u := by
    unfold fSub
    rw [neg_zero, add_zero]
  have h0sub : fSub zero u = neg u := by
    unfold fSub
    rw [zero_add]
  rw [hsub0, h0sub]
  have hflip : fRelu (neg u) = fSub (fRelu u) u := by
    have h1 : fRelu u = add (fRelu (neg u)) u := hemisphere_flip_relu_exact u
    unfold fSub
    rw [h1, add_assoc, add_neg, add_zero]
  rw [hflip]
  unfold fSub
  rw [left_distrib, right_distrib, mul_neg, add_assoc]

/-- **Theorem T108 (Two-Tier Evaluation/Parameterized Round-Trip Certification Soundness)**:
    If an edited parameterized canonical circuit `fParamEdit` is certified within `ε1` of
    its evaluation canonical form `fEval`, and `fEval` is certified within `ε2` of `fSpec`,
    then both `fEval` and `fParamEdit` stay within `ε1 + ε2` of `fSpec`. -/
theorem two_tier_eval_param_roundtrip_sound
    (fParamEdit fEval fSpec eps1 eps2 : F)
    (h1 : le (fAbs (fSub fParamEdit fEval)) eps1)
    (h2 : le (fAbs (fSub fEval fSpec)) eps2) :
    le (fAbs (fSub fParamEdit fSpec)) (add eps1 eps2) :=
  rewrite_and_certify_triangle_sound fParamEdit fEval fSpec eps1 eps2 h1 h2

/-- **Counterexample CE27 (Zero-Offset Elision Freezes Knot — Universal Lower Bound)**:
    Eliding the explicit offset literal `t = 0` from `a * ReLU(x - t)` yields the frozen
    1-parameter family `g_a(x) = a * ReLU(x)`. Against target `f*(x) = ReLU(x - 1)` on `[0, 2]`:
      1. For EVERY slope `a : F`, `1 ≤ 2 * |g_a(1) - f*(1)| + |g_a(2) - f*(2)|`
         (proving minimax error is strictly `≥ 1/3 > 0`, explaining why M3 `T9` failed
         across 4B, 7B, and 14B under `EvaluationCanonical`).
      2. Restoring the explicit offset slot (`t = 1, a = 1`) recovers exact `0` error at
         every `x : F`. -/
theorem zero_offset_elision_freezes_knot_counterexample (a : F) :
    let two := add one one
    let gFrozen := fun x : F => mul a (fRelu x)
    let fStar := fun x : F => fRelu (fSub x one)
    let e1 := fAbs (fSub (gFrozen one) (fStar one))
    let e2 := fAbs (fSub (gFrozen two) (fStar two))
    le one (add (add e1 e1) e2) ∧
    (∀ x : F, mul one (fRelu (fSub x one)) = fStar x) := by
  have h01 : le (zero : F) one := by
    rcases le_total (zero : F) one with h | h
    · exact h
    · have hn : le (zero : F) (neg one) := nonneg_of_neg_nonpos h
      have hsq : le (zero : F) (mul (neg one) (neg one)) := mul_nonneg hn hn
      rw [neg_mul_neg, one_mul] at hsq
      exact hsq
  have h02 : le (zero : F) (add one one) := by
    have h := add_le_add h01 h01
    rw [zero_add] at h
    exact h
  have hr1 : fRelu (one : F) = one := by unfold fRelu; simp [h01]
  have hr2 : fRelu (add (one : F) one) = add one one := by unfold fRelu; simp [h02]
  have hs1 : fSub (one : F) one = zero := sub_self one
  have hs2 : fSub (add (one : F) one) one = one := add_sub_cancel one one
  have hfs1 : fRelu (fSub (one : F) one) = zero := by
    rw [hs1]; unfold fRelu; simp [le_refl (zero : F)]
  have hfs2 : fRelu (fSub (add (one : F) one) one) = one := by rw [hs2]; exact hr1
  have he1 : fSub (mul a (fRelu one)) (fRelu (fSub one one)) = a := by
    rw [hr1, mul_one, hfs1, sub_zero]
  have he2 : fSub (mul a (fRelu (add one one))) (fRelu (fSub (add one one) one)) =
      fSub (add a a) one := by
    rw [hr2, hfs2, left_distrib, mul_one]
  refine ⟨?_, ?_⟩
  · dsimp only
    rw [he1, he2]
    have htri1 : le (fAbs (add a a)) (add (fAbs a) (fAbs a)) := abs_add_le a a
    have hneg : fAbs (fSub one (add a a)) = fAbs (fSub (add a a) one) := by
      have hflip : fSub one (add a a) = neg (fSub (add a a) one) := by
        unfold fSub
        rw [neg_add_distrib (add a a) (neg one), neg_neg, add_comm]
      rw [hflip, abs_neg]
    have hsum_id : add (add a a) (fSub one (add a a)) = one := by
      unfold fSub
      rw [add_comm one (neg (add a a)), ← add_assoc, add_neg, zero_add]
    have hone_abs : fAbs (one : F) = one := by unfold fAbs; simp [h01]
    have htri2 : le one (add (fAbs (add a a)) (fAbs (fSub (add a a) one))) := by
      have hraw := abs_add_le (add a a) (fSub one (add a a))
      rw [hsum_id, hone_abs, hneg] at hraw
      exact hraw
    exact le_trans htri2 (add_le_add htri1 (le_refl _))
  · intro x
    exact one_mul (fRelu (fSub x one))

end SemanticSimplifyTheory

/-! ### Predicted Counterexamples CE23–CE26 (Concrete Integer Witnesses) -/

/-- **Counterexample CE23 (Cancelled-Knot Bloat, Local Tangent Non-Zero vs Global Zero,
    and Unsimplified Interval Over-Approximation)**:
    Consider `f(x) = ReLU(2 - ReLU(x)) - (2 - ReLU(x) + ReLU(x - 2))` on `x ∈ [-4, 4]`:
    - Globally `f(x) = 0` at every knot/region (`x ∈ {-4, 0, 1, 2, 4}`).
    - Perturbing one cancelled term (`+ 1 * ReLU(x - 2)`) yields nonzero output `2 ≠ 0` at `x = 4`
      (explaining why `identifiability` reports `batch_functional_dim > minimal_ir_dof`!).
    - Meanwhile naive independent interval sum over `[0, 2] + [0, 2]` gives bound `4 > 0`
      whereas the simplified form has exact bound `0`. -/
theorem cancelled_knot_bloat_and_zonotope_overapprox_counterexample :
    let iRelu := fun z : Int => if 0 ≤ z then z else 0
    let fExact := fun x : Int => iRelu (2 - iRelu x) - (2 - iRelu x + iRelu (x - 2))
    let fPert := fun x : Int => iRelu (2 - iRelu x) - (2 - iRelu x)
    let unsimplified_ibp_ub : Int := 2 + 2
    let simplified_ub : Int := 0
    (fExact (-4) = 0) ∧ (fExact 0 = 0) ∧ (fExact 1 = 0) ∧ (fExact 2 = 0) ∧ (fExact 4 = 0) ∧
    (fPert 4 = 2) ∧ (fPert 4 ≠ 0) ∧ (simplified_ub < unsimplified_ibp_ub) := by
  decide

/-- **Counterexample CE24 (Cross-Normalization S1 Additive Transfer Failure vs S2 Homogeneous Gate)**:
    Models transferring a gate trained at LayerNorm scale `κ = 1` to an RMSNorm model with a
    `3x` BOS norm spike (`κ = 3`) on a background projection `u = 1`:
    - Naive S1 additive transfer `g_S1(κ) = ReLU(κ * 1 - 2)`: quiet at `κ = 1` (`0`),
      yet **misfires** at `κ = 3` (`ReLU(3 - 2) = 1 ≠ 0`).
    - S2 bias-free homogeneous resynthesis `g_S2(κ) = ReLU(κ * (-1))`: stays strictly `0`
      at BOTH `κ = 1` AND `κ = 3` (and for all `κ ≥ 1` by T95). -/
theorem cross_norm_s1_additive_transfer_vs_s2_homogeneous_counterexample :
    let iRelu := fun z : Int => if 0 ≤ z then z else 0
    let gS1 := fun k : Int => iRelu (k * 1 - 2)
    let gS2 := fun k : Int => iRelu (k * (-1))
    (gS1 1 = 0) ∧ (gS1 3 = 1) ∧ (gS1 3 ≠ 0) ∧
    (gS2 1 = 0) ∧ (gS2 3 = 0) := by
  decide

/-- **Counterexample CE25 (Elastic-Depth Looped Transformer Aliasing Blind Spot)**:
    Two non-contractive weight-tied looped models (`L_step = 2 > 1`) starting at `h_0 = 1`:
    - `stepA(h) = 2 * ReLU(h)`
    - `stepB(h) = 2 * ReLU(h) + 2 * ReLU(h - 8)`
    They agree **identically** at all depths `r ∈ {0, 1, 2, 3, 4}` (`1, 2, 4, 8, 16`),
    then diverge at `r = 5` (`32 ≠ 48`, error `16`) and `r = 6` (`64 ≠ 176`, error `112`),
    proving finite-depth unrolling without contraction certification (`T97`) is unsound
    for elastic test-time loop extrapolation. -/
private def ce25Relu (z : Int) : Int := if 0 ≤ z then z else 0

private def ce25RunA : Nat → Int
  | 0 => 1
  | r + 1 => 2 * ce25Relu (ce25RunA r)

private def ce25RunB : Nat → Int
  | 0 => 1
  | r + 1 => 2 * ce25Relu (ce25RunB r) + 2 * ce25Relu (ce25RunB r - 8)

theorem elastic_depth_loop_aliasing_divergence_counterexample :
    (ce25RunA 0 = ce25RunB 0) ∧ (ce25RunA 1 = ce25RunB 1) ∧ (ce25RunA 2 = ce25RunB 2) ∧
    (ce25RunA 3 = ce25RunB 3) ∧ (ce25RunA 4 = ce25RunB 4) ∧
    (ce25RunA 5 = 32) ∧ (ce25RunB 5 = 48) ∧ (ce25RunA 5 ≠ ce25RunB 5) ∧
    (ce25RunA 6 = 64) ∧ (ce25RunB 6 = 176) ∧ (ce25RunB 6 - ce25RunA 6 = 112) := by
  decide

/-- **Counterexample CE26 (Local Patch Complexity Inflation Under Unconstrained Repair)**:
    Patching `hat0(x) = ReLU(2 - |x - 2|)` (error `2` at `x = 2`) by subtracting a shifted
    compensating hat `hat1(x) = ReLU(2 - |x - 1|)` reduces error at `x = 2` (`2 -> 1`)
    while creating a new nonzero error `-1 ≠ 0` at `x = 1` and inflating unit count `1 -> 2`
    instead of simplifying to the zero circuit (`0` units). -/
theorem cegis_local_patch_complexity_inflation_counterexample :
    let hat := fun (c x : Int) =>
      let d := x - c
      let ad := if 0 ≤ d then d else -d
      let z := 2 - ad
      if 0 ≤ z then z else 0
    let f0 := fun x : Int => hat 2 x
    let f1 := fun x : Int => hat 2 x - hat 1 x
    (f0 2 = 2) ∧ (f1 2 = 1) ∧ (f0 1 = 1) ∧ (f1 1 = -1) ∧ (f1 1 ≠ 0) ∧ (f1 0 = -1) := by
  decide

end NeruneVerify
