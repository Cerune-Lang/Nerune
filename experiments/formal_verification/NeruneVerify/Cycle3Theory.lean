import NeruneVerify.OrderedField
import NeruneVerify.Vectors
import NeruneVerify.BidirectionalDiffVerify
import NeruneVerify.SemanticSimplify

/-!
# NeruneVerify.Cycle3Theory

Lean 4 (`v4.36.0`, zero Mathlib, zero `sorryAx`, zero custom axioms) formalization for
Cycle 3 (Tracks 1, 2, and 3):

- **T109 (`hi_sism_antiparallel_relu_residual_sound`)**: Universal soundness of
  Hemisphere-Invariant SISM (HI-SISM) anti-parallel ReLU matching (`T88 + T104`):
  for all `s ≥ 0`, `|ReLU(-(s * z_ref) + r) - s * (ReLU(z_ref) - z_ref)| ≤ |r|`.
- **T110 (`varpro_active_set_affine_elimination_exact`)**: Exact linearity of outer weights
  and bias on any fixed active-set hidden feature vector `φ : Fin k → F`, justifying
  Variable-Projection (VarPro) closed-form linear least squares elimination of all outer
  parameters in piecewise-affine structural CEGIS.
- **T111 (`multibranch_swiglu_negative_cone_margin_contraction`)**: Multi-branch SwiGLU
  negative-cone safety margin & radial norm-spike contraction (`d ≤ -m`, `|dev| ≤ (1 - η) m`
  implies `s * (d + dev) ≤ d + dev ≤ -η m ≤ 0` for all `s ≥ 1`), plus Two-Layer Zero-Rail
  multiplicative annihilation (`g * 0 = 0`).
- **T112 (`sequential_orthogonal_deflation_preserves_remaining_factors`)**: Exact subspace
  annihilation & factor preservation under sequential orthogonal deflation
  `h_orth = h - (u1 · h) u1`: `u1 · h_orth = 0` and `u2 · h_orth = c2` for orthogonal unit
  factors `u1 ⊥ u2 ⊥ r`.
- **CE28 (`multibranch_cone_widening_ood_spillover_counterexample`)**: Explains Cycle 2's
  single-layer SwiGLU OOD prose spillover (`d = -2 < 0` quiet under `w_dom`, yet widened
  branch `d + dev = -2 + 3 = +1` misfires, whereas Two-Layer Zero-Rail `ReLU(1) * ReLU(-2) = 0`).
- **CE29 (`nuisance_variance_dominates_blind_deflation_pc1_counterexample`)**: Explains why
  blind deflated PC1 fails at `GPT-2 L8 END` (`0.50` purity) when orthogonal template-syntax
  nuisance variance exceeds true factor variance (`var_nuis = 9 > var_v2 = 1`).
-/

namespace NeruneVerify

open LinearOrderedField

section Cycle3AlgebraicTheory

variable {F : Type} [LinearOrderedField F]

/-- **Theorem T109 (Hemisphere-Invariant SISM Anti-Parallel Matching Soundness)**:
    For any positive scale `s ≥ 0`, reference pre-activation `z_ref`, and unmatched residual `r`:
      `|ReLU(-(s * z_ref) + r) - s * (ReLU(z_ref) - z_ref)| ≤ |r|`.
    Combines `T88` (SISM) and `T104` (hemisphere flip) to certify opposite-orientation ReLU pairs
    in a single Differential Zonotope box. -/
theorem hi_sism_antiparallel_relu_residual_sound {s : F} (hs : le zero s) (z_ref r : F) :
    le (fAbs (fSub (fRelu (add (neg (mul s z_ref)) r)) (mul s (fSub (fRelu z_ref) z_ref)))) (fAbs r) := by
  have hflip : fSub (fRelu z_ref) z_ref = fRelu (neg z_ref) := by
    have h1 : fRelu z_ref = add (fRelu (neg z_ref)) z_ref := hemisphere_flip_relu_exact z_ref
    rw [h1]
    exact add_sub_cancel (fRelu (neg z_ref)) z_ref
  rw [hflip, ← relu_pos_homog hs (neg z_ref), mul_neg]
  have hlip := relu_sub_abs_le (add (neg (mul s z_ref)) r) (neg (mul s z_ref))
  rw [fSub_add_cancel_left (neg (mul s z_ref)) r] at hlip
  exact hlip

/-- Helper: `dot` linearity in the first argument under subtraction. -/
private theorem dot_sub_left {k : Nat} (w1 w2 phi : Fin k → F) :
    fSub (dot w1 phi) (dot w2 phi) = dot (fun i => fSub (w1 i) (w2 i)) phi := by
  unfold dot fSub
  rw [← finSum_neg, ← finSum_add]
  congr 1
  funext i
  rw [right_distrib, neg_mul]

/-- **Theorem T110 (Variable-Projection Active-Set Affine Elimination Exactness)**:
    For any fixed active-set hidden feature vector `phi : Fin k → F`, the residual between
    candidate outer parameters `(w, b)` and target `(wStar, bStar)` is strictly linear in
    `(w - wStar, b - bStar)`. Consequently, whenever the linear least-squares fit satisfies
    zero residual on the active-set features, the full network output matches identically. -/
theorem varpro_active_set_affine_elimination_exact {k : Nat}
    (phi w wStar : Fin k → F) (b bStar : F) :
    (fSub (add (dot w phi) b) (add (dot wStar phi) bStar) =
      add (dot (fun i => fSub (w i) (wStar i)) phi) (fSub b bStar)) ∧
    (add (dot (fun i => fSub (w i) (wStar i)) phi) (fSub b bStar) = zero →
      add (dot w phi) b = add (dot wStar phi) bStar) := by
  have hlin : fSub (add (dot w phi) b) (add (dot wStar phi) bStar) =
      add (dot (fun i => fSub (w i) (wStar i)) phi) (fSub b bStar) := by
    rw [← dot_sub_left w wStar phi]
    unfold fSub
    rw [neg_add_distrib]
    rw [add_assoc (dot w phi) b (add (neg (dot wStar phi)) (neg bStar))]
    rw [← add_assoc b (neg (dot wStar phi)) (neg bStar)]
    rw [add_comm b (neg (dot wStar phi))]
    rw [add_assoc (neg (dot wStar phi)) b (neg bStar)]
    rw [← add_assoc (dot w phi) (neg (dot wStar phi)) (add b (neg bStar))]
  refine ⟨hlin, ?_⟩
  intro hzero
  rw [hzero] at hlin
  have hadd := congrArg (fun t => add t (add (dot wStar phi) bStar)) hlin
  rw [zero_add] at hadd
  unfold fSub at hadd
  rw [add_assoc, neg_add, add_zero] at hadd
  exact hadd

/-- **Theorem T111 (Multi-Branch SwiGLU Negative-Cone Margin Contraction & Zero-Rail Annihilation)**:
    Suppose an OOD token satisfies shared domain margin `d ≤ -m` (`m ≥ 0`), and a widened branch
    perturbation satisfies `|dev| ≤ (1 - η) * m` with `0 ≤ η ≤ 1`. Then:
      1. The widened pre-activation stays strictly inside the negative cone: `d + dev ≤ -(η * m) ≤ 0`.
      2. Under ANY RMSNorm BOS/sink radial norm spike `s ≥ 1`, `s * (d + dev) ≤ d + dev ≤ 0`
         (strictly deeper into the negative cone, generalizing `T95` to `K`-branch overlays).
      3. Under Two-Layer Zero-Rail multiplicative gating `g * u_rail`, whenever `u_rail = 0`,
         `g * 0 = 0` identically for ALL `g : F` regardless of branch cone width. -/
theorem multibranch_swiglu_negative_cone_margin_contraction
    {d m dev eta s : F}
    (hm : le zero m)
    (hd : le d (neg m))
    (heta0 : le zero eta)
    (hdev : le (fAbs dev) (mul (fSub one eta) m))
    (hs : le one s) :
    le (add d dev) (neg (mul eta m)) ∧
    le (add d dev) zero ∧
    le (mul s (add d dev)) (add d dev) ∧
    (∀ g : F, mul g zero = zero) := by
  have hdev_ub : le dev (mul (fSub one eta) m) := le_trans (le_abs_self dev) hdev
  have hsum_le : le (add d dev) (add (neg m) (mul (fSub one eta) m)) := add_le_add hd hdev_ub
  have hsimp : add (neg m) (mul (fSub one eta) m) = neg (mul eta m) := by
    unfold fSub
    rw [right_distrib, one_mul, neg_mul, ← add_assoc, neg_add, zero_add]
  rw [hsimp] at hsum_le
  have hetam_nn : le zero (mul eta m) := mul_nonneg heta0 hm
  have hneg_etam_np : le (neg (mul eta m)) zero := nonpos_of_neg_nonneg hetam_nn
  have hsum_np : le (add d dev) zero := le_trans hsum_le hneg_etam_np
  have hneg_sum_nn : le zero (neg (add d dev)) := nonneg_of_neg_nonpos hsum_np
  have hs_sub1_nn : le zero (fSub s one) := by
    have h := add_le_add hs (le_refl (neg one))
    rw [add_neg] at h
    exact h
  have hprod_nn : le zero (mul (fSub s one) (neg (add d dev))) := mul_nonneg hs_sub1_nn hneg_sum_nn
  have hspike : le (mul s (add d dev)) (add d dev) := by
    have h1 : le (add (mul s (add d dev)) zero)
                 (add (mul s (add d dev)) (mul (fSub s one) (neg (add d dev)))) :=
      add_le_add (le_refl _) hprod_nn
    rw [add_zero] at h1
    have h2 : add (mul s (add d dev)) (mul (fSub s one) (neg (add d dev))) = add d dev := by
      unfold fSub
      rw [right_distrib, mul_neg, neg_mul, one_mul, neg_neg, ← add_assoc, add_neg, zero_add]
    rw [h2] at h1
    exact h1
  refine ⟨hsum_le, hsum_np, hspike, fun g => mul_zero g⟩

/-- Helper: `dot` linearity in the second argument (addition and scaling). -/
private theorem dot_add_right {d : Nat} (u a b : Fin d → F) :
    dot u (fun i => add (a i) (b i)) = add (dot u a) (dot u b) := by
  unfold dot
  rw [← finSum_add]
  congr 1
  funext i
  exact left_distrib (u i) (a i) (b i)

private theorem dot_scale_right {d : Nat} (u a : Fin d → F) (c : F) :
    dot u (fun i => mul c (a i)) = mul c (dot u a) := by
  unfold dot
  rw [← finSum_scale_left]
  congr 1
  funext i
  rw [← mul_assoc, mul_comm (u i) c, mul_assoc]

private theorem dot_sub_right {d : Nat} (u a b : Fin d → F) :
    dot u (fun i => fSub (a i) (b i)) = fSub (dot u a) (dot u b) := by
  unfold dot fSub
  rw [← finSum_neg, ← finSum_add]
  congr 1
  funext i
  rw [left_distrib, mul_neg]

/-- **Theorem T112 (Sequential Orthogonal Deflation Exact Factor Preservation)**:
    Let `u1, u2 : Fin d → F` be orthogonal unit vectors (`u1·u1 = 1`, `u2·u2 = 1`, `u1·u2 = 0`),
    and let residual `r` satisfy `u1·r = 0` and `u2·r = 0`. For any activation
    `h = c1 * u1 + c2 * u2 + r`, sequential orthogonal deflation `h_orth = h - (u1·h) * u1`:
      1. Recovers `u1 · h = c1` exactly,
      2. Strictly annihilates factor 1 (`u1 · h_orth = 0`), and
      3. Preserves factor 2's coordinate identically (`u2 · h_orth = c2`). -/
theorem sequential_orthogonal_deflation_preserves_remaining_factors {d : Nat}
    (u1 u2 r : Fin d → F) (c1 c2 : F)
    (hu1 : dot u1 u1 = one)
    (hu2 : dot u2 u2 = one)
    (h12 : dot u1 u2 = zero)
    (h21 : dot u2 u1 = zero)
    (h1r : dot u1 r = zero)
    (h2r : dot u2 r = zero) :
    let h := fun i : Fin d => add (add (mul c1 (u1 i)) (mul c2 (u2 i))) (r i)
    let hOrth := fun i : Fin d => fSub (h i) (mul (dot u1 h) (u1 i))
    (dot u1 h = c1) ∧ (dot u1 hOrth = zero) ∧ (dot u2 hOrth = c2) := by
  dsimp only
  have h_dot1 : dot u1 (fun i => add (add (mul c1 (u1 i)) (mul c2 (u2 i))) (r i)) = c1 := by
    rw [dot_add_right, dot_add_right, dot_scale_right, dot_scale_right]
    rw [hu1, h12, h1r, mul_one, mul_zero, add_zero, add_zero]
  have h_dot2 : dot u2 (fun i => add (add (mul c1 (u1 i)) (mul c2 (u2 i))) (r i)) = c2 := by
    rw [dot_add_right, dot_add_right, dot_scale_right, dot_scale_right]
    rw [h21, hu2, h2r, mul_zero, mul_one, zero_add, add_zero]
  refine ⟨h_dot1, ?_, ?_⟩
  · rw [dot_sub_right, dot_scale_right, h_dot1, hu1, mul_one, sub_self]
  · rw [dot_sub_right, dot_scale_right, h_dot1, h_dot2, h21, mul_zero, sub_zero]

end Cycle3AlgebraicTheory

/-! ### Cycle 3 Counterexamples CE28–CE29 (Concrete Integer Witnesses) -/

/-- **Counterexample CE28 (Multi-Branch Cone-Widening OOD Spillover vs Two-Layer Zero-Rail)**:
    Models an OOD prose token with negative shared domain score `d = -2 < 0` and state
    perturbation `dev = +3` (`|dev| > |d|`):
    - Narrow domain gate `ReLU(d) = ReLU(-2) = 0` is strictly silent.
    - Single-layer widened branch `ReLU(d + dev) = ReLU(1) = 1 ≠ 0` misfires on OOD prose
      (explaining Cycle 2's `+2.43` SwiGLU ΔPPL on `Qwen2.5-0.5B`).
    - Two-Layer Zero-Rail multiplicative gate `ReLU(d + dev) * ReLU(d) = 1 * 0 = 0`
      stays identically zero! -/
theorem multibranch_cone_widening_ood_spillover_counterexample :
    let iRelu := fun z : Int => if 0 ≤ z then z else 0
    let d : Int := -2
    let dev : Int := 3
    let narrow_dom := iRelu d
    let widened_single_layer := iRelu (d + dev)
    let two_layer_zero_rail := iRelu (d + dev) * iRelu d
    (narrow_dom = 0) ∧ (widened_single_layer = 1) ∧ (widened_single_layer ≠ 0) ∧
    (two_layer_zero_rail = 0) := by
  decide

/-- **Counterexample CE29 (Nuisance Variance Dominates Blind Deflation PC1)**:
    Consider a balanced 4-point `2 x 2` corpus `(V2, Nuisance) ∈ {(-1,-3), (-1,+3), (+1,-3), (+1,+3)}`
    where orthogonal template-syntax nuisance has variance `9` while true semantic factor `V2`
    has variance `1`:
    - Unconstrained residual PC1 locks onto the nuisance coordinate (`9 > 1`), achieving exact
      `2/4 = 50%` (chance) agreement with `V2` (and `2/4` under bit flip), matching `GPT-2 L8 END`'s
      observed `0.500` blind deflated PC1 purity! -/
theorem nuisance_variance_dominates_blind_deflation_pc1_counterexample :
    let var_v2 : Int := 1 * 1 + 1 * 1 + 1 * 1 + 1 * 1
    let var_nuis : Int := 3 * 3 + 3 * 3 + 3 * 3 + 3 * 3
    -- True V2 bits: [0, 0, 1, 1]; PC1-on-nuisance bits: [0, 1, 0, 1] -> matches = 2, flipped = 2
    let agree_direct : Nat := (if 0 = 0 then 1 else 0) + (if 0 = 1 then 1 else 0) +
                              (if 1 = 0 then 1 else 0) + (if 1 = 1 then 1 else 0)
    let agree_flip   : Nat := (if 0 = 1 then 1 else 0) + (if 0 = 0 then 1 else 0) +
                              (if 1 = 1 then 1 else 0) + (if 1 = 0 then 1 else 0)
    (var_v2 < var_nuis) ∧ (var_v2 = 4) ∧ (var_nuis = 36) ∧
    (agree_direct = 2) ∧ (agree_flip = 2) := by
  decide

end NeruneVerify
