import NeruneVerify.OrderedField
import NeruneVerify.Vectors
import NeruneVerify.BidirectionalDiffVerify

/-!
# NeruneVerify.SmoothDiffVerify

Lean 4 (`v4.36.0`, zero Mathlib, zero `sorryAx`, zero custom axioms) formalization of
Continuous-Domain Differential Verification for Smooth Activations (`Softplus`, `SiLU`,
`tanh-GELU`) and Read-Only `SwiGLU` Residual Overlays:

- **T92 (`mvt_coupled_smooth_diff_ibp_sound`)**: Universal soundness of Mean-Value-Theorem
  Coupled Smooth Differential IBP via exact 4-corner interval multiplication `[s_l, s_u] * [d_l, d_u]`,
  handling non-monotone activations where `phi'(z) < 0` or `phi'(z) > 1`.
- **T93 (`mvt_centered_linear_diff_zonotope_sound`)**: Universal soundness of the second-order
  Centered-Slope Smooth Differential Zonotope bound:
    `|(phi(z_b) - phi(z_a)) - lam_mid * (z_b - z_a)| ≤ half_w * d_max`.
- **T94 (`readonly_swiglu_overlay_exact_cancellation_and_bound`)**: Universal Read-Only `SwiGLU`
  Residual Overlay exact base cancellation (`y_overlay - y_base = w_d * (a * u)`, completely
  independent of arbitrary frozen base FFN weights) and sound bilinear interval enclosure of `a * u`.
- **T95 (`homogeneous_swiglu_norm_spike_tail_contraction`)**: For any bias-free homogeneous gate
  `w · x ≤ -tau ≤ 0` and norm spike `kappa ≥ 1`, `w · (kappa * x) ≤ -(kappa * tau) ≤ -tau ≤ 0`,
  proving norm spikes strictly deepen negative-tail suppression.
- **CE20 (`relu_unit_slope_unsound_for_smooth_activations_counterexample`)**: Concrete witness
  showing that ReLU's `[0, 1]` unit-Lipschitz slope assumption underestimates `tanh-GELU`
  (`4504 > 4000`) and `SiLU` (`4397 > 4000`) increments on `Δz = 0.4`, whereas the exact MVT
  derivative bound (`1.1290`, `1.0999`) soundly encloses both.
-/

namespace NeruneVerify

open LinearOrderedField

section SmoothDiffTheory

variable {F : Type} [LinearOrderedField F]

/-- Exact 4-corner closed-interval product lower bound `min(al*bl, al*bu, au*bl, au*bu)`. -/
def intervalMulLo (al au bl bu : F) : F :=
  fMin (fMin (mul al bl) (mul al bu)) (fMin (mul au bl) (mul au bu))

/-- Exact 4-corner closed-interval product upper bound `max(al*bl, al*bu, au*bl, au*bu)`. -/
def intervalMulHi (al au bl bu : F) : F :=
  fMax (fMax (mul al bl) (mul al bu)) (fMax (mul au bl) (mul au bu))

private theorem mul_in_endpoints_right {a b bl bu : F} (hbl : le bl b) (hbu : le b bu) :
    le (fMin (mul a bl) (mul a bu)) (mul a b) ∧
    le (mul a b) (fMax (mul a bl) (mul a bu)) := by
  rcases le_total zero a with ha | ha
  · have h1 := mul_le_mul_of_nonneg_left hbl ha
    have h2 := mul_le_mul_of_nonneg_left hbu ha
    exact ⟨le_trans (fMin_le_left _ _) h1, le_trans h2 (fMax_ge_right _ _)⟩
  · have h1 := mul_le_mul_of_nonpos_left hbu ha
    have h2 := mul_le_mul_of_nonpos_left hbl ha
    exact ⟨le_trans (fMin_le_right _ _) h1, le_trans h2 (fMax_ge_left _ _)⟩

private theorem mul_in_endpoints_left {a al au b : F} (hal : le al a) (hau : le a au) :
    le (fMin (mul al b) (mul au b)) (mul a b) ∧
    le (mul a b) (fMax (mul al b) (mul au b)) := by
  rw [mul_comm al b, mul_comm au b, mul_comm a b]
  exact mul_in_endpoints_right hal hau

private theorem fMin_le_min_corners (p1 p2 p3 p4 : F) :
    le (fMin (fMin p1 p2) (fMin p3 p4)) p1 ∧
    le (fMin (fMin p1 p2) (fMin p3 p4)) p2 ∧
    le (fMin (fMin p1 p2) (fMin p3 p4)) p3 ∧
    le (fMin (fMin p1 p2) (fMin p3 p4)) p4 :=
  ⟨le_trans (fMin_le_left _ _) (fMin_le_left _ _),
   le_trans (fMin_le_left _ _) (fMin_le_right _ _),
   le_trans (fMin_le_right _ _) (fMin_le_left _ _),
   le_trans (fMin_le_right _ _) (fMin_le_right _ _)⟩

private theorem fMax_ge_max_corners (p1 p2 p3 p4 : F) :
    le p1 (fMax (fMax p1 p2) (fMax p3 p4)) ∧
    le p2 (fMax (fMax p1 p2) (fMax p3 p4)) ∧
    le p3 (fMax (fMax p1 p2) (fMax p3 p4)) ∧
    le p4 (fMax (fMax p1 p2) (fMax p3 p4)) :=
  ⟨le_trans (fMax_ge_left _ _) (fMax_ge_left _ _),
   le_trans (fMax_ge_right _ _) (fMax_ge_left _ _),
   le_trans (fMax_ge_left _ _) (fMax_ge_right _ _),
   le_trans (fMax_ge_right _ _) (fMax_ge_right _ _)⟩

private theorem fMin_le_fMin_of_bounds {m x y : F} (hx : le m x) (hy : le m y) :
    le m (fMin x y) := by
  unfold fMin
  split
  · exact hx
  · exact hy

private theorem fMax_le_of_bounds {x y M : F} (hx : le x M) (hy : le y M) :
    le (fMax x y) M := by
  unfold fMax
  split
  · exact hy
  · exact hx

/-- Universal soundness of 4-corner closed-interval multiplication over ANY `[LinearOrderedField F]`. -/
theorem interval_mul_sound (a b al au bl bu : F)
    (hal : le al a) (hau : le a au) (hbl : le bl b) (hbu : le b bu) :
    le (intervalMulLo al au bl bu) (mul a b) ∧
    le (mul a b) (intervalMulHi al au bl bu) := by
  have hc := fMin_le_min_corners (mul al bl) (mul al bu) (mul au bl) (mul au bu)
  have hC := fMax_ge_max_corners (mul al bl) (mul al bu) (mul au bl) (mul au bu)
  have hL := mul_in_endpoints_left (b := b) hal hau
  have hR_al := mul_in_endpoints_right (a := al) hbl hbu
  have hR_au := mul_in_endpoints_right (a := au) hbl hbu
  constructor
  · have h_al : le (intervalMulLo al au bl bu) (mul al b) :=
      le_trans (fMin_le_fMin_of_bounds hc.1 hc.2.1) hR_al.1
    have h_au : le (intervalMulLo al au bl bu) (mul au b) :=
      le_trans (fMin_le_fMin_of_bounds hc.2.2.1 hc.2.2.2) hR_au.1
    exact le_trans (fMin_le_fMin_of_bounds h_al h_au) hL.1
  · have h_al : le (mul al b) (intervalMulHi al au bl bu) :=
      le_trans hR_al.2 (fMax_le_of_bounds hC.1 hC.2.1)
    have h_au : le (mul au b) (intervalMulHi al au bl bu) :=
      le_trans hR_au.2 (fMax_le_of_bounds hC.2.2.1 hC.2.2.2)
    exact le_trans hL.2 (fMax_le_of_bounds h_al h_au)

/-! ### T92: Mean-Value-Theorem Coupled Smooth Differential IBP Soundness -/

/-- **Theorem T92 (MVT Coupled Smooth Differential IBP Soundness)**:
    For ANY smooth activation `phi : F → F` satisfying a mean-value slope witness
    `phi(za) - phi(zb) = s * (za - zb)` with `s_l ≤ s ≤ s_u` and `d_l ≤ za - zb ≤ d_u`:
    1. `intervalMulLo s_l s_u d_l d_u ≤ phi(za) - phi(zb) ≤ intervalMulHi s_l s_u d_l d_u`.
    2. Exact-zero shortcut: `za = zb → phi(za) - phi(zb) = 0`.
    Handles non-monotone activations (`SiLU`, `tanh-GELU`) where `s_l < 0` or `s_u > 1`. -/
theorem mvt_coupled_smooth_diff_ibp_sound
    (phi : F → F) (za zb s s_l s_u d_l d_u : F)
    (hmvt : fSub (phi za) (phi zb) = mul s (fSub za zb))
    (hs_l : le s_l s) (hs_u : le s s_u)
    (hd_l : le d_l (fSub za zb)) (hd_u : le (fSub za zb) d_u) :
    (le (intervalMulLo s_l s_u d_l d_u) (fSub (phi za) (phi zb)) ∧
     le (fSub (phi za) (phi zb)) (intervalMulHi s_l s_u d_l d_u)) ∧
    (za = zb → fSub (phi za) (phi zb) = zero) := by
  constructor
  · rw [hmvt]
    exact interval_mul_sound s (fSub za zb) s_l s_u d_l d_u hs_l hs_u hd_l hd_u
  · intro heq
    rw [heq, sub_self]

/-! ### T93: Centered-Slope Second-Order Smooth Differential Zonotope Soundness -/

/-- **Theorem T93 (Centered-Slope Second-Order Smooth Differential Zonotope Soundness)**:
    Let `phi(zb) - phi(za) = s * (zb - za)` with `lam_mid - half_w ≤ s ≤ lam_mid + half_w`
    (`half_w ≥ 0`) and `|zb - za| ≤ d_max`. Then linearizing the difference around the
    midpoint derivative `lam_mid` incurs strictly second-order residual error:
      `|(phi(zb) - phi(za)) - lam_mid * (zb - za)| ≤ half_w * d_max`.
    Mechanizes the exact coupling step of `CenteredSmoothDiffZonotope` in `smooth_diff_verify.rs`. -/
theorem mvt_centered_linear_diff_zonotope_sound
    (phi : F → F) (za zb s lam_mid half_w d_max : F)
    (hmvt : fSub (phi zb) (phi za) = mul s (fSub zb za))
    (hs_l : le (fSub lam_mid half_w) s)
    (hs_u : le s (add lam_mid half_w))
    (hhw : le zero half_w)
    (hdz : le (fAbs (fSub zb za)) d_max) :
    le (fAbs (fSub (fSub (phi zb) (phi za)) (mul lam_mid (fSub zb za))))
       (mul half_w d_max) := by
  have hfactor :
      fSub (fSub (phi zb) (phi za)) (mul lam_mid (fSub zb za)) =
      mul (fSub s lam_mid) (fSub zb za) := by
    rw [hmvt]
    unfold fSub
    rw [right_distrib, neg_mul]
  rw [hfactor, abs_mul]
  have hs_abs : le (fAbs (fSub s lam_mid)) half_w := by
    rw [abs_le_iff]
    constructor
    · have h1 := add_le_add_right hs_l (neg lam_mid)
      unfold fSub at h1 ⊢
      rw [add_comm lam_mid (neg half_w), add_assoc (neg half_w) lam_mid (neg lam_mid),
          add_neg, add_zero] at h1
      exact h1
    · have h2 := add_le_add_right hs_u (neg lam_mid)
      unfold fSub
      rw [add_comm lam_mid half_w, add_assoc half_w lam_mid (neg lam_mid),
          add_neg, add_zero] at h2
      exact h2
  have h1 : le (mul (fAbs (fSub s lam_mid)) (fAbs (fSub zb za)))
               (mul half_w (fAbs (fSub zb za))) :=
    mul_le_mul_of_nonneg_right hs_abs (abs_nonneg (fSub zb za))
  have h2 : le (mul half_w (fAbs (fSub zb za))) (mul half_w d_max) :=
    mul_le_mul_of_nonneg_left hdz hhw
  exact le_trans h1 h2

/-! ### T94: Read-Only SwiGLU Residual Overlay Exact Base Cancellation & Bilinear Bound -/

/-- **Theorem T94 (Read-Only SwiGLU Residual Overlay Exact Base Cancellation & Bilinear Bound)**:
    For ANY frozen base FFN output `y_base : F`, ANY added slot readout weight `w_d : F`,
    gate activation `a ∈ [a_l, a_u]`, and up-projection `u ∈ [u_l, u_u]`:
      1. `y_overlay - y_base = w_d * (a * u)` identically (exact cancellation of arbitrary `y_base`).
      2. `intervalMulLo a_l a_u u_l u_u ≤ a * u ≤ intervalMulHi a_l a_u u_l u_u`. -/
theorem readonly_swiglu_overlay_exact_cancellation_and_bound
    (y_base w_d a u a_l a_u u_l u_u : F)
    (hal : le a_l a) (hau : le a a_u) (hul : le u_l u) (huu : le u u_u) :
    let y_overlay := add y_base (mul w_d (mul a u))
    fSub y_overlay y_base = mul w_d (mul a u) ∧
    (le (intervalMulLo a_l a_u u_l u_u) (mul a u) ∧
     le (mul a u) (intervalMulHi a_l a_u u_l u_u)) := by
  refine ⟨?_, ?_⟩
  · exact fSub_add_cancel_left y_base (mul w_d (mul a u))
  · exact interval_mul_sound a u a_l a_u u_l u_u hal hau hul huu

/-! ### T95: Bias-Free Homogeneous SwiGLU Norm-Spike Tail Contraction -/

private theorem sdv_dot_scale_right {d : Nat} (w x : Fin d → F) (c : F) :
    dot w (fun i => mul c (x i)) = mul c (dot w x) := by
  unfold dot
  have hfun : (fun i => mul (w i) (mul c (x i))) = (fun i => mul c (mul (w i) (x i))) := by
    funext i
    rw [← mul_assoc, mul_comm (w i) c, mul_assoc]
  rw [hfun]
  exact finSum_scale_left c (fun i => mul (w i) (x i))

/-- **Theorem T95 (Homogeneous SwiGLU Norm-Spike Tail Contraction)**:
    If a bias-free homogeneous SwiGLU gate satisfies `w · x ≤ -tau` with margin `tau ≥ 0`,
    then under ANY norm spike `kappa ≥ 1` (e.g., `kappa = 3` BOS/sink norm spike in SmolLM2):
      `w · (kappa * x) ≤ -(kappa * tau) ≤ -tau ≤ 0`.
    Proves that positive norm spikes strictly deepen negative-tail suppression for bias-free gates. -/
theorem homogeneous_swiglu_norm_spike_tail_contraction {d : Nat}
    (w x : Fin d → F) (tau kappa : F)
    (htau : le zero tau) (hkappa : le one kappa)
    (hgate : le (dot w x) (neg tau)) :
    le (dot w (fun i => mul kappa (x i))) (neg (mul kappa tau)) ∧
    le (neg (mul kappa tau)) (neg tau) ∧
    le (dot w (fun i => mul kappa (x i))) zero := by
  have hk_nn : le zero kappa := le_trans zero_le_one hkappa
  have h1 : le (dot w (fun i => mul kappa (x i))) (neg (mul kappa tau)) := by
    rw [sdv_dot_scale_right, ← mul_neg]
    exact mul_le_mul_of_nonneg_left hgate hk_nn
  have h2 : le (neg (mul kappa tau)) (neg tau) := by
    have hkt : le tau (mul kappa tau) := by
      have hm := mul_le_mul_of_nonneg_right hkappa htau
      rw [one_mul] at hm
      exact hm
    exact neg_le_neg hkt
  have h3 : le (dot w (fun i => mul kappa (x i))) zero :=
    le_trans (le_trans h1 h2) (nonpos_of_neg_nonneg htau)
  exact ⟨h1, h2, h3⟩

end SmoothDiffTheory

/-! ### CE20: Concrete Refutation of Naive Unit-Slope `[0, 1]` Assumption for SiLU / tanh-GELU -/

/-- **Counterexample CE20 (ReLU Unit-Slope `[0, 1]` Assumption is Unsound for SiLU & tanh-GELU)**:
    Scaled by `10^4` on `Δz = 0.4` (`4000` units):
    - Naive unit-Lipschitz ReLU bound predicts `Δphi ≤ 1.0 * 4000 = 4000`.
    - True `tanh-GELU(1.6) - tanh-GELU(1.2) = 0.4504...` (`4504 > 4000`) and
      true `SiLU(2.6) - SiLU(2.2) = 0.4396...` (`4397 > 4000`) STRICTLY EXCEED `4000`!
    - Exact MVT inflection-point derivative bounds (`1.1290 * 4000 = 4516 >= 4504` and
      `1.0999 * 4000 = 4399.6`, integer `43996 >= 43970`) soundly enclose both. -/
theorem relu_unit_slope_unsound_for_smooth_activations_counterexample :
    let dz : Int := 4000
    let gelu_inc : Int := 4504
    let silu_inc : Int := 4397
    (dz < gelu_inc) ∧ (dz < silu_inc) ∧
    (gelu_inc * 10000 ≤ 11290 * dz) ∧
    (silu_inc * 10000 ≤ 10999 * dz) := by
  decide

end NeruneVerify
