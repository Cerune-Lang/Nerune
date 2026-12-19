import NeruneVerify.OrderedField
import NeruneVerify.Vectors
import NeruneVerify.BidirectionalDiffVerify

/-!
# NeruneVerify.LoopedTransformer

Lean 4 (`v4.36.0`, zero Mathlib, zero `sorryAx`, zero custom axioms) formalization of
Looped / Recurrent-Depth Transformer stability, contraction, early-exit error bounds,
DeepLoop residual scaling contrast, and Verified-iWSP continuous-refutation separation:

- **T96 (`looped_perturbation_geometric_bound`)**: For ANY unrolled loop depth `r : Nat`,
  step Lipschitz factor `L ≥ 0`, and per-step perturbation bound `δ ≥ 0`, if
  `|hA (t+1) - hB (t+1)| ≤ L * |hA t - hB t| + δ`, then
    `|hA r - hB r| ≤ L^r * |hA 0 - hB 0| + δ * geomSum L r`.
- **T97 (`looped_contraction_uniform_bound`)**: Under Banach contraction `0 ≤ L ≤ 1` with
  matching prelude `hA 0 = hB 0`, the closed-form identity
  `(1 - L) * geomSum L r = 1 - L^r ≤ 1` proves the uniform all-depth stability bound
    `(1 - L) * |hA r - hB r| ≤ δ` for ALL `r : Nat`!
- **T98 (`looped_residual_step_lipschitz_sound`)**: For a residual looped block
  `T(h) = h + α * f(h)` with `α ≥ 0` and `|f(h1) - f(h2)| ≤ K * |h1 - h2|`,
    `|T(h1) - T(h2)| ≤ (1 + α * K) * |h1 - h2|`.
- **T99 (`looped_exit_gate_error_bound`)**: Ouro / LoopFormer dynamic early-exit certificate:
  if `|h(t+1) - h(t)| ≤ η` and `T` is `L`-Lipschitz (`0 ≤ L < 1`), then running `k` additional
  loops shifts the state by at most `(1 - L) * |h(t+k) - h(t)| ≤ η` (uniformly for all `k : Nat`).
- **T100 (`looped_input_injection_exact_preservation`)**: Huginn-style prelude-recur-coda
  weight-tied induction: if two looped blocks agree along the reachable state trajectory
  with shared input injection `x_inj`, then `hA r = hB r` identically for ALL `r : Nat`.
- **CE21 (`looped_unscaled_residual_exponential_blowup_counterexample`)**: Exact rational/integer
  witness comparing unscaled residual loop `α = 1` (`(1 + 1)^4 = 16`) vs DeepLoop scaling
  `α = 1/4` (`(1 + 1/4)^4 = 625/256 < 3 < 16`) at depth `r = 4` (Li et al., 2026).
- **CE22 (`iwsp_finite_grid_overfit_continuous_refutation_counterexample`)**: Witness proving
  a candidate function matching the spec 100% on finite grid `{-1, 0, 1}` strictly fails at
  continuous interior point `x = 1/2` (`1 ≠ 0`), separating continuous CEGIS Verified-iWSP
  from finite-sample / LLM-audit-only iWSP (Mehta et al., 2026, arXiv:2611.18114).
-/

namespace NeruneVerify

open LinearOrderedField

section LoopedTheory

variable {F : Type} [LinearOrderedField F]

/-- Field power `a^r`. -/
def fPow (a : F) : Nat → F
  | 0 => one
  | r + 1 => mul (fPow a r) a

/-- Finite geometric sum `geomSum L r = ∑_{k=0}^{r-1} L^k`. -/
def geomSum (L : F) : Nat → F
  | 0 => zero
  | r + 1 => add (mul L (geomSum L r)) one

theorem fPow_nonneg {a : F} (ha : le zero a) : ∀ r : Nat, le zero (fPow a r)
  | 0 => zero_le_one
  | r + 1 => mul_nonneg (fPow_nonneg ha r) ha

theorem geomSum_nonneg {L : F} (hL : le zero L) : ∀ r : Nat, le zero (geomSum L r)
  | 0 => le_refl zero
  | r + 1 => by
      simp only [geomSum]
      have h1 := add_le_add (mul_nonneg hL (geomSum_nonneg hL r)) zero_le_one
      rw [add_zero] at h1
      exact h1

/-- Exact telescoping identity: `(1 - L) * geomSum L r = 1 - L^r`. -/
theorem one_sub_mul_geomSum (L : F) : ∀ r : Nat,
    mul (fSub one L) (geomSum L r) = fSub one (fPow L r)
  | 0 => by
      simp only [geomSum, fPow]
      rw [mul_zero, sub_self]
  | r + 1 => by
      simp only [geomSum, fPow]
      rw [left_distrib, mul_one]
      rw [mul_comm (fSub one L) (mul L (geomSum L r)),
          mul_assoc L (geomSum L r) (fSub one L),
          mul_comm (geomSum L r) (fSub one L),
          one_sub_mul_geomSum L r]
      -- Goal: L * (1 - L^r) + (1 - L) = 1 - L^r * L
      unfold fSub
      rw [left_distrib, mul_one, mul_neg]
      rw [mul_comm L (fPow L r)]
      -- Goal: (L + -(L^r * L)) + (1 + -L) = 1 + -(L^r * L)
      rw [add_assoc L (neg (mul (fPow L r) L)) (add one (neg L))]
      rw [add_comm one (neg L)]
      rw [← add_assoc (neg (mul (fPow L r) L)) (neg L) one]
      rw [add_comm (neg (mul (fPow L r) L)) (neg L)]
      rw [add_assoc (neg L) (neg (mul (fPow L r) L)) one]
      rw [← add_assoc L (neg L) _]
      rw [add_neg, zero_add, add_comm]

/-! ### T96: Arbitrary-Depth Looped Perturbation Geometric Bound -/

/-- **Theorem T96 (Arbitrary-Depth Looped Perturbation Geometric Bound)**:
    For ANY loop count `r : Nat`, Lipschitz factor `L ≥ 0`, and per-step perturbation `δ ≥ 0`:
    if `∀ t, d (t + 1) ≤ L * d t + δ`, then
      `d r ≤ L^r * d 0 + δ * geomSum L r`. -/
theorem looped_perturbation_geometric_bound
    (d : Nat → F) (L delta : F)
    (hL : le zero L)
    (hstep : ∀ t : Nat, le (d (t + 1)) (add (mul L (d t)) delta)) :
    ∀ r : Nat, le (d r) (add (mul (fPow L r) (d 0)) (mul delta (geomSum L r)))
  | 0 => by
      simp only [fPow, geomSum]
      rw [one_mul, mul_zero, add_zero]
      exact le_refl (d 0)
  | r + 1 => by
      have ih := looped_perturbation_geometric_bound d L delta hL hstep r
      have h1 : le (mul L (d r))
                   (mul L (add (mul (fPow L r) (d 0)) (mul delta (geomSum L r)))) :=
        mul_le_mul_of_nonneg_left ih hL
      have h2 := le_trans (hstep r) (add_le_add_right h1 delta)
      -- Simplify RHS: L*(L^r*d0 + δ*geomSum L r) + δ = (L^r*L)*d0 + δ*(L*geomSum L r + 1)
      have hrhs :
          add (mul L (add (mul (fPow L r) (d 0)) (mul delta (geomSum L r)))) delta =
          add (mul (fPow L (r + 1)) (d 0)) (mul delta (geomSum L (r + 1))) := by
        simp only [fPow, geomSum]
        rw [left_distrib L (mul (fPow L r) (d 0)) (mul delta (geomSum L r))]
        rw [← mul_assoc L (fPow L r) (d 0), mul_comm L (fPow L r)]
        rw [← mul_assoc L delta (geomSum L r), mul_comm L delta, mul_assoc delta L (geomSum L r)]
        rw [add_assoc, left_distrib delta (mul L (geomSum L r)) one, mul_one]
      rw [hrhs] at h2
      exact h2

/-! ### T97: Banach Contraction Uniform All-Depth Stability Bound -/

/-- **Theorem T97 (Banach Contraction Uniform All-Depth Stability Bound)**:
    If `0 ≤ L ≤ 1`, `δ ≥ 0`, `d 0 = 0` (matching prelude), and `∀ t, d (t+1) ≤ L * d t + δ`,
    then for ALL loop depths `r : Nat` simultaneously:
      `(1 - L) * d r ≤ δ`. -/
theorem looped_contraction_uniform_bound
    (d : Nat → F) (L delta : F)
    (hL0 : le zero L) (hL1 : le L one)
    (hdelta : le zero delta)
    (hd0 : d 0 = zero)
    (hstep : ∀ t : Nat, le (d (t + 1)) (add (mul L (d t)) delta)) :
    ∀ r : Nat, le (mul (fSub one L) (d r)) delta := by
  intro r
  have hgeom := looped_perturbation_geometric_bound d L delta hL0 hstep r
  rw [hd0, mul_zero, zero_add] at hgeom
  have h1mL : le zero (fSub one L) := sub_nonneg_of_le hL1
  have hmul := mul_le_mul_of_nonneg_left hgeom h1mL
  rw [mul_comm (fSub one L) (mul delta (geomSum L r)),
      mul_assoc delta (geomSum L r) (fSub one L),
      mul_comm (geomSum L r) (fSub one L),
      one_sub_mul_geomSum L r] at hmul
  -- δ * (1 - L^r) ≤ δ * 1 = δ since L^r ≥ 0
  have hsub_le_one : le (fSub one (fPow L r)) one := by
    have hpow := nonpos_of_neg_nonneg (fPow_nonneg hL0 r)
    unfold fSub
    have h := add_le_add_left hpow one
    rw [add_zero] at h
    exact h
  have hbound : le (mul delta (fSub one (fPow L r))) delta := by
    have h := mul_le_mul_of_nonneg_left hsub_le_one hdelta
    rw [mul_one] at h
    exact h
  exact le_trans hmul hbound

/-! ### T98: Residual Looped Block One-Step Lipschitz Bound -/

/-- **Theorem T98 (Residual Looped Block One-Step Lipschitz Soundness)**:
    For `T(h) = h + α * f(h)` with `α ≥ 0` and `|f(h1) - f(h2)| ≤ K * |h1 - h2|`:
      `|T(h1) - T(h2)| ≤ (1 + α * K) * |h1 - h2|`. -/
theorem looped_residual_step_lipschitz_sound
    (f : F → F) (alpha K h1 h2 : F)
    (halpha : le zero alpha)
    (hlip : le (fAbs (fSub (f h1) (f h2))) (mul K (fAbs (fSub h1 h2)))) :
    let T := fun h => add h (mul alpha (f h))
    le (fAbs (fSub (T h1) (T h2))) (mul (add one (mul alpha K)) (fAbs (fSub h1 h2))) := by
  intro T
  have hdiff : fSub (T h1) (T h2) = add (fSub h1 h2) (mul alpha (fSub (f h1) (f h2))) := by
    change fSub (add h1 (mul alpha (f h1))) (add h2 (mul alpha (f h2))) = _
    unfold fSub
    rw [neg_add_distrib, ← mul_neg, left_distrib]
    rw [add_assoc h1 (mul alpha (f h1)) _,
        ← add_assoc (mul alpha (f h1)) (neg h2) (mul alpha (neg (f h2))),
        add_comm (mul alpha (f h1)) (neg h2),
        add_assoc (neg h2) (mul alpha (f h1)) (mul alpha (neg (f h2))),
        ← add_assoc]
  rw [hdiff]
  have htri := abs_add_le (fSub h1 h2) (mul alpha (fSub (f h1) (f h2)))
  rw [abs_mul] at htri
  have h_abs_a : fAbs alpha = alpha := by
    unfold fAbs
    rw [ite_eq_left halpha]
  rw [h_abs_a] at htri
  have hscale := mul_le_mul_of_nonneg_left hlip halpha
  have hsum := add_le_add_left hscale (fAbs (fSub h1 h2))
  have hrhs :
      add (fAbs (fSub h1 h2)) (mul alpha (mul K (fAbs (fSub h1 h2)))) =
      mul (add one (mul alpha K)) (fAbs (fSub h1 h2)) := by
    rw [right_distrib, one_mul, mul_assoc alpha K (fAbs (fSub h1 h2))]
  rw [hrhs] at hsum
  exact le_trans htri hsum

/-! ### T99: Ouro / LoopFormer Dynamic Exit-Gate Error Bound -/

/-- Helper: telescoping bound on `|h(t + k) - h(t)|` under `L`-contractive iterates. -/
private theorem exit_iter_step_bound
    (h : Nat → F) (T : F → F) (L eta : F) (t : Nat)
    (hiter : ∀ i : Nat, h (i + 1) = T (h i))
    (hL0 : le zero L)
    (hlip : ∀ u v : F, le (fAbs (fSub (T u) (T v))) (mul L (fAbs (fSub u v))))
    (hstop : le (fAbs (fSub (h (t + 1)) (h t))) eta) :
    ∀ k : Nat, le (fAbs (fSub (h (t + k)) (h t))) (mul eta (geomSum L k))
  | 0 => by
      simp only [Nat.add_zero, geomSum]
      rw [sub_self, mul_zero]
      unfold fAbs
      rw [ite_eq_left (le_refl zero)]
      exact le_refl zero
  | k + 1 => by
      have ih := exit_iter_step_bound h T L eta t hiter hL0 hlip hstop k
      -- |h(t+k+1) - h(t)| ≤ |h(t+k+1) - h(t+1)| + |h(t+1) - h(t)|
      have hdecomp : fSub (h (t + (k + 1))) (h t) =
          add (fSub (h (t + k + 1)) (h (t + 1))) (fSub (h (t + 1)) (h t)) := by
        rw [Nat.add_assoc t k 1]
        exact (fSub_add_fSub (h (t + (k + 1))) (h (t + 1)) (h t)).symm
      rw [hdecomp]
      have htri := abs_add_le (fSub (h (t + k + 1)) (h (t + 1))) (fSub (h (t + 1)) (h t))
      have hcontr : le (fAbs (fSub (h (t + k + 1)) (h (t + 1))))
                       (mul L (fAbs (fSub (h (t + k)) (h t)))) := by
        rw [hiter (t + k), hiter t]
        exact hlip (h (t + k)) (h t)
      have h1 := le_trans hcontr (mul_le_mul_of_nonneg_left ih hL0)
      have h2 := le_trans htri (add_le_add h1 hstop)
      have hrhs : add (mul L (mul eta (geomSum L k))) eta = mul eta (geomSum L (k + 1)) := by
        simp only [geomSum]
        rw [← mul_assoc L eta (geomSum L k), mul_comm L eta, mul_assoc eta L (geomSum L k)]
        rw [left_distrib eta (mul L (geomSum L k)) one, mul_one]
      rw [hrhs] at h2
      exact h2

/-- **Theorem T99 (Ouro / LoopFormer Dynamic Exit-Gate Error Certificate)**:
    If a looped model `h (i + 1) = T (h i)` has contraction factor `0 ≤ L ≤ 1` and an
    exit gate triggers at step `t` with residual `|h(t + 1) - h(t)| ≤ η`, then running
    ANY number `k : Nat` of additional loop iterations shifts the state by at most:
      `(1 - L) * |h(t + k) - h(t)| ≤ η`. -/
theorem looped_exit_gate_error_bound
    (h : Nat → F) (T : F → F) (L eta : F) (t : Nat)
    (hiter : ∀ i : Nat, h (i + 1) = T (h i))
    (hL0 : le zero L) (hL1 : le L one) (heta : le zero eta)
    (hlip : ∀ u v : F, le (fAbs (fSub (T u) (T v))) (mul L (fAbs (fSub u v))))
    (hstop : le (fAbs (fSub (h (t + 1)) (h t))) eta) :
    ∀ k : Nat, le (mul (fSub one L) (fAbs (fSub (h (t + k)) (h t)))) eta := by
  intro k
  have hk := exit_iter_step_bound h T L eta t hiter hL0 hlip hstop k
  have h1mL : le zero (fSub one L) := sub_nonneg_of_le hL1
  have hmul := mul_le_mul_of_nonneg_left hk h1mL
  rw [mul_comm (fSub one L) (mul eta (geomSum L k)),
      mul_assoc eta (geomSum L k) (fSub one L),
      mul_comm (geomSum L k) (fSub one L),
      one_sub_mul_geomSum L k] at hmul
  have hsub_le_one : le (fSub one (fPow L k)) one := by
    have hpow := nonpos_of_neg_nonneg (fPow_nonneg hL0 k)
    unfold fSub
    have h := add_le_add_left hpow one
    rw [add_zero] at h
    exact h
  have hbound : le (mul eta (fSub one (fPow L k))) eta := by
    have h := mul_le_mul_of_nonneg_left hsub_le_one heta
    rw [mul_one] at h
    exact h
  exact le_trans hmul hbound

/-! ### T100: Huginn-Style Input-Injection Exact Weight-Tied Preservation -/

/-- **Theorem T100 (Weight-Tied Input-Injection Exact Preservation)**:
    For two looped models with identical prelude (`hA 0 = hB 0`) and shared input injection
    `x_inj`, if the step functions `stepA` and `stepB` agree on every state `hA t` along the
    reachable trajectory, then `hA r = hB r` identically for ALL loop depths `r : Nat`. -/
theorem looped_input_injection_exact_preservation {S X : Type}
    (stepA stepB : S → X → S) (x_inj : X) (hA hB : Nat → S)
    (h0 : hA 0 = hB 0)
    (hrecA : ∀ t : Nat, hA (t + 1) = stepA (hA t) x_inj)
    (hrecB : ∀ t : Nat, hB (t + 1) = stepB (hB t) x_inj)
    (hagree : ∀ t : Nat, stepA (hA t) x_inj = stepB (hA t) x_inj) :
    ∀ r : Nat, hA r = hB r
  | 0 => h0
  | r + 1 => by
      have ih := looped_input_injection_exact_preservation stepA stepB x_inj hA hB h0 hrecA hrecB hagree r
      rw [hrecA r, hrecB r, ← ih, hagree r]

end LoopedTheory

/-! ### CE21 & CE22: Concrete Integer Counterexamples -/

/-- **Counterexample CE21 (Unscaled Residual Loop Blowup vs DeepLoop Scaling)**:
    At depth `r = 4` for `h_{t+1} = (1 + α) * h_t` (`h_0 = 1`):
    - Unscaled `α = 1`: `2^4 = 16` (exponential growth!).
    - Scaled `α = 1/4` (denominator `4^4 = 256`): `(4 + 1)^4 = 625 < 3 * 256 = 768`,
      so `625 / 256 < 3 < 16` (uniformly bounded below `e < 3`!). -/
theorem looped_unscaled_residual_exponential_blowup_counterexample :
    let unscaled_r4 : Int := (1 + 1) ^ 4
    let scaled_num : Int := (4 + 1) ^ 4
    let scaled_den : Int := 4 ^ 4
    (unscaled_r4 = 16) ∧
    (scaled_num < 3 * scaled_den) ∧
    (3 * scaled_den < unscaled_r4 * scaled_den) := by
  decide

/-- **Counterexample CE22 (iWSP Finite-Grid Overfit Refuted by Continuous Point Witness)**:
    Scaled by `2` to stay in integers (`x ∈ [-2, 2]` representing `[-1, 1]`):
    Let `spec(x) = 0` and candidate `cand(x) = max(0, 1 - |x|) - max(0, 1 - |x + 2|)` simplified
    to the hat pulse `cand(x) = ReLU(1 - |2x - 1|)` (scaled: `ReLU(1 - |u - 1|)` for `u = 2x ∈ {-2, 0, 2}`).
    - On finite grid `u ∈ {-2, 0, 2}` (i.e. `x ∈ {-1, 0, 1}`): `cand(u) = 0 = spec(u)` (100% pass!).
    - At interior point `u = 1` (i.e. `x = 1/2`): `cand(1) = 1 ≠ 0 = spec(1)`! -/
theorem iwsp_finite_grid_overfit_continuous_refutation_counterexample :
    let cand := fun u : Int =>
      let a : Int := u - 1
      let absA : Int := if 0 ≤ a then a else -a
      let z : Int := 1 - absA
      if 0 ≤ z then z else 0
    (cand (-2) = 0) ∧ (cand 0 = 0) ∧ (cand 2 = 0) ∧
    (cand 1 = 1) ∧ (cand 1 ≠ 0) := by
  decide

end NeruneVerify
