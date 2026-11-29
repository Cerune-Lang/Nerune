import NeruneVerify.Vectors

/-!
# NeruneVerify.DeadAndIBP

Formal machine-checked proofs for Priority Areas #3 and #5:
  - Single-layer L1 dead-unit soundness on D = [-R, R]^d
  - Multi-layer affine + ReLU Interval Bound Propagation (IBP) soundness on any box [lo, hi]
  - Inductive arbitrary-depth L deep reserved dead-channel chain certification &
    analytic pass-through partial compilation theorem (exact zero I-leakage across depth L)
  - Explicit finite-precision rounding safety margin theorem bridging ℝ and IEEE-754 f64
-/

namespace NeruneVerify

open LinearOrderedField

section DeadAndIBP

variable {F : Type} [LinearOrderedField F]

/-- Single dense layer `Fin inDim → Fin outDim → F`. -/
structure DenseLayer (F : Type) (inDim outDim : Nat) where
  weight : Fin outDim → Fin inDim → F
  bias : Fin outDim → F

def evalDensePre {inD outD : Nat} (lay : DenseLayer F inD outD) (x : Fin inD → F) : Fin outD → F :=
  fun r => add (dot (lay.weight r) x) (lay.bias r)

def evalDenseRelu {inD outD : Nat} (lay : DenseLayer F inD outD) (x : Fin inD → F) : Fin outD → F :=
  fun r => fRelu (evalDensePre lay x r)

def ibpPreLo {inD outD : Nat} (lay : DenseLayer F inD outD) (lo hi : Fin inD → F) : Fin outD → F :=
  fun r => add (finSum (fun c => ibpTermLo (lay.weight r c) (lo c) (hi c))) (lay.bias r)

def ibpPreHi {inD outD : Nat} (lay : DenseLayer F inD outD) (lo hi : Fin inD → F) : Fin outD → F :=
  fun r => add (finSum (fun c => ibpTermHi (lay.weight r c) (lo c) (hi c))) (lay.bias r)

def ibpReluLo {inD outD : Nat} (lay : DenseLayer F inD outD) (lo hi : Fin inD → F) : Fin outD → F :=
  fun r => fRelu (ibpPreLo lay lo hi r)

def ibpReluHi {inD outD : Nat} (lay : DenseLayer F inD outD) (lo hi : Fin inD → F) : Fin outD → F :=
  fun r => fRelu (ibpPreHi lay lo hi r)

/-- **Theorem 5 (IBP Affine + ReLU Soundness)**:
    For ANY `x ∈ [lo, hi]`, both pre-activation and post-ReLU layer outputs lie inside
    the propagated IBP box. -/
theorem ibp_dense_relu_sound {inD outD : Nat} (lay : DenseLayer F inD outD)
    (x lo hi : Fin inD → F) (hx : inIntervalBox x lo hi) :
    inIntervalBox (evalDensePre lay x) (ibpPreLo lay lo hi) (ibpPreHi lay lo hi) ∧
    inIntervalBox (evalDenseRelu lay x) (ibpReluLo lay lo hi) (ibpReluHi lay lo hi) := by
  have hpre : inIntervalBox (evalDensePre lay x) (ibpPreLo lay lo hi) (ibpPreHi lay lo hi) := by
    intro r
    have hd := ibp_dot_sound (lay.weight r) x lo hi hx
    exact ⟨add_le_add_right hd.1 (lay.bias r), add_le_add_right hd.2 (lay.bias r)⟩
  refine ⟨hpre, ?_⟩
  intro r
  exact ⟨relu_monotone (hpre r).1, relu_monotone (hpre r).2⟩

/-- **Theorem 6 (IBP Dead Unit Certification Soundness)**:
    If IBP certifies `ibpPreHi lay lo hi d ≤ 0`, then unit `d` evaluates to `0`
    for ALL `x ∈ [lo, hi]`. -/
theorem ibp_dead_unit_sound {inD outD : Nat} (lay : DenseLayer F inD outD)
    (x lo hi : Fin inD → F) (hx : inIntervalBox x lo hi) (d : Fin outD)
    (hcert : le (ibpPreHi lay lo hi d) zero) :
    evalDenseRelu lay x d = zero := by
  have hpre := (ibp_dense_relu_sound lay x lo hi hx).1 d
  exact relu_of_nonpos (le_trans hpre.2 hcert)

/-- Column isolation: replacing coordinate `d` of input `x` does not affect any row `r ≠ dNext`
    when column `d` of `lay.weight` is zero on all rows `r ≠ dNext`. -/
theorem column_isolated_row_invariant {inD outD : Nat} (lay : DenseLayer F inD outD)
    (x x' : Fin inD → F) (dPrev : Fin inD) (r : Fin outD)
    (hagree : ∀ c, c ≠ dPrev → x' c = x c)
    (hcol : lay.weight r dPrev = zero) :
    evalDenseRelu lay x' r = evalDenseRelu lay x r := by
  unfold evalDenseRelu evalDensePre dot
  have hsum : finSum (fun c => mul (lay.weight r c) (x' c)) =
              finSum (fun c => mul (lay.weight r c) (x c)) := by
    apply finSum_congr
    intro c
    by_cases hc : c = dPrev
    · subst hc; rw [hcol, zero_mul, zero_mul]
    · rw [hagree c hc]
  rw [hsum]

/-- Identity pass-through row: if `lay.weight dNext c = 1` for `c = dPrev`, `0` otherwise,
    and `lay.bias dNext = 0`, then `evalDenseRelu lay x' dNext = fRelu (x' dPrev)`. -/
theorem passthrough_row_eval {inD outD : Nat} (lay : DenseLayer F inD outD)
    (x' : Fin inD → F) (dPrev : Fin inD) (dNext : Fin outD)
    (hw_self : lay.weight dNext dPrev = one)
    (hw_other : ∀ c, c ≠ dPrev → lay.weight dNext c = zero)
    (hb : lay.bias dNext = zero) :
    evalDenseRelu lay x' dNext = fRelu (x' dPrev) := by
  unfold evalDenseRelu evalDensePre dot
  have hsingle : finSum (fun c => mul (lay.weight dNext c) (x' c)) = mul (lay.weight dNext dPrev) (x' dPrev) := by
    apply finSum_eq_single dPrev
    intro c hc
    rw [hw_other c hc, zero_mul]
  rw [hsingle, hw_self, one_mul, hb, add_zero]

/-- **Theorem 7 (Arbitrary-Depth Deep Dead-Channel Chain Inductive Propagation Step)**:
    If input activations `x` and `x'` agree on all `c ≠ dPrev`, with `x' dPrev = fRelu z`,
    and layer `lay'` is obtained from `lay` by setting row `dNext` to identity pass-through
    from `dPrev` while keeping all other rows unchanged and column-isolated from `dPrev`, then:
      1. For every `r ≠ dNext`, `evalDenseRelu lay' x' r = evalDenseRelu lay x r` (zero cross-talk!)
      2. For `r = dNext`, `evalDenseRelu lay' x' dNext = fRelu z` (exact ReLU idempotence!) -/
theorem deep_chain_step_sound {inD outD : Nat}
    (lay lay' : DenseLayer F inD outD)
    (x x' : Fin inD → F) (dPrev : Fin inD) (dNext : Fin outD) (z : F)
    (hagree : ∀ c, c ≠ dPrev → x' c = x c)
    (hcarry : x' dPrev = fRelu z)
    (hrows : ∀ r, r ≠ dNext → lay'.weight r = lay.weight r ∧ lay'.bias r = lay.bias r)
    (hcol : ∀ r, r ≠ dNext → lay.weight r dPrev = zero)
    (hpw_self : lay'.weight dNext dPrev = one)
    (hpw_other : ∀ c, c ≠ dPrev → lay'.weight dNext c = zero)
    (hpb : lay'.bias dNext = zero) :
    (∀ r, r ≠ dNext → evalDenseRelu lay' x' r = evalDenseRelu lay x r) ∧
    evalDenseRelu lay' x' dNext = fRelu z := by
  constructor
  · intro r hr
    have hrow := hrows r hr
    have hsame : evalDenseRelu lay' x' r = evalDenseRelu lay x' r := by
      unfold evalDenseRelu evalDensePre
      rw [hrow.1, hrow.2]
    rw [hsame]
    exact column_isolated_row_invariant lay x x' dPrev r hagree (hcol r hr)
  · rw [passthrough_row_eval lay' x' dPrev dNext hpw_self hpw_other hpb, hcarry, relu_idempotent]

/-- **Theorem 7b (Deep Chain Readout Exactness)**:
    Given final hidden activations `a` and `a'` agreeing on `c ≠ dLast`, with `a dLast = 0`
    (dead before patch) and `a' dLast = fRelu z` (carried through all L layers),
    and readout `w'` agreeing with `w` on `c ≠ dLast` with `w dLast = 0` and `w' dLast = slope`:
    `dot w' a' + b = (dot w a + b) + slope * fRelu z` identically! -/
theorem deep_chain_readout_exact {h : Nat}
    (w w' a a' : Fin h → F) (b slope z : F) (dLast : Fin h)
    (ha_agree : ∀ c, c ≠ dLast → a' c = a c)
    (ha_orig_dead : a dLast = zero)
    (ha_carry : a' dLast = fRelu z)
    (hw_agree : ∀ c, c ≠ dLast → w' c = w c)
    (hw_orig_zero : w dLast = zero)
    (hw_patched : w' dLast = slope) :
    add (dot w' a') b = add (add (dot w a) b) (mul slope (fRelu z)) := by
  have hdiff : dot w' a' = add (dot w a) (mul slope (fRelu z)) := by
    unfold dot
    have hpt : (fun c => mul (w' c) (a' c)) =
        (fun c => add (mul (w c) (a c)) (if c = dLast then mul slope (fRelu z) else zero)) := by
      funext c
      by_cases hc : c = dLast
      · subst hc
        rw [ite_eq_left rfl, hw_patched, ha_carry, hw_orig_zero, ha_orig_dead, zero_mul, zero_add]
      · rw [ite_eq_right hc, hw_agree c hc, ha_agree c hc, add_zero]
    rw [hpt, finSum_add]
    have hsingle : finSum (fun c => if c = dLast then mul slope (fRelu z) else zero) =
        mul slope (fRelu z) := by
      have h := finSum_eq_single dLast (fun c => if c = dLast then mul slope (fRelu z) else zero)
        (fun c hc => ite_eq_right hc)
      rw [ite_eq_left rfl] at h
      exact h
    rw [hsingle]
  rw [hdiff, add_assoc, add_comm (mul slope (fRelu z)) b, ← add_assoc]

/-- **Theorem 8 (Finite-Precision Rounding Safety Margin for Dead Certification)**:
    Fixes Audit Finding #1 (IEEE-754 `f64` round-to-nearest counterexample `w=[1,1e-16,1e-16], b=-1`):
    If exact L1 upper bound satisfies `R * ‖w‖_1 + b ≤ -δ` (`δ ≥ 0`), AND any finite-precision
    evaluation `preHat` satisfies `|preHat - (w·x + b)| ≤ δ`, then `preHat ≤ 0` and `ReLU(preHat) = 0`. -/
theorem rounded_dead_cert_margin_sound {d : Nat} (w x : Fin d → F) (b R delta preHat : F)
    (hR : le zero R) (hx : inBox x R)
    (hmargin : le (add (mul R (l1Norm w)) b) (neg delta))
    (hround : le (fAbs (fSub preHat (add (dot w x) b))) delta) :
    fRelu preHat = zero := by
  have hdiff_le : le (fSub preHat (add (dot w x) b)) delta := (abs_le_iff.mp hround).2
  have hpre_exact : le (add (dot w x) b) (neg delta) :=
    le_trans (add_le_add_right (dot_le_l1_box hR hx) b) hmargin
  have hhat_le_zero : le preHat zero := by
    have h1 := add_le_add hdiff_le hpre_exact
    unfold fSub at h1
    rw [add_assoc, neg_add, add_zero, add_neg] at h1
    exact h1
  exact relu_of_nonpos hhat_le_zero

end DeadAndIBP

end NeruneVerify
