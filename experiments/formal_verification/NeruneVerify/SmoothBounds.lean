import NeruneVerify.Vectors

/-!
# NeruneVerify.SmoothBounds

Formal machine-checked proofs for Priority Area #6 (Smooth Activations: Softplus, SiLU, GELU):
  - Theorem 12 (`odd_gate_linear_gap_symmetry`): Proves `φ(z) - z = φ(-z)` for any gated
    activation `φ(z) = z * g(z)` with `g(z) + g(-z) = 1` (holds identically for SiLU and tanh-GELU,
    explaining why the positive-side linear gap has its interior extremum at `+|z*|`).
  - Theorem 13 (`smooth_quasi_dead_patch_i_bound_sound`): Universal ID error upper bound on I_ε
    for sharpness-dial `γ` quasi-dead patching (valid for ALL `x ∈ [-R, R]^d ∩ I_ε`).
  - Theorem 14 (`smooth_quasi_dead_patch_e_bound_sound`): Universal ID error upper bound on E_ε
    for sharpness-dial `γ` quasi-dead patching (valid for ALL `x ∈ [-R, R]^d ∩ E_ε`).
-/

namespace NeruneVerify

open LinearOrderedField

section SmoothBounds

variable {F : Type} [LinearOrderedField F]

/-- **Theorem 12 (Exact Algebraic Reflection Symmetry of SiLU and tanh-GELU)**:
    For ANY gated activation `φ(z) = z * g(z)` whose gate satisfies `g(z) + g(-z) = 1`
    (which holds for both `SiLU` via `σ(z) + σ(-z) = 1` and `tanh-GELU` via
    `0.5*(1 + tanh(u(z))) + 0.5*(1 + tanh(u(-z))) = 1` since `u(-z) = -u(z)`):
      `∀ z : F, φ(z) - z = φ(-z)`.
    Consequently, `|φ(z) - z| = |φ(-z)|` for all `z ≥ 0`, so the positive-side linear-gap
    interior extremum lies at `+|z*|` (mirroring the negative lobe `z* < 0`). -/
theorem odd_gate_linear_gap_symmetry (g : F → F)
    (hgate : ∀ z, add (g z) (g (neg z)) = one) (z : F) :
    fSub (mul z (g z)) z = mul (neg z) (g (neg z)) := by
  have hg : fSub (g z) one = neg (g (neg z)) := by
    unfold fSub
    apply neg_eq_of_add_eq_zero
    rw [add_comm (g (neg z)), add_assoc, add_comm (neg one) (g (neg z)),
        ← add_assoc, hgate z, add_neg]
  have hstep : fSub (mul z (g z)) z = mul z (fSub (g z) one) := by
    unfold fSub
    rw [left_distrib, mul_neg, mul_one]
  rw [hstep, hg, mul_neg, neg_mul]

/-- Abstract certified smooth activation interface (instantiated over `ℝ` for Softplus/SiLU/GELU). -/
structure SmoothActCert (F : Type) [LinearOrderedField F] where
  phi : F → F
  /-- Certified upper bound on `|phi(z)|` over `[lo, hi]`. -/
  supAbsInterval : F → F → F
  supAbsInterval_sound : ∀ lo hi z, le lo z → le z hi → le (fAbs (phi z)) (supAbsInterval lo hi)
  /-- Certified upper bound on `|phi(z)|` over negative ray `(-∞, upper]`. -/
  supAbsNegRay : F → F
  supAbsNegRay_sound : ∀ upper z, le z upper → le (fAbs (phi z)) (supAbsNegRay upper)
  /-- Certified upper bound on `|phi(z) - z|` over positive interval `[lo, hi]`. -/
  supLinGapPos : F → F → F
  supLinGapPos_sound : ∀ lo hi z, le lo z → le z hi → le (fAbs (fSub (phi z) z)) (supLinGapPos lo hi)

/-- **Theorem 13 (Universal ID Invariant-Region Error Upper Bound for Smooth Quasi-Dead Patch)**:
    Replacing unit `(wOld, bOld, vOld)` with `(γ*n, γ*c, slope/γ)` satisfies, for ALL
    `x ∈ [-R, R]^d` in `I_ε` (`n·x + c ≤ -ε`):
      `|newUnit(x) - oldUnit(x)| ≤ |vOld| * supAbsInterval(zLo, zHi) + |slope/γ| * supAbsNegRay(-γ*ε)`.
    Note: holds universally over the continuous region `D_ID ∩ I_ε`, NOT only finite grid points! -/
theorem smooth_quasi_dead_patch_i_bound_sound {d : Nat}
    (act : SmoothActCert F)
    (wOld n x : Fin d → F) (bOld vOld c slope gamma eps R : F)
    (hR : le zero R) (hgamma : le zero gamma)
    (hx : inBox x R)
    (hI : le (add (dot n x) c) (neg eps)) :
    let oldOut := mul vOld (act.phi (add (dot wOld x) bOld))
    let newOut := mul (fDiv slope gamma) (act.phi (add (dot (fun i => mul gamma (n i)) x) (mul gamma c)))
    let zLo := add (neg (mul R (l1Norm wOld))) bOld
    let zHi := add (mul R (l1Norm wOld)) bOld
    le (fAbs (fSub newOut oldOut))
       (add (mul (fAbs vOld) (act.supAbsInterval zLo zHi))
            (mul (fAbs (fDiv slope gamma)) (act.supAbsNegRay (neg (mul gamma eps))))) := by
  intro oldOut newOut zLo zHi
  have htri : le (fAbs (fSub newOut oldOut)) (add (fAbs oldOut) (fAbs newOut)) := by
    unfold fSub
    rw [add_comm (fAbs oldOut) (fAbs newOut)]
    have h1 := abs_add_le newOut (neg oldOut)
    rw [abs_neg] at h1
    exact h1
  have hold_in_lo : le zLo (add (dot wOld x) bOld) :=
    add_le_add_right (neg_l1_box_le_dot hR hx) bOld
  have hold_in_hi : le (add (dot wOld x) bOld) zHi :=
    add_le_add_right (dot_le_l1_box hR hx) bOld
  have hold_bound : le (fAbs oldOut) (mul (fAbs vOld) (act.supAbsInterval zLo zHi)) := by
    change le (fAbs (mul vOld (act.phi (add (dot wOld x) bOld)))) _
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (act.supAbsInterval_sound zLo zHi _ hold_in_lo hold_in_hi) (abs_nonneg vOld)
  have hnew_pre : le (add (dot (fun i => mul gamma (n i)) x) (mul gamma c)) (neg (mul gamma eps)) := by
    rw [dot_scale_left, ← left_distrib, ← mul_neg]
    exact mul_le_mul_of_nonneg_left hI hgamma
  have hnew_bound : le (fAbs newOut) (mul (fAbs (fDiv slope gamma)) (act.supAbsNegRay (neg (mul gamma eps)))) := by
    change le (fAbs (mul (fDiv slope gamma) _)) _
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (act.supAbsNegRay_sound (neg (mul gamma eps)) _ hnew_pre) (abs_nonneg _)
  exact le_trans htri (add_le_add hold_bound hnew_bound)

/-- **Theorem 14 (Universal ID Edit-Region Error Upper Bound for Smooth Quasi-Dead Patch)**:
    For ALL `x ∈ [-R, R]^d` in `E_ε` (`ε ≤ n·x + c ≤ zMax`):
      `|(newOut - oldOut) - slope * (n·x + c)| ≤ |vOld| * supAbsInterval(zLo, zHi) + |slope/γ| * supLinGapPos(γ*ε, γ*zMax)`. -/
theorem smooth_quasi_dead_patch_e_bound_sound {d : Nat}
    (act : SmoothActCert F)
    (wOld n x : Fin d → F) (bOld vOld c slope gamma eps zMax R : F)
    (hR : le zero R) (hgamma0 : le zero gamma) (hgammane : gamma ≠ zero)
    (hx : inBox x R)
    (hElo : le eps (add (dot n x) c))
    (hEhi : le (add (dot n x) c) zMax) :
    let oldOut := mul vOld (act.phi (add (dot wOld x) bOld))
    let zRaw := add (dot n x) c
    let newOut := mul (fDiv slope gamma) (act.phi (add (dot (fun i => mul gamma (n i)) x) (mul gamma c)))
    let zLo := add (neg (mul R (l1Norm wOld))) bOld
    let zHi := add (mul R (l1Norm wOld)) bOld
    le (fAbs (fSub (fSub newOut oldOut) (mul slope zRaw)))
       (add (mul (fAbs vOld) (act.supAbsInterval zLo zHi))
            (mul (fAbs (fDiv slope gamma)) (act.supLinGapPos (mul gamma eps) (mul gamma zMax)))) := by
  intro oldOut zRaw newOut zLo zHi
  have hscaled_z : add (dot (fun i => mul gamma (n i)) x) (mul gamma c) = mul gamma zRaw := by
    rw [dot_scale_left, ← left_distrib]
  have hslope_rewrite : mul slope zRaw = mul (fDiv slope gamma) (mul gamma zRaw) := by
    unfold fDiv
    rw [mul_assoc slope (inv gamma), ← mul_assoc (inv gamma) gamma, inv_mul_cancel hgammane, one_mul]
  have hrearr : fSub (fSub newOut oldOut) (mul slope zRaw) =
      add (neg oldOut) (mul (fDiv slope gamma) (fSub (act.phi (mul gamma zRaw)) (mul gamma zRaw))) := by
    change fSub (fSub (mul (fDiv slope gamma) (act.phi _)) oldOut) (mul slope zRaw) = _
    rw [hscaled_z, hslope_rewrite]
    unfold fSub
    rw [left_distrib (fDiv slope gamma), mul_neg]
    rw [add_assoc, add_comm (neg oldOut) (neg (mul (fDiv slope gamma) (mul gamma zRaw))),
        ← add_assoc, add_comm _ (neg oldOut)]
  rw [hrearr]
  have htri := abs_add_le (neg oldOut)
    (mul (fDiv slope gamma) (fSub (act.phi (mul gamma zRaw)) (mul gamma zRaw)))
  rw [abs_neg] at htri
  have hold_bound : le (fAbs oldOut) (mul (fAbs vOld) (act.supAbsInterval zLo zHi)) := by
    change le (fAbs (mul vOld (act.phi (add (dot wOld x) bOld)))) _
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (act.supAbsInterval_sound zLo zHi _
        (add_le_add_right (neg_l1_box_le_dot hR hx) bOld)
        (add_le_add_right (dot_le_l1_box hR hx) bOld))
      (abs_nonneg vOld)
  have hgap_bound : le
      (fAbs (mul (fDiv slope gamma) (fSub (act.phi (mul gamma zRaw)) (mul gamma zRaw))))
      (mul (fAbs (fDiv slope gamma)) (act.supLinGapPos (mul gamma eps) (mul gamma zMax))) := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left
      (act.supLinGapPos_sound (mul gamma eps) (mul gamma zMax) (mul gamma zRaw)
        (mul_le_mul_of_nonneg_left hElo hgamma0)
        (mul_le_mul_of_nonneg_left hEhi hgamma0))
      (abs_nonneg _)
  exact le_trans htri (add_le_add hold_bound hgap_bound)

end SmoothBounds

end NeruneVerify
