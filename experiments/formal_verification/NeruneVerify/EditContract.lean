import NeruneVerify.SemanticPreservation

/-!
# NeruneVerify.EditContract

Formal machine-checked proofs for Priority Area #4 (Partial Compilation Edit Contract E / I / B):
  - Theorem 9 (`direct_bundle_patch_eib_exact`): Universal E & I exactness for aligned bundle patching
  - Theorem 10 (`certified_dead_alloc_eib_exact`): Universal E & I exactness on D = [-R, R]^d
  - Theorem 11 (`deleted_hinge_cancel_exact`): Universal exactness of Audit Fix #2 (deleted hinge cancel)
-/

namespace NeruneVerify

open LinearOrderedField

section EditContract

variable {F : Type} [LinearOrderedField F]

/-- Single aligned unit patched by `w2' = w2 + delta / scale` where `w1 = scale * n`, `b1 = scale * c`. -/
theorem direct_unit_patch_delta {d : Nat}
    (n x : Fin d → F) (c v delta scale : F)
    (hscale0 : le zero scale) (hscalene : scale ≠ zero) :
    evalUnit { w1 := fun i => mul scale (n i), b1 := mul scale c, w2 := add v (fDiv delta scale) } x =
    add
      (evalUnit { w1 := fun i => mul scale (n i), b1 := mul scale c, w2 := v } x)
      (mul delta (fRelu (add (dot n x) c))) := by
  unfold evalUnit fDiv
  rw [dot_scale_left, ← left_distrib, relu_pos_homog hscale0, right_distrib]
  have hcancel : mul (mul delta (inv scale)) (mul scale (fRelu (add (dot n x) c))) =
      mul delta (fRelu (add (dot n x) c)) := by
    rw [mul_assoc delta (inv scale), ← mul_assoc (inv scale) scale,
        inv_mul_cancel hscalene, one_mul]
  rw [hcancel]

/-- **Theorem 9 (Universal DirectBundlePatch Edit Contract over E and I)**:
    For ANY aligned unit with `w1 = scale * n, b1 = scale * c` (`scale > 0`):
      - On Edit region `E` (`n·x + c ≥ 0`): output increases by EXACTLY `delta * (n·x + c)`.
      - On Invariant region `I` (`n·x + c ≤ 0`): output change is STRICTLY ZERO (`= orig`). -/
theorem direct_bundle_patch_eib_exact {d : Nat}
    (n x : Fin d → F) (c v delta scale : F)
    (hscale0 : le zero scale) (hscalene : scale ≠ zero) :
    (le zero (add (dot n x) c) →
      evalUnit { w1 := fun i => mul scale (n i), b1 := mul scale c, w2 := add v (fDiv delta scale) } x =
      add
        (evalUnit { w1 := fun i => mul scale (n i), b1 := mul scale c, w2 := v } x)
        (mul delta (add (dot n x) c))) ∧
    (le (add (dot n x) c) zero →
      evalUnit { w1 := fun i => mul scale (n i), b1 := mul scale c, w2 := add v (fDiv delta scale) } x =
      evalUnit { w1 := fun i => mul scale (n i), b1 := mul scale c, w2 := v } x) := by
  constructor
  · intro hE
    rw [direct_unit_patch_delta n x c v delta scale hscale0 hscalene, relu_of_nonneg hE]
  · intro hI
    rw [direct_unit_patch_delta n x c v delta scale hscale0 hscalene,
        relu_of_nonpos hI, mul_zero, add_zero]

/-- **Theorem 10 (Universal CertifiedDeadAlloc Edit Contract on D = [-R, R]^d)**:
    Replacing a unit certified MathematicallyDead on `[-R, R]^d` (`R * ‖w_old‖_1 + b_old ≤ 0`)
    with `{ w1 := n, b1 := c, w2 := slope }` yields:
      - On `D ∩ E` (`x ∈ [-R, R]^d` and `n·x + c ≥ 0`): `new - old = slope * (n·x + c)`.
      - On `D ∩ I` (`x ∈ [-R, R]^d` and `n·x + c ≤ 0`): `new = old = 0` (STRICTLY ZERO leakage!). -/
theorem certified_dead_alloc_eib_exact {d : Nat}
    (uOld : ReLUUnit F d) (n x : Fin d → F) (c slope R : F)
    (hR : le zero R)
    (hdead : le (add (mul R (l1Norm uOld.w1)) uOld.b1) zero)
    (hx : inBox x R) :
    (le zero (add (dot n x) c) →
      evalUnit { w1 := n, b1 := c, w2 := slope } x =
      add (evalUnit uOld x) (mul slope (add (dot n x) c))) ∧
    (le (add (dot n x) c) zero →
      evalUnit { w1 := n, b1 := c, w2 := slope } x = evalUnit uOld x) := by
  have hold : evalUnit uOld x = zero := dead_unit_eval_zero uOld hR hdead x hx
  constructor
  · intro hE
    rw [hold, zero_add]
    unfold evalUnit
    rw [relu_of_nonneg hE]
  · intro hI
    rw [hold]
    unfold evalUnit
    rw [relu_of_nonpos hI, mul_zero]

/-- **Theorem 11 (Deleted-Hinge Cancellation Exactness — Audit Fix #2)**:
    Setting `delta = -v * scale` (equivalently `w2' = v + (-v) = 0`) cancels an aligned
    hinge identically for ALL `x : Fin d → F`. -/
theorem deleted_hinge_cancel_exact {d : Nat}
    (u : ReLUUnit F d) (x : Fin d → F) :
    evalUnit { w1 := u.w1, b1 := u.b1, w2 := add u.w2 (neg u.w2) } x = zero := by
  unfold evalUnit
  rw [add_neg, zero_mul]

end EditContract

end NeruneVerify
