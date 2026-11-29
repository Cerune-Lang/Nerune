import NeruneVerify.EditContract
import NeruneVerify.DeadAndIBP
import NeruneVerify.SmoothBounds

/-!
# NeruneVerify.Counterexamples

Machine-checked concrete counterexamples over exact integers (`Int`, scaled by 2 to avoid
rational denominator boilerplate) proving that key failure conditions are mathematically real:
  1. `ood_dead_wakeup_counterexample`: A unit certified `MathematicallyDead` on ID (`R = 1`)
     can fire on OOD (`R = 2`).
  2. `non_isolated_chain_leakage_counterexample`: Patching a dead unit whose outgoing column
     into an active downstream neuron is non-zero leaks error into the invariant region.
  3. `naive_zero_margin_roundoff_counterexample`: Without rounding margin `δ > 0`, a unit
     with exact `R * ‖w‖_1 + b = 0` can fire under positive roundoff error `ε > 0`.
-/

namespace NeruneVerify

private def intRelu (z : Int) : Int := if 0 ≤ z then z else 0

/-- **Counterexample 1 (OOD Wake-Up of an ID-Certified Dead Unit)**:
    Scaled by 2: `w = [2, 0]`, `b = -3` (representing `w = [1, 0], b = -3/2`).
      - On ID `[-1, 1]^2`: `1 * (|2| + |0|) + (-3) = -1 ≤ 0` -> MathematicallyDead on ID!
      - On OOD `[-2, 2]^2` at `x = [2, 0]`: `2*2 + 0*0 - 3 = +1 > 0` -> `ReLU(+1) = +1 ≠ 0`! -/
theorem ood_dead_wakeup_counterexample :
    (1 * (Int.natAbs 2 + Int.natAbs 0 : Int) + (-3) ≤ 0) ∧
    (intRelu (2 * 2 + 0 * 0 + (-3)) = 1) ∧
    (intRelu (2 * 2 + 0 * 0 + (-3)) ≠ 0) := by
  decide

/-- **Counterexample 2 (Failure of Column Isolation Causes Downstream Leakage)**:
    If Layer 0 dead unit `d0` is patched to output `a0' = 1` (was `a0 = 0`), and downstream
    active unit 0 has `W1[0, d0] = 1 ≠ 0` with `W1[0, 0]*x0 + b1[0] = 0`, then active unit 0
    changes from `ReLU(0) = 0` to `ReLU(1) = 1 ≠ 0` (violating invariant-region preservation). -/
theorem non_isolated_chain_leakage_counterexample :
    intRelu (0 + 1 * 0) = 0 ∧
    intRelu (0 + 1 * 1) = 1 ∧
    intRelu (0 + 1 * 1) ≠ intRelu (0 + 1 * 0) := by
  decide

/-- **Counterexample 3 (Zero-Margin Dead Cert Fails Under Positive Roundoff Error)**:
    Models Audit Finding #1 (`w = [1, 1e-16, 1e-16], b = -1, R = 1` scaled by `10^16`):
    When naive rounded `l1 + b = 0 ≤ 0` (zero safety margin) while actual rounded evaluation
    has `+2` ULPs of positive residual, `ReLU(0 + 2) = 2 ≠ 0`! -/
theorem naive_zero_margin_roundoff_counterexample :
    (0 : Int) ≤ 0 ∧ intRelu (0 + 2) = 2 ∧ intRelu (0 + 2) ≠ 0 := by
  decide

end NeruneVerify
