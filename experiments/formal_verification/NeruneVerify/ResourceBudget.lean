/-!
# NeruneVerify.ResourceBudget

Formal machine-checked proofs for Phase 10c (Neural HLS Resource Allocation & Cost Model):
  - **T37 (`resource_budget_monotonicity`)**: Additive resource budget monotonicity —
    if `base + delta ≤ budget`, then `base ≤ budget` (so budget infeasibility of a base
    synthesis cannot be cured by adding non-negative nodes/lanes).
  - **T38 (`dead_lane_allocation_conservation_and_exhaustion`)**: Exact conservation and
    exhaustion boundary for sequential reserved dead-lane allocations:
    if `used ≤ cap`, then `used + (cap - used) = cap`; if `cap < used`, allocation fails
    (cannot satisfy `used ≤ cap`).
-/

namespace NeruneVerify

/-- **Theorem 37 (Neural HLS Additive Resource Budget Monotonicity)**:
    For any `base, delta, budget : Nat`, `base + delta ≤ budget → base ≤ budget`. -/
theorem resource_budget_monotonicity (base delta budget : Nat)
    (h : base + delta ≤ budget) :
    base ≤ budget := by
  exact Nat.le_trans (Nat.le_add_right base delta) h

/-- **Theorem 38 (Reserved Dead-Lane Conservation and Exhaustion Boundary)**:
    For any `cap, used : Nat`:
      1. If `used ≤ cap`, remaining lanes `cap - used` satisfy `used + (cap - used) = cap`.
      2. If `cap < used`, then `¬ (used ≤ cap)` (exhaustion must be rejected). -/
theorem dead_lane_allocation_conservation_and_exhaustion (cap used : Nat) :
    (used ≤ cap → used + (cap - used) = cap) ∧
    (cap < used → ¬ (used ≤ cap)) := by
  constructor
  · intro h
    exact Nat.add_sub_of_le h
  · intro hlt hle
    exact Nat.not_lt_of_ge hle hlt

end NeruneVerify
