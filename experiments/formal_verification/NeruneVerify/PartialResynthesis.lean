import NeruneVerify.OrderedField
import NeruneVerify.SynthesisSoundness

/-!
# NeruneVerify.PartialResynthesis

Formal machine-checked proofs for Phase 10f (Neural HLS Algorithm-Level Partial Re-Synthesis):
  - **T43 (`key_remap_partial_resynth_eib_exact`)**: Universal `(E, I, B)` exactness and
    involution of S2 query-key swap partial re-synthesis (`swapKey ka kb`):
      1. Invariant set `I` (`q ≠ ka ∧ q ≠ kb`): `kvLookup pairs (swapKey ka kb q) = kvLookup pairs q`
         (zero leakage on all untouched query keys).
      2. Edit set `E`: `swapKey ka kb ka = kb` and `swapKey ka kb kb = ka`.
      3. Involution: `swapKey ka kb (swapKey ka kb q) = q` (exact reversible undo).
  - **T44 (`final_layer_dead_lane_override_eib_exact`)**: Universal `(E, I, B)` contract for
    final-layer reserved dead FFN lane override over any `[LinearOrderedField F]`:
      - On Invariant set `I` (`preAct ≤ 0`): patched readout equals original readout identically
        (`zero` leakage across all output coordinates).
      - On Edit set `E` (`0 ≤ preAct`): patched readout equals `orig + preAct * deltaOut`.
-/

namespace NeruneVerify

open LinearOrderedField

/-- Query-key swap permutation for S2 key-matching partial re-synthesis. -/
def swapKey {K : Type} [DecidableEq K] (ka kb q : K) : K :=
  if q = ka then kb else if q = kb then ka else q

/-- **Theorem 43 (Key-Remap Partial Re-Synthesis E/I Exactness & Involution)**:
    For any key type `K` with decidable equality and any key-value list `pairs`:
      1. `q ≠ ka → q ≠ kb → kvLookup pairs (swapKey ka kb q) = kvLookup pairs q` (zero leakage on I).
      2. `swapKey ka kb ka = kb ∧ swapKey ka kb kb = ka` (exact edit on E).
      3. `swapKey ka kb (swapKey ka kb q) = q` (exact involution / undo). -/
theorem key_remap_partial_resynth_eib_exact {K V : Type} [DecidableEq K]
    (pairs : List (K × V)) (ka kb q : K) :
    (q ≠ ka → q ≠ kb → kvLookup pairs (swapKey ka kb q) = kvLookup pairs q) ∧
    (swapKey ka kb ka = kb ∧ swapKey ka kb kb = ka) ∧
    (swapKey ka kb (swapKey ka kb q) = q) := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
  · intro h1 h2
    simp [swapKey, h1, h2]
  · simp [swapKey]
  · unfold swapKey
    by_cases h : kb = ka
    · simp [h]
    · simp [h]
  · unfold swapKey
    by_cases h1 : q = ka
    · subst h1
      by_cases h2 : kb = q
      · simp [h2]
      · simp [h2]
    · by_cases h2 : q = kb
      · subst h2
        simp [h1]
      · simp [h1, h2]

/-- **Theorem 44 (Final-Layer Reserved Dead FFN Lane Override E/I Exactness)**:
    Over any `[LinearOrderedField F]`, adding a single final-layer dead FFN lane
    `add orig (mul (fRelu preAct) deltaOut)` guarantees:
      - Invariant region `I` (`preAct ≤ 0`): output equals `orig` identically (zero leakage).
      - Edit region `E` (`0 ≤ preAct`): output equals `add orig (mul preAct deltaOut)`. -/
theorem final_layer_dead_lane_override_eib_exact {F : Type} [LinearOrderedField F]
    (orig preAct deltaOut : F) :
    (le preAct zero → add orig (mul (fRelu preAct) deltaOut) = orig) ∧
    (le zero preAct → add orig (mul (fRelu preAct) deltaOut) = add orig (mul preAct deltaOut)) := by
  constructor
  · intro hle
    rw [relu_of_nonpos hle, zero_mul, add_zero]
  · intro hge
    rw [relu_of_nonneg hge]

end NeruneVerify
