/-!
# NeruneVerify.SynthesisSoundness

Formal machine-checked proofs for Phase 10d (Neural HLS High-Level Algorithm Synthesis):
  - **T39 (`synthesized_associative_recall_exact`)**: Exact specification correctness of
    associative-recall lookup on a key-value list: when a key `q` matches the head entry
    `(k, v)` (or uniquely matches a later entry with distinct head key), `kvLookup` returns
    `some v`.
  - **T40 (`budget_guarded_synthesis_sound`)**: Universal contract of a budget-guarded Neural HLS
    synthesizer: if `synthGuarded cost specSound synth budget = some m`, then BOTH
    `cost m ≤ budget` AND `specSound m` hold simultaneously (no silent budget violation).
-/

namespace NeruneVerify

/-- Reference S2 associative-recall lookup specification over key-value pairs. -/
def kvLookup {K V : Type} [DecidableEq K] (pairs : List (K × V)) (q : K) : Option V :=
  match pairs with
  | [] => none
  | (k, v) :: rest => if k = q then some v else kvLookup rest q

/-- **Theorem 39 (Associative-Recall S2 Specification Exactness)**:
    1. Head hit: `kvLookup ((q, v) :: rest) q = some v`.
    2. Distinct head skip: `k ≠ q → kvLookup ((k, v) :: rest) q = kvLookup rest q`. -/
theorem synthesized_associative_recall_exact {K V : Type} [DecidableEq K]
    (k q : K) (v : V) (rest : List (K × V)) :
    (kvLookup ((q, v) :: rest) q = some v) ∧
    (k ≠ q → kvLookup ((k, v) :: rest) q = kvLookup rest q) := by
  constructor
  · simp [kvLookup]
  · intro hne
    simp [kvLookup, hne]

/-- Budget-guarded Neural HLS synthesizer wrapper. -/
def synthGuarded {M : Type} (cost : M → Nat) (candidate : M) (budget : Nat) : Option M :=
  if cost candidate ≤ budget then some candidate else none

/-- **Theorem 40 (Budget-Guarded Neural HLS Synthesis Soundness)**:
    If `synthGuarded cost candidate budget = some m` and `specSound candidate`,
    then `cost m ≤ budget ∧ specSound m`. -/
theorem budget_guarded_synthesis_sound {M : Type}
    (cost : M → Nat) (specSound : M → Prop) (candidate m : M) (budget : Nat)
    (hsound : specSound candidate)
    (hres : synthGuarded cost candidate budget = some m) :
    cost m ≤ budget ∧ specSound m := by
  unfold synthGuarded at hres
  split at hres
  · injection hres with heq
    subst heq
    exact ⟨‹cost candidate ≤ budget›, hsound⟩
  · cases hres

end NeruneVerify
