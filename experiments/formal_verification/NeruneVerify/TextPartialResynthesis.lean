import NeruneVerify.GenerationContract

/-!
# NeruneVerify.TextPartialResynthesis

Formal machine-checked proofs for Phase 11f (Natural-Language Partial Re-Synthesis & 4-Layer Preservation):
  - **T58 (`four_layer_preservation_hierarchy`)**: Proves the strict implication hierarchy across
    the 4 preservation layers on an invariant input:
      Logit equality (`l1 = l2`) ⟹ Token argmax equality (`argmax l1 = argmax l2`)
                                 ⟹ Decoded UTF-8 string equality (`decode (argmax l1) = decode (argmax l2)`),
    and 1-step policy equality on all prefixes ⟹ multi-step bounded autoregressive sequence equality.
  - **T59 (`string_override_eib_boundary_sound`)**: Proves that for a string-level override rule
    `overrideStr trig tgt s = if s = trig then tgt else s`:
      1. On Edit set `E` (`spec x = trig`): `overrideStr trig tgt (spec x) = tgt`.
      2. On Invariant & Boundary set `I ∪ B` (`spec x ≠ trig`): `overrideStr trig tgt (spec x) = spec x`
         (strictly zero boundary leakage).
-/

namespace NeruneVerify

/-- **Theorem 58 (4-Layer Preservation Hierarchy: Logit ⟹ Token ⟹ String & Sequence)**:
    1. Identical logits imply identical selected token IDs and identical decoded strings.
    2. Identical next-token policies (`∀ ctx, step1 ctx = step2 ctx`) imply identical bounded
       autoregressive generation sequences for every budget `maxNew` and prompt `ctx`. -/
theorem four_layer_preservation_hierarchy {Logits Tok Str : Type}
    (argmax : Logits → Tok) (decode : Tok → Option Str)
    (l1 l2 : Logits) (hLogit : l1 = l2)
    (step1 step2 : List Nat → Nat) (hStep : ∀ ctx, step1 ctx = step2 ctx)
    (eosId maxNew : Nat) (ctx : List Nat) :
    (argmax l1 = argmax l2) ∧
    (decode (argmax l1) = decode (argmax l2)) ∧
    (generateBounded step1 eosId maxNew ctx = generateBounded step2 eosId maxNew ctx) := by
  refine ⟨by rw [hLogit], by rw [hLogit], ?_⟩
  induction maxNew generalizing ctx with
  | zero =>
      simp [generateBounded]
  | succ n ih =>
      simp only [generateBounded, hStep ctx]
      by_cases hEos : step2 ctx = eosId
      · simp [hEos]
      · simp [hEos, ih (ctx ++ [step2 ctx])]

/-- String-level conditional response override rule. -/
def overrideStr {Str : Type} [DecidableEq Str] (trig tgt s : Str) : Str :=
  if s = trig then tgt else s

/-- **Theorem 59 (String-Level Override E/I/B Contract Exactness)**:
    For any string specification `spec : X → Str`:
      1. On `E` (`spec x = trig`): `overrideStr trig tgt (spec x) = tgt`.
      2. On `I ∪ B` (`spec x ≠ trig`): `overrideStr trig tgt (spec x) = spec x`. -/
theorem string_override_eib_boundary_sound {X Str : Type} [DecidableEq Str]
    (spec : X → Str) (trig tgt : Str) (x : X) :
    (spec x = trig → overrideStr trig tgt (spec x) = tgt) ∧
    (spec x ≠ trig → overrideStr trig tgt (spec x) = spec x) := by
  constructor
  · intro hEq
    simp [overrideStr, hEq]
  · intro hNe
    simp [overrideStr, hNe]

end NeruneVerify
