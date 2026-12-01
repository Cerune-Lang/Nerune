import NeruneVerify.TokenizerSemantics
import NeruneVerify.ReverseSynthesisEquiv
import NeruneVerify.TextCausalExtraction
import NeruneVerify.TextPartialResynthesis
import NeruneVerify.CrossTokenizerEquiv

/-!
# NeruneVerify.NaturalLanguageHLSIntegrated

Integrated formal machine-checked proofs for Phase 11h (End-to-End Natural-Language Neural HLS):
  - **T62 (`natural_language_hls_end_to_end_sound`)**: Composes reversible tokenization,
    causal text-level extraction, string-level `(E, I, B)` partial re-synthesis, and
    cross-tokenizer string equivalence into one unified theorem:
      1. On Edit inputs `E` (`specStr s = trig`): `dec2 (mPatched (enc2 s)) = some tgt`.
      2. On Invariant & Boundary inputs `I ∪ B` (`specStr s ≠ trig`):
         `dec2 (mPatched (enc2 s)) = dec1 (mOrig (enc1 s))` (exact preservation across tokenizers & edits).
  - **T63 (`natural_language_hls_fail_closed`)**: Proves fail-closed safety of the natural-language
    Neural HLS pipeline under BOTH non-causal source models (`¬ causalOk`, CE12) AND invalid
    token IDs (`vocabSize ≤ tid ∨ tid = 3`).
-/

namespace NeruneVerify

/-- **Theorem 62 (End-to-End Natural-Language Neural HLS Soundness)**:
    Given reversible tokenizers `(enc1, dec1)` and `(enc2, dec2)` over distinct token spaces
    `Tok1`, `Tok2`, an original model `mOrig` implementing `specStr`, and a partially re-synthesized
    model `mPatched` implementing `overrideStr trig tgt ∘ specStr`:
      1. For every `s` in Edit set `E` (`specStr s = trig`), `dec2 (mPatched (enc2 s)) = some tgt`.
      2. For every `s` in Invariant/Boundary set `I ∪ B` (`specStr s ≠ trig`),
         `dec2 (mPatched (enc2 s)) = dec1 (mOrig (enc1 s))`. -/
theorem natural_language_hls_end_to_end_sound {Str Tok1 Tok2 : Type} [DecidableEq Str]
    (enc1 : Str → Tok1) (dec1 : Tok1 → Option Str)
    (enc2 : Str → Tok2) (dec2 : Tok2 → Option Str)
    (mOrig : Tok1 → Tok1) (mPatched : Tok2 → Tok2)
    (specStr : Str → Str) (trig tgt : Str)
    (hRev1 : ∀ s, dec1 (enc1 s) = some s)
    (hRev2 : ∀ s, dec2 (enc2 s) = some s)
    (hOrig : ∀ s, mOrig (enc1 s) = enc1 (specStr s))
    (hPatched : ∀ s, mPatched (enc2 s) = enc2 (overrideStr trig tgt (specStr s))) (s : Str) :
    (specStr s = trig → dec2 (mPatched (enc2 s)) = some tgt) ∧
    (specStr s ≠ trig → dec2 (mPatched (enc2 s)) = dec1 (mOrig (enc1 s))) := by
  have hP := text_level_causal_abstraction_sound enc2 dec2 mPatched
    (fun x => overrideStr trig tgt (specStr x)) hRev2 hPatched s
  have hO := text_level_causal_abstraction_sound enc1 dec1 mOrig specStr hRev1 hOrig s
  have hEIB := string_override_eib_boundary_sound specStr trig tgt s
  constructor
  · intro hEq
    rw [hP, hEIB.1 hEq]
  · intro hNe
    rw [hP, hEIB.2 hNe, hO]

/-- **Theorem 63 (Natural-Language Neural HLS Fail-Closed Safety)**:
    1. If source model fails causal certification (`¬ causalOk`), reverse synthesis returns `none`.
    2. If an input token sequence contains an invalid ID (`vocabSize ≤ tid ∨ tid = 3`),
       checked decoding returns `none`. -/
theorem natural_language_hls_fail_closed {S : Type}
    (spec : S) (funcOk causalOk : Prop) [Decidable funcOk] [Decidable causalOk]
    (vocabSize : Nat) (seq : List Nat) :
    (¬ causalOk → revSynthCertify spec funcOk causalOk = none) ∧
    ((∃ tid ∈ seq, vocabSize ≤ tid ∨ tid = 3) → checkTokenIds vocabSize seq = none) := by
  constructor
  · exact sec_rejects_non_causal_memorizer spec funcOk causalOk
  · exact tokenizer_rejects_invalid_token_id vocabSize seq

end NeruneVerify
