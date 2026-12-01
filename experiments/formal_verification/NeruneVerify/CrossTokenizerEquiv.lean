import NeruneVerify.TokenizerSemantics
import NeruneVerify.TextCausalExtraction

/-!
# NeruneVerify.CrossTokenizerEquiv

Formal machine-checked proofs for Phase 11g (Cross-Tokenizer Semantic Equivalence & Boundary Fusion):
  - **T60 (`cross_tokenizer_string_sec_sound`)**: For ANY two distinct token spaces `Tok1`, `Tok2`
    with reversible tokenizers `(enc1, dec1)` and `(enc2, dec2)` and models `M1`, `M2`:
    if both models satisfy the same string-level specification `specStr : Str → Str`
    (`M1 (enc1 s) = enc1 (specStr s)` and `M2 (enc2 s) = enc2 (specStr s)`), then their decoded
    string behaviors are identically equal (`∀ s, dec1 (M1 (enc1 s)) = dec2 (M2 (enc2 s))`),
    completely independent of vocabulary size, token IDs, or sequence lengths.
  - **T61 (`boundary_fusion_breaks_fixed_slot_length`)**: Machine-checked counterexample proving
    that fusing a key-value pair `(l, r) ↦ m` strictly reduces token length (`2 → 1`), breaking
    any fixed-slot index assumption (`seq.length = 2` no longer holds after fusion).
-/

namespace NeruneVerify

/-- **Theorem 60 (Cross-Tokenizer String-Level Semantic Equivalence Soundness)**:
    Two models over completely different token spaces `Tok1` and `Tok2` that both implement
    the same string-level specification `specStr` under reversible tokenizers produce identical
    decoded strings on every input `s : Str`. -/
theorem cross_tokenizer_string_sec_sound {Str Tok1 Tok2 : Type}
    (enc1 : Str → Tok1) (dec1 : Tok1 → Option Str)
    (enc2 : Str → Tok2) (dec2 : Tok2 → Option Str)
    (m1 : Tok1 → Tok1) (m2 : Tok2 → Tok2) (specStr : Str → Str)
    (hRev1 : ∀ s, dec1 (enc1 s) = some s)
    (hRev2 : ∀ s, dec2 (enc2 s) = some s)
    (hM1 : ∀ s, m1 (enc1 s) = enc1 (specStr s))
    (hM2 : ∀ s, m2 (enc2 s) = enc2 (specStr s)) :
    ∀ s, dec1 (m1 (enc1 s)) = dec2 (m2 (enc2 s)) := by
  intro s
  rw [text_level_causal_abstraction_sound enc1 dec1 m1 specStr hRev1 hM1 s]
  rw [text_level_causal_abstraction_sound enc2 dec2 m2 specStr hRev2 hM2 s]

/-- **Theorem 61 (Boundary-Fusion Counterexample: Key-Value Merge Breaks Fixed Slot Length)**:
    Fusing a 2-token key-value pair `[k, v]` into a single merged token `m` strictly reduces
    length from `2` to `1`, violating fixed-slot index assumptions. -/
theorem boundary_fusion_breaks_fixed_slot_length (k v m : Nat) :
    (applyMerge k v m [k, v]).length = 1 ∧ (applyMerge k v m [k, v]).length ≠ [k, v].length := by
  simp [applyMerge]

end NeruneVerify
