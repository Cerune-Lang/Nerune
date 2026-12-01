/-!
# NeruneVerify.TextCausalExtraction

Formal machine-checked proofs for Phase 11e (Natural-Language Level Semantic Extraction):
  - **T56 (`correlation_probe_does_not_imply_causal_iia`)**: Constructs an explicit witness
    showing that a 100%-accurate correlational linear probe (`∀ x, probe (h x) = target x`)
    does NOT imply causal interchange soundness (`intervene h_base h_src = target_src`).
    Formally separates correlational representation discovery from causal algorithm certification.
  - **T57 (`text_level_causal_abstraction_sound`)**: Composes reversible tokenization
    (`decode (encode s) = some s`) with token-level causal abstraction
    (`model (encode s) = encode (spec s)`) to prove exact string-level semantic equivalence:
    `∀ s, decode (model (encode s)) = some (spec s)`.
-/

namespace NeruneVerify

/-- **Theorem 56 (Correlational Probing Does Not Imply Causal Interchange Soundness)**:
    There exists an input space (`Bool`), hidden representation (`h : Bool → Bool`),
    100%-accurate correlational probe (`probe : Bool → Bool`), and readout (`readout : Bool → Bool → Bool`)
    such that:
      1. `∀ x, probe (h x) = x` (100% correlational probe accuracy),
      2. `∀ x, readout x (h x) = x` (100% behavioral accuracy on unedited inputs), YET
      3. `readout false (h true) ≠ true` (causal interchange intervention fails!). -/
theorem correlation_probe_does_not_imply_causal_iia :
    ∃ (h probe : Bool → Bool) (readout : Bool → Bool → Bool),
      (∀ x, probe (h x) = x) ∧
      (∀ x, readout x (h x) = x) ∧
      (readout false (h true) ≠ true) := by
  refine ⟨id, id, (fun x _ => x), ?_, ?_, ?_⟩
  · intro x; rfl
  · intro x; rfl
  · decide

/-- **Theorem 57 (Text-Level Causal Abstraction Composition with Reversible Tokenizer)**:
    For any text space `Str`, token-sequence space `TokSeq`, reversible `(encode, decode)` pair
    satisfying `∀ s, decode (encode s) = some s`, token-level model `model : TokSeq → TokSeq`,
    and high-level string specification `spec : Str → Str`:
    if `∀ s, model (encode s) = encode (spec s)`, then
    `∀ s, decode (model (encode s)) = some (spec s)`. -/
theorem text_level_causal_abstraction_sound {Str TokSeq : Type}
    (encode : Str → TokSeq) (decode : TokSeq → Option Str)
    (model : TokSeq → TokSeq) (spec : Str → Str)
    (hRev : ∀ s, decode (encode s) = some s)
    (hTokSound : ∀ s, model (encode s) = encode (spec s)) :
    ∀ s, decode (model (encode s)) = some (spec s) := by
  intro s
  rw [hTokSound s, hRev (spec s)]

end NeruneVerify
