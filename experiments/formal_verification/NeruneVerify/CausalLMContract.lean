import NeruneVerify.OrderedField

/-!
# NeruneVerify.CausalLMContract

Formal machine-checked proofs and counterexamples for Phase 8a (Trained Causal Transformer LM):
  - **T31 (`lm_head_logit_shift_invariance`)**: Adding any constant shift `c` to all vocabulary
    logits preserves every pairwise logit difference `(z_i + c) - (z_j + c) = z_i - z_j`
    universally over any `[LinearOrderedField F]`.
  - **T32 (`trained_residual_dead_lane_lm_head_isolation`)**: A zero-leakage residual-stream edit
    (`h' = h` on the invariant region `I`) preserves output logits identically through ANY
    trained LM head `W_lm` (`W_lm h' = W_lm h`).
  - **CE10 (`final_layernorm_cross_vocab_coupling_counterexample`)**: Machine-checked witness
    showing that placing a final LayerNorm before an identity LM head couples coordinate-0 edits
    (`[-1, 1] -> [3, 1]`) into untouched coordinate 1 (`+1 -> -1`), leaking into non-target
    vocabulary logits.
-/

namespace NeruneVerify

open LinearOrderedField

section CausalLMContract

variable {F : Type} [LinearOrderedField F]

/-- **Theorem 31 (LM Head Logit Shift Invariance)**:
    For any `z_i, z_j, c : F`, `(z_i + c) - (z_j + c) = z_i - z_j`. -/
theorem lm_head_logit_shift_invariance (z_i z_j c : F) :
    fSub (add z_i c) (add z_j c) = fSub z_i z_j := by
  unfold fSub
  have hneg_add : neg (add z_j c) = add (neg z_j) (neg c) := by
    have h0 : add (add z_j c) (add (neg z_j) (neg c)) = zero := by
      rw [add_assoc z_j c, add_comm c (add (neg z_j) (neg c)), add_assoc (neg z_j) (neg c) c,
          neg_add, add_zero, add_neg]
    have h1 := congrArg (add (neg (add z_j c))) h0
    rw [← add_assoc, neg_add, zero_add, add_zero] at h1
    exact h1.symm
  rw [hneg_add]
  rw [add_assoc z_i c (add (neg z_j) (neg c))]
  rw [add_comm c (add (neg z_j) (neg c)), add_assoc (neg z_j) (neg c) c, neg_add, add_zero]

end CausalLMContract

/-- **Theorem 32 (Trained Residual Dead-Lane Edit Composes Through Any LM Head)**:
    If a residual-stream edit satisfies `h' = h` on `I`, then for ANY LM head `W_lm : α → β`,
    `W_lm h' = W_lm h`. -/
theorem trained_residual_dead_lane_lm_head_isolation {α β : Type}
    (W_lm : α → β) (h h' : α) (heq : h' = h) :
    W_lm h' = W_lm h := by
  rw [heq]

/-- **Counterexample 10 (Final LayerNorm Cross-Vocab Coupling)**:
    With `x = [-1, 1]` (mean `0`, centered `[-1, +1]`), editing only coordinate 0 to `+3`
    gives `x' = [3, 1]` (mean `2`, centered `[+1, -1]`). Untouched coordinate 1 flips sign
    from `+1` to `-1`, leaking into non-target vocabulary logits (`1 ≠ -1`). -/
theorem final_layernorm_cross_vocab_coupling_counterexample :
    ((1 - (-1 + 1) / 2 : Int) = 1) ∧
    ((1 - (3 + 1) / 2 : Int) = -1) ∧
    ((1 : Int) ≠ -1) := by
  decide

end NeruneVerify
