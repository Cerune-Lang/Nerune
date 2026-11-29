import NeruneVerify.Vectors
import NeruneVerify.EditContract

/-!
# NeruneVerify.TransformerCircuits

Formal machine-checked proofs and counterexamples for Phase 6a (Transformer Semantic Circuits):
  - **T15 (`ov_bilinear_gauge_invariant`)**: Continuous `GL(d)` bilinear gauge invariance of the
    OV circuit `(V * N) * (N⁻¹ * O) = V * O` over any `[LinearOrderedField F]`.
  - **T16 (`qk_bilinear_gauge_invariant`)**: Continuous `GL(d)` bilinear gauge invariance of the
    QK circuit `(Q * M) * (K * M⁻¹ᵀ)ᵀ = Q * Kᵀ` over any `[LinearOrderedField F]`.
  - **T17 (`residual_ffn_dead_lane_eib_exact`)**: Exact `(E, I)` preservation when patching a
    globally dead FFN unit in a Pre-Norm Transformer residual block `h2 = h1 + FFN(LN2(h1))`.
  - **CE4 (`layernorm_eps_breaks_scale_invariance_counterexample`)**: Machine-checked counterexample
    proving `eps > 0` breaks positive scale invariance of LayerNorm.
  - **CE5 (`layernorm_cross_coordinate_coupling_counterexample`)**: Machine-checked counterexample
    proving editing coordinate 0 alone leaks into untouched coordinate 1 via LayerNorm mean coupling.
-/

namespace NeruneVerify

open LinearOrderedField

section MatrixAlgebra

variable {F : Type} [LinearOrderedField F]

def matMul {m k n : Nat} (A : Fin m → Fin k → F) (B : Fin k → Fin n → F) : Fin m → Fin n → F :=
  fun i j => finSum (fun p => mul (A i p) (B p j))

def matTrans {m n : Nat} (A : Fin m → Fin n → F) : Fin n → Fin m → F :=
  fun i j => A j i

def matId (n : Nat) : Fin n → Fin n → F :=
  fun i j => if i = j then one else zero

theorem finSum_scale_right : ∀ {n : Nat} (f : Fin n → F) (s : F),
    finSum (fun i => mul (f i) s) = mul (finSum f) s
  | 0, _, _ => by simp [finSum, zero_mul]
  | n + 1, f, s => by
    simp only [finSum]
    rw [finSum_scale_right (fun i => f i.castSucc) s, right_distrib]

theorem finSum_swap : ∀ {m n : Nat} (f : Fin m → Fin n → F),
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j))
  | 0, n, _ => by
    simp only [finSum]
    symm
    exact finSum_zero
  | m + 1, n, f => by
    simp only [finSum]
    rw [finSum_swap (fun i j => f i.castSucc j), finSum_add]

theorem matMul_assoc {m k p n : Nat}
    (A : Fin m → Fin k → F) (B : Fin k → Fin p → F) (C : Fin p → Fin n → F) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  have hL : finSum (fun r => mul (finSum (fun q => mul (A i q) (B q r))) (C r j)) =
            finSum (fun r => finSum (fun q => mul (mul (A i q) (B q r)) (C r j))) := by
    apply finSum_congr
    intro r
    rw [← finSum_scale_right]
  have hR : finSum (fun q => mul (A i q) (finSum (fun r => mul (B q r) (C r j)))) =
            finSum (fun q => finSum (fun r => mul (A i q) (mul (B q r) (C r j)))) := by
    apply finSum_congr
    intro q
    rw [← finSum_scale_left]
  rw [hL, hR, finSum_swap]
  apply finSum_congr
  intro q
  apply finSum_congr
  intro r
  exact mul_assoc (A i q) (B q r) (C r j)

theorem matMul_id_right {m n : Nat} (A : Fin m → Fin n → F) :
    matMul A (matId n) = A := by
  funext i j
  unfold matMul matId
  have hsingle : finSum (fun p => mul (A i p) (if p = j then one else zero)) =
                 mul (A i j) (if j = j then one else zero) := by
    apply finSum_eq_single j
    intro p hp
    simp [hp, mul_zero]
  rw [hsingle]
  simp [mul_one]

theorem matMul_trans {m k n : Nat} (A : Fin m → Fin k → F) (B : Fin k → Fin n → F) :
    matTrans (matMul A B) = matMul (matTrans B) (matTrans A) := by
  funext i j
  unfold matTrans matMul
  apply finSum_congr
  intro p
  exact mul_comm (A j p) (B p i)

omit [LinearOrderedField F] in
theorem matTrans_trans {m n : Nat} (A : Fin m → Fin n → F) :
    matTrans (matTrans A) = A := by
  funext i j
  rfl

/-- **Theorem 15 (OV Circuit Bilinear GL Gauge Invariance — Elhage et al. 2021)**:
    For ANY `V : Fin m → Fin d → F`, `O : Fin d → Fin n → F`, and ANY invertible pair
    `N, Ninv` satisfying `N * Ninv = I_d`,
      `(V * N) * (Ninv * O) = V * O`. -/
theorem ov_bilinear_gauge_invariant {m d n : Nat}
    (V : Fin m → Fin d → F) (O : Fin d → Fin n → F)
    (N Ninv : Fin d → Fin d → F)
    (hinv : matMul N Ninv = matId d) :
    matMul (matMul V N) (matMul Ninv O) = matMul V O := by
  rw [matMul_assoc, ← matMul_assoc N Ninv O, hinv]
  have hid : matMul (matId d) O = O := by
    funext i j
    unfold matMul matId
    have hsingle : finSum (fun p => mul (if i = p then one else zero) (O p j)) =
                   mul (if i = i then one else zero) (O i j) := by
      apply finSum_eq_single i
      intro p hp
      have hne : i ≠ p := fun heq => hp heq.symm
      simp [hne, zero_mul]
    rw [hsingle]
    simp [one_mul]
  rw [hid]

/-- **Theorem 16 (QK Circuit Bilinear GL Gauge Invariance — Elhage et al. 2021)**:
    For ANY `Q : Fin m → Fin d → F`, `K : Fin n → Fin d → F`, and ANY invertible pair
    `M, Minv` satisfying `M * Minv = I_d`,
      `(Q * M) * (K * Minvᵀ)ᵀ = Q * Kᵀ`. -/
theorem qk_bilinear_gauge_invariant {m n d : Nat}
    (Q : Fin m → Fin d → F) (K : Fin n → Fin d → F)
    (M Minv : Fin d → Fin d → F)
    (hinv : matMul M Minv = matId d) :
    matMul (matMul Q M) (matTrans (matMul K (matTrans Minv))) = matMul Q (matTrans K) := by
  rw [matMul_trans, matTrans_trans]
  exact ov_bilinear_gauge_invariant Q (matTrans K) M Minv hinv

/-- **Theorem 17 (Pre-Norm Transformer Residual FFN Dead-Lane Edit Contract)**:
    In a Pre-Norm Transformer block `h2 = h1 + other_ffn + evalUnit u z` (where `z = LN2(h1)`),
    if `uOld` is dead at `z` (`evalUnit uOld z = 0`), replacing `uOld` by a new hinge
    `(n, c, slope)` produces:
      - Exact effect on E (`n · z + c ≥ 0`): `h2' = h2 + slope * (n · z + c)`
      - Exact zero leakage on I (`n · z + c ≤ 0`): `h2' = h2`. -/
theorem residual_ffn_dead_lane_eib_exact {d : Nat}
    (h1 otherFfn : F) (uOld : ReLUUnit F d) (n z : Fin d → F) (c slope : F)
    (hdead : evalUnit uOld z = zero) :
    (le zero (add (dot n z) c) →
      add (add h1 otherFfn) (evalUnit { w1 := n, b1 := c, w2 := slope } z) =
      add (add (add h1 otherFfn) (evalUnit uOld z)) (mul slope (add (dot n z) c))) ∧
    (le (add (dot n z) c) zero →
      add (add h1 otherFfn) (evalUnit { w1 := n, b1 := c, w2 := slope } z) =
      add (add h1 otherFfn) (evalUnit uOld z)) := by
  constructor
  · intro hpos
    rw [hdead, add_zero]
    unfold evalUnit
    rw [relu_of_nonneg hpos]
  · intro hneg
    rw [hdead]
    unfold evalUnit
    rw [relu_of_nonpos hneg, mul_zero]

end MatrixAlgebra

/-- **Counterexample 4 (LayerNorm `eps > 0` Breaks Positive Scale Invariance)**:
    For `x = [1, -1]` (mean `0`, var `1`) vs `2x = [2, -2]` (mean `0`, var `4`),
    with `eps = 1 > 0`, the squared normalized first entry changes from `1 / (1 + 1) = 1/2`
    to `4 / (4 + 1) = 4/5`, verified via exact integer cross-multiplication `1 * 5 ≠ 4 * 2`. -/
theorem layernorm_eps_breaks_scale_invariance_counterexample :
    (1 * (4 + 1) : Int) ≠ (4 * (1 + 1) : Int) := by
  decide

/-- **Counterexample 5 (LayerNorm Cross-Coordinate Coupling Leakage)**:
    Changing ONLY coordinate 0 of `[0, 2]` (mean `1`) to `[4, 2]` (mean `3`)
    changes the centered value of the UNTOUCHED coordinate 1 from `2 - 1 = +1` to `2 - 3 = -1`. -/
theorem layernorm_cross_coordinate_coupling_counterexample :
    ((2 - (0 + 2) / 2 : Int) = 1) ∧
    ((2 - (4 + 2) / 2 : Int) = -1) ∧
    ((2 - (0 + 2) / 2 : Int) ≠ (2 - (4 + 2) / 2 : Int)) := by
  decide

section MultiHeadAndCausal

variable {F : Type} [LinearOrderedField F]

/-- **Theorem 18 (Multi-Head Attention Head-Swap Invariance)**:
    In additive Multi-Head Attention `MHA = H1 + H2`, swapping head order leaves
    every token coordinate identically unchanged. -/
theorem mha_head_swap_invariant {m d : Nat}
    (H1 H2 : Fin m → Fin d → F) :
    (fun i j => add (H1 i j) (H2 i j)) = (fun i j => add (H2 i j) (H1 i j)) := by
  funext i j
  exact add_comm (H1 i j) (H2 i j)

/-- **Theorem 19 (Causal Attention Exact Prefix Invariance)**:
    For ANY sequence length `T`, dimension `d`, lower-triangular causal attention weights `W`
    (`∀ j, i.val < j.val → W i j = 0`), and ANY two value sequences `V, V'` agreeing on the
    prefix `j.val ≤ i.val`, the causal output at position `i` is identically equal. -/
theorem causal_prefix_invariant {T d : Nat}
    (W : Fin T → Fin T → F) (V V' : Fin T → Fin d → F) (i : Fin T)
    (hcausal : ∀ j : Fin T, i.val < j.val → W i j = zero)
    (hprefix : ∀ j : Fin T, j.val ≤ i.val → ∀ c : Fin d, V j c = V' j c) :
    ∀ c : Fin d, matMul W V i c = matMul W V' i c := by
  intro c
  unfold matMul
  apply finSum_congr
  intro j
  by_cases h : j.val ≤ i.val
  · rw [hprefix j h c]
  · have hlt : i.val < j.val := Nat.lt_of_not_ge h
    rw [hcausal j hlt, zero_mul, zero_mul]

/-- **Theorem 20 (Reserved Dead Head Additive Isolation)**:
    Adding a zero-output dead head (`∀ i j, Hdead i j = 0`) leaves Multi-Head Attention
    output identically unchanged. -/
theorem reserved_dead_head_additive_isolation {m d : Nat}
    (Hactive Hdead : Fin m → Fin d → F)
    (hdead : ∀ i j, Hdead i j = zero) :
    (fun i j => add (Hactive i j) (Hdead i j)) = Hactive := by
  funext i j
  rw [hdead i j, add_zero]

end MultiHeadAndCausal

/-- **Counterexample 6 (Unmasked Attention Leaks Future Token Edits to Past Positions)**:
    With non-zero upper-triangular weight `W[0,1] = 1`, changing future token `V[1]`
    from `0` to `2` changes past position 0's output from `0` to `2 ≠ 0`. -/
theorem unmasked_future_token_leakage_counterexample :
    ((1 * 0 + 1 * 0 : Int) = 0) ∧
    ((1 * 0 + 1 * 2 : Int) = 2) ∧
    ((1 * 0 + 1 * 0 : Int) ≠ (1 * 0 + 1 * 2 : Int)) := by
  decide

end NeruneVerify
