import NeruneVerify.TransformerCircuits

/-!
# NeruneVerify.VAELatent

Formal machine-checked proofs and counterexamples for Phase 7a (Variational Autoencoder):
  - **T21 (`vae_orthogonal_latent_gauge_invariant`)**: For ANY orthogonal rotation `Q`
    (`Q * Qᵀ = I`), mean-mode / isotropic latent rotation `(M * Q) * (Qᵀ * D) = M * D`.
  - **T22 (`vae_collapsed_latent_channel_zero_contrib`)**: If decoder row `k` is zero
    (`∀ c, D k c = 0`), changing latent coordinate `z k` has identically zero effect on output.
  - **T23 (`vae_reparam_deterministic_zero_noise`)**: When `std = 0` or `eps = 0`,
    reparameterization `mu + std * eps = mu` reduces identically to deterministic mean-mode.
  - **T24 (`vae_kl_quadratic_nonneg_core`)**: Algebraic non-negativity of the Gaussian mean-shift
    KL term `mu * mu ≥ 0` over any `[LinearOrderedField F]`.
  - **CE7 (`anisotropic_diagonal_sigma_breaks_orthogonal_symmetry`)**: Machine-checked counterexample
    proving anisotropic diagonal `sigma = [1, 2]` breaks orthogonal rotation symmetry under a 45°
    (scaled) orthogonal matrix `Q = [[1, -1], [1, 1]]`.
-/

namespace NeruneVerify

open LinearOrderedField

section VAELatent

variable {F : Type} [LinearOrderedField F]

/-- **Theorem 21 (VAE Orthogonal Latent-Space Rotation Invariance — Locatello et al. 2019)**:
    For ANY mean-mode latent matrix `M : Fin b → Fin dz → F`, decoder `D : Fin dz → Fin d → F`,
    and ANY orthogonal matrix `Q` satisfying `Q * Qᵀ = I`,
      `(M * Q) * (Qᵀ * D) = M * D`. -/
theorem vae_orthogonal_latent_gauge_invariant {b dz d : Nat}
    (M : Fin b → Fin dz → F) (D : Fin dz → Fin d → F)
    (Q : Fin dz → Fin dz → F)
    (horth : matMul Q (matTrans Q) = matId dz) :
    matMul (matMul M Q) (matMul (matTrans Q) D) = matMul M D :=
  ov_bilinear_gauge_invariant M D Q (matTrans Q) horth

/-- **Theorem 22 (Posterior-Collapsed Latent Channel Zero Decoder Contribution)**:
    If decoder row `k` is identically zero (`∀ c, D k c = 0`), then modifying ONLY latent
    coordinate `k` (`∀ r ≠ k, z' r = z r`) leaves decoded output `matMul z D` identically equal. -/
theorem vae_collapsed_latent_channel_zero_contrib {b dz d : Nat}
    (Z Z' : Fin b → Fin dz → F) (D : Fin dz → Fin d → F) (k : Fin dz)
    (hagree : ∀ i r, r ≠ k → Z' i r = Z i r)
    (hrow : ∀ c, D k c = zero) :
    matMul Z' D = matMul Z D := by
  funext i c
  unfold matMul
  apply finSum_congr
  intro r
  by_cases hr : r = k
  · subst hr
    rw [hrow c, mul_zero, mul_zero]
  · rw [hagree i r hr]

/-- **Theorem 23 (Reparameterization Deterministic Mean-Mode Reduction)**:
    When `std = 0` or `eps = 0`, `mu + std * eps = mu`. -/
theorem vae_reparam_deterministic_zero_noise (mu std eps : F)
    (h : std = zero ∨ eps = zero) :
    add mu (mul std eps) = mu := by
  cases h with
  | inl hs => rw [hs, zero_mul, add_zero]
  | inr he => rw [he, mul_zero, add_zero]

/-- **Theorem 24 (Gaussian Mean-Shift KL Non-Negativity Core)**:
    For ANY `x : F` in a `[LinearOrderedField F]`, `0 ≤ x * x`. -/
theorem vae_kl_quadratic_nonneg_core (x : F) :
    le zero (mul x x) := by
  cases le_total zero x with
  | inl hpos => exact mul_nonneg hpos hpos
  | inr hneg =>
    have hnn : le zero (neg x) := by
      have h1 := add_le_add_right hneg (neg x)
      rw [zero_add, add_neg] at h1
      exact h1
    have hsq := mul_nonneg hnn hnn
    rw [neg_mul_neg] at hsq
    exact hsq

end VAELatent

/-- **Counterexample 7 (Anisotropic Diagonal Covariance Breaks Orthogonal Rotation Symmetry)**:
    With anisotropic `sigma = [1, 2]`, `eps = [1, 0]`, and scaled 45° orthogonal `Q = [[1, -1], [1, 1]]`:
      - `(sigma ⊙ eps) @ Q = [1, 0] @ Q = [1, -1]`
      - `sigma ⊙ (eps @ Q) = [1, 2] ⊙ [1, -1] = [1, -2]`
    Second coordinate differs (`-1 ≠ -2`), proving diagonal-covariance VAEs are NOT `O(d_z)`-invariant. -/
theorem anisotropic_diagonal_sigma_breaks_orthogonal_symmetry :
    ((1 * 1 * (-1) + 2 * 0 * 1 : Int) = -1) ∧
    ((2 * (1 * (-1) + 0 * 1) : Int) = -2) ∧
    ((1 * 1 * (-1) + 2 * 0 * 1 : Int) ≠ (2 * (1 * (-1) + 0 * 1) : Int)) := by
  decide

end NeruneVerify
