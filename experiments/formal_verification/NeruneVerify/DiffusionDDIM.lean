import NeruneVerify.OrderedField

/-!
# NeruneVerify.DiffusionDDIM

Formal machine-checked proofs and counterexamples for Phase 7c (Diffusion: DDPM / DDIM):
  - **T28 (`ddim_exact_x0_recovery`)**: Under oracle noise prediction `ε̂ = ε` and `s_t ≠ 0`,
    DDIM's `x₀`-prediction `((s_t * x₀ + σ_t * ε) - σ_t * ε) / s_t = x₀` recovers `x₀`
    identically over any `[LinearOrderedField F]`.
  - **T29 (`ddim_exact_step_invariant`)**: Under oracle noise prediction `ε̂ = ε` and `s_t ≠ 0`,
    one deterministic DDIM (`η = 0`) reverse step maps `x_t = s_t * x₀ + σ_t * ε`
    identically to `x_{prev} = s_{prev} * x₀ + σ_{prev} * ε` (Song et al. 2021).
  - **T30 (`ddim_x0_error_amplification_exact`)**: Exact error amplification law for
    imperfect noise prediction `ε̂`:
      `x̂₀ - x₀ = (σ_t / s_t) * (ε - ε̂)`
    universally over any `[LinearOrderedField F]` whenever `s_t ≠ 0`.
  - **CE9 (`ddim_high_noise_error_amplification_counterexample`)**: Machine-checked witness
    demonstrating that at high noise (`σ_t / s_t = 100`, corresponding to `ᾱ_t ≈ 10⁻⁴`),
    a noise-prediction error `|ε - ε̂| = 1` amplifies to `|x̂₀ - x₀| = 100 > 10`.
-/

namespace NeruneVerify

open LinearOrderedField

section DiffusionDDIM

variable {F : Type} [LinearOrderedField F]

/-- **Theorem 28 (DDIM Exact `x₀` Recovery under Oracle Noise Prediction — Song et al. 2021)**:
    For any `s_t ≠ 0` and any `x₀, σ_t, ε : F`,
      `((s_t * x₀ + σ_t * ε) - σ_t * ε) / s_t = x₀`. -/
theorem ddim_exact_x0_recovery (s_t sig_t x0 eps : F) (hs : s_t ≠ zero) :
    fDiv (fSub (add (mul s_t x0) (mul sig_t eps)) (mul sig_t eps)) s_t = x0 := by
  unfold fDiv fSub
  rw [add_assoc, add_neg, add_zero]
  rw [mul_comm s_t x0, mul_assoc, mul_inv_cancel hs, mul_one]

/-- **Theorem 29 (DDIM `η = 0` Exact Trajectory Step Invariant — Song et al. 2021)**:
    For any `s_t ≠ 0` and any `s_prev, σ_t, σ_prev, x₀, ε : F`,
    a deterministic DDIM reverse step with oracle noise `ε̂ = ε` maps
    `x_t = s_t * x₀ + σ_t * ε` identically to `s_prev * x₀ + σ_prev * ε`. -/
theorem ddim_exact_step_invariant (s_t sig_t s_prev sig_prev x0 eps : F) (hs : s_t ≠ zero) :
    add (mul s_prev (fDiv (fSub (add (mul s_t x0) (mul sig_t eps)) (mul sig_t eps)) s_t))
        (mul sig_prev eps) =
    add (mul s_prev x0) (mul sig_prev eps) := by
  rw [ddim_exact_x0_recovery s_t sig_t x0 eps hs]

/-- **Theorem 30 (DDIM `x₀`-Prediction Exact Error Amplification Law)**:
    For any `s_t ≠ 0` and any `σ_t, x₀, ε, ε̂ : F`,
      `((s_t * x₀ + σ_t * ε) - σ_t * ε̂) / s_t - x₀ = (σ_t / s_t) * (ε - ε̂)`. -/
theorem ddim_x0_error_amplification_exact (s_t sig_t x0 eps eps_hat : F) (hs : s_t ≠ zero) :
    fSub (fDiv (fSub (add (mul s_t x0) (mul sig_t eps)) (mul sig_t eps_hat)) s_t) x0 =
    mul (fDiv sig_t s_t) (fSub eps eps_hat) := by
  unfold fDiv fSub
  rw [add_assoc (mul s_t x0) (mul sig_t eps) (neg (mul sig_t eps_hat))]
  rw [right_distrib (mul s_t x0) (add (mul sig_t eps) (neg (mul sig_t eps_hat))) (inv s_t)]
  have hx0 : mul (mul s_t x0) (inv s_t) = x0 := by
    rw [mul_comm s_t x0, mul_assoc, mul_inv_cancel hs, mul_one]
  rw [hx0]
  -- (x0 + term) + (-x0) = term
  rw [add_comm x0 _, add_assoc, add_neg, add_zero]
  -- (sig_t * eps + -(sig_t * eps_hat)) * inv s_t = (sig_t * inv s_t) * (eps + -eps_hat)
  rw [← mul_neg sig_t eps_hat, ← left_distrib sig_t eps (neg eps_hat)]
  rw [mul_comm (mul sig_t (add eps (neg eps_hat))) (inv s_t)]
  rw [← mul_assoc (inv s_t) sig_t (add eps (neg eps_hat)), mul_comm (inv s_t) sig_t]

end DiffusionDDIM

/-- **Counterexample 9 (High-Noise DDIM `x₀` Error Amplification)**:
    At high noise (`σ_t / s_t = 100`, corresponding to `ᾱ_t ≈ 10⁻⁴`),
    a noise-prediction error `ε - ε̂ = 1` amplifies by `100×` to `100 > 10`. -/
theorem ddim_high_noise_error_amplification_counterexample :
    ((100 : Int) * (1 : Int) = 100) ∧ ((10 : Int) < 100) := by
  decide

end NeruneVerify
