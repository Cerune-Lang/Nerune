import NeruneVerify.OrderedField
import NeruneVerify.Vectors

/-!
# NeruneVerify.FoundationalBounds

Minimal Lean 4 (`v4.36.0`, zero Mathlib, zero `sorryAx`) formalization of the algebraic core
and counterexamples validated empirically in Nerune Pillars 1–3:

- **Pillar 1 (Two-Stage Constrained Subspace Bound & Unconstrained Geometric Mean Counterexample)**:
  - `two_stage_diagonal_disturbance_bound`: Stage-1 activation variance bound + Stage-2 reader
    sensitivity bound imply a bilinear disturbance bound.
  - `unconstrained_geom_mean_outlier_counterexample`: Exact integer counterexample showing why
    minimizing `σ * g` without a hard `σ` constraint can select an extreme activation outlier
    when `g` is tiny (matching the GPT-2 Small `k >= 4` empirical counterexample).
- **Pillar 2 (Norm-Jacobian Radial Nullity, Homogeneous Gate Scale Invariance & Additive-Bias Counterexample)**:
  - `homogeneous_gate_nonpos_scale_invariant`: Zero-bias gates `w · x ≤ 0` cannot be flipped
    positive by any positive norm spike `κ ≥ 0`.
  - `rmsnorm_jacobian_radial_null`: The exact radial projection `dh - ((h·dh)/(h·h)) h`
    annihilates `dh = h` identically when `h·h ≠ 0`.
  - `additive_bias_norm_spike_counterexample`: Exact integer counterexample (scaled by 100)
    showing raw cosine `0.83 < 0.95` still breaches an additive bias `τ = 0.95` under a `3x`
    BOS/sink norm spike (`3 * 83 - 95 = +154 > 0`, matching SmolLM2-135M).
- **Pillar 3 (Bus-Latch Noise Amplification & Zero-Rail Sink Bound)**:
  - `bus_latch_linear_value_leak_exact`: Convex causal attention over uniform background peak
    `s_off` with linear value gain `α_latch / s_on` leaks exact `(α_latch / s_on) * s_off`.
  - `bus_latch_zero_rail_sink_bound`: Routing mass `p_sink` to a zero-value sink rail scales
    the upper bound on leaked bus signal by `(1 - p_sink)`, vanishing at `p_sink = 1`.

Scope notice: These theorems certify algebraic consequences over any `[LinearOrderedField F]`
and concrete integers; they do not claim IEEE-754 rounding or empirical LLM accuracy proofs.
-/

namespace NeruneVerify

open LinearOrderedField

section FoundationalTheory

variable {F : Type} [LinearOrderedField F]

/-! ### Pillar 1: Two-Stage Constrained Disturbance Bound & Geometric-Mean Outlier Counterexample -/

/-- Stage-1 activation bound (`0 ≤ σ_i ≤ ε_σ`) and Stage-2 reader bound (`0 ≤ g_i ≤ ε_g`)
    jointly bound the bilinear disturbance `∑_i σ_i * g_i ≤ ∑_i ε_σ * ε_g`. -/
theorem two_stage_diagonal_disturbance_bound {k : Nat}
    (sigma gram : Fin k → F) (eps_sigma eps_g : F)
    (h_sig_nn : ∀ i, le zero (sigma i))
    (h_sig_le : ∀ i, le (sigma i) eps_sigma)
    (h_g_nn : ∀ i, le zero (gram i))
    (h_g_le : ∀ i, le (gram i) eps_g) :
    le (finSum (fun i => mul (sigma i) (gram i)))
       (finSum (fun _ : Fin k => mul eps_sigma eps_g)) := by
  apply finSum_le_finSum
  intro i
  have h1 : le (mul (sigma i) (gram i)) (mul eps_sigma (gram i)) :=
    mul_le_mul_of_nonneg_right (h_sig_le i) (h_g_nn i)
  have h_es_nn : le zero eps_sigma := le_trans (h_sig_nn i) (h_sig_le i)
  have h2 : le (mul eps_sigma (gram i)) (mul eps_sigma eps_g) :=
    mul_le_mul_of_nonneg_left (h_g_le i) h_es_nn
  exact le_trans h1 h2

/-- Concrete counterexample (Pillar 1, GPT-2 Small `k >= 4` mechanism):
    An outlier axis `(σ_out = 1000000, g_out = 1)` has strictly smaller squared geometric mean
    `σ_out * g_out = 1000000 < 2000000 = σ_safe * g_safe` than a safe non-outlier axis
    `(σ_safe = 10, g_safe = 200000)`, despite carrying `100000x` larger activation energy. -/
theorem unconstrained_geom_mean_outlier_counterexample :
    ((1000000 : Int) * 1 < (10 : Int) * 200000) ∧
    ((1000000 : Int) = 100000 * 10) := by
  decide

/-! ### Pillar 2: Homogeneous Gate Scale Invariance, RMSNorm Radial Nullity & Bias-Spike Counterexample -/

/-- Dot product scales linearly in its second argument. -/
private theorem fb_dot_scale_right {d : Nat} (w x : Fin d → F) (c : F) :
    dot w (fun i => mul c (x i)) = mul c (dot w x) := by
  unfold dot
  have hfun : (fun i => mul (w i) (mul c (x i))) = (fun i => mul c (mul (w i) (x i))) := by
    funext i
    rw [← mul_assoc, mul_comm (w i) c, mul_assoc]
  rw [hfun]
  exact finSum_scale_left c (fun i => mul (w i) (x i))

/-- **Homogeneous Gate Scale Invariance**:
    If a zero-bias gate satisfies `w · x ≤ 0`, then for ANY non-negative norm spike `κ ≥ 0`,
    `w · (κ x) ≤ 0` still holds (sign cannot flip positive under norm inflation). -/
theorem homogeneous_gate_nonpos_scale_invariant {d : Nat}
    (w x : Fin d → F) (kappa : F)
    (h_neg : le (dot w x) zero)
    (h_k : le zero kappa) :
    le (dot w (fun i => mul kappa (x i))) zero := by
  rw [fb_dot_scale_right]
  have h1 : le (mul kappa (dot w x)) (mul kappa zero) :=
    mul_le_mul_of_nonneg_left h_neg h_k
  rw [mul_zero] at h1
  exact h1

/-- Exact RMSNorm radial tangent projection `J_radial(h, dh) = dh - ((h·dh)/(h·h)) · h` (`ε = 0`). -/
def rmsRadialTangent {d : Nat} (h dh : Fin d → F) : Fin d → F :=
  let coeff := fDiv (dot h dh) (dot h h)
  fun i => fSub (dh i) (mul coeff (h i))

/-- **RMSNorm Jacobian Radial Nullity**:
    A purely radial perturbation `dh = h` lies identically in the nullspace of the RMSNorm
    tangent projection whenever `h · h ≠ 0`. -/
theorem rmsnorm_jacobian_radial_null {d : Nat} (h : Fin d → F)
    (h_nz : dot h h ≠ zero) :
    ∀ i : Fin d, rmsRadialTangent h h i = zero := by
  intro i
  unfold rmsRadialTangent fDiv
  rw [mul_inv_cancel h_nz, one_mul, sub_self]

/-- **Additive-Bias Norm-Spike Counterexample** (Pillar 2b, SmolLM2-135M mechanism, scaled ×100):
    Even when raw cosine `c_t = 83 < 95 = τ` is strictly below threshold, a `3x` BOS/sink
    norm spike (`κ = 3`) yields `κ * c_t - τ = 3 * 83 - 95 = +154 > 0`, breaching the gate. -/
theorem additive_bias_norm_spike_counterexample :
    ((83 : Int) < 95) ∧ (3 * (83 : Int) - 95 = 154) ∧ (0 < 3 * (83 : Int) - 95) := by
  decide

/-! ### Pillar 3: Bus-Latch Noise Amplification & Zero-Rail Sink Attenuation -/

/-- Linear-value attention readout scaled by bus gain `g = α_latch / s_on`. -/
def linearBusReadout {T : Nat} (p v : Fin T → F) (alpha_latch s_on : F) : F :=
  mul (fDiv alpha_latch s_on) (finSum (fun s => mul (p s) (v s)))

/-- **Bus-Latch Linear-Value Leakage Identity**:
    When a softmax attention head (`∑ p_s = 1`) reads a uniform/concentrated background value
    `v_s = s_off`, its linear readout equals `(α_latch / s_on) * s_off` identically. -/
theorem bus_latch_linear_value_leak_exact {T : Nat}
    (p : Fin T → F) (s_off alpha_latch s_on : F)
    (h_prob : finSum p = one) :
    linearBusReadout p (fun _ => s_off) alpha_latch s_on =
      mul (fDiv alpha_latch s_on) s_off := by
  unfold linearBusReadout
  have hfun : (fun s => mul (p s) s_off) = (fun s => mul s_off (p s)) := by
    funext s
    exact mul_comm (p s) s_off
  rw [hfun, finSum_scale_left, h_prob, mul_one]

/-- **Zero-Rail Attention Sink Attenuation Bound**:
    If a dedicated sink position carries weight `p_sink` with `v_sink = 0`, and the remaining
    non-sink tokens have non-negative weights summing to `1 - p_sink` with `v_s ≤ s_off`,
    then the leaked bus readout is bounded by `(α_latch / s_on) * ((1 - p_sink) * s_off)`. -/
theorem bus_latch_zero_rail_sink_bound {T : Nat}
    (p_rest v_rest : Fin T → F) (p_sink s_off gain : F)
    (h_gain_nn : le zero gain)
    (h_p_nn : ∀ s, le zero (p_rest s))
    (h_v_le : ∀ s, le (v_rest s) s_off)
    (h_mass : finSum p_rest = fSub one p_sink) :
    le (mul gain (add (mul p_sink zero) (finSum (fun s => mul (p_rest s) (v_rest s)))))
       (mul gain (mul (fSub one p_sink) s_off)) := by
  rw [mul_zero, zero_add]
  apply mul_le_mul_of_nonneg_left _ h_gain_nn
  have hsum : le (finSum (fun s => mul (p_rest s) (v_rest s)))
                 (finSum (fun s => mul s_off (p_rest s))) := by
    apply finSum_le_finSum
    intro s
    rw [mul_comm s_off (p_rest s)]
    exact mul_le_mul_of_nonneg_left (h_v_le s) (h_p_nn s)
  rw [finSum_scale_left, h_mass, mul_comm s_off (fSub one p_sink)] at hsum
  exact hsum

end FoundationalTheory

end NeruneVerify
