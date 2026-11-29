import NeruneVerify.OrderedField

/-!
# NeruneVerify.GANGame

Formal machine-checked proofs and counterexamples for Phase 7b (Generative Adversarial Networks):
  - **T25 (`gan_equilibrium_discriminator_half`)**: At Goodfellow et al. (2014) equilibrium
    `p_g = p_data = p ≠ 0`, `p / (p + p) = 1 / 2` over any `[LinearOrderedField F]`.
  - **T26 (`gan_generator_dead_lane_preserves_discriminator`)**: Composition invariance —
    if a Generator edit satisfies `G'(z) = G(z)`, then for ANY Discriminator `D`, `D(G'(z)) = D(G(z))`.
  - **T27 (`dirac_gan_simultaneous_gda_radius_expansion`)**: Universal proof of Mescheder et al.
    (2018) Dirac-GAN simultaneous GDA instability:
      `(θ - ηψ)² + (ψ + ηθ)² = (1 + η²)(θ² + ψ²)`
    over any `[LinearOrderedField F]`.
  - **CE8 (`dirac_gan_divergence_counterexample`)**: Machine-checked counterexample proving
    strict radius expansion (`r₁² = 2 > 1 = r₀²`) at `θ = 1, ψ = 0, η = 1`.
-/

namespace NeruneVerify

open LinearOrderedField

section GANGame

variable {F : Type} [LinearOrderedField F]

/-- **Theorem 25 (GAN Equilibrium Discriminator `D* = 1/2` — Goodfellow et al. 2014)**:
    For any `p : F` with `p + p ≠ 0` and `1 + 1 ≠ 0`, `p / (p + p) = 1 / (1 + 1)`. -/
theorem gan_equilibrium_discriminator_half (p : F) (hp : p ≠ zero)
    (htwo : add (one : F) one ≠ zero) :
    fDiv p (add p p) = fDiv one (add one one) := by
  have hpp : add p p = mul p (add one one) := by
    rw [left_distrib, mul_one]
  have hpp_ne : add p p ≠ zero := by
    rw [hpp]
    intro hzero
    have h1 := congrArg (mul (inv p)) hzero
    rw [mul_zero, ← mul_assoc, inv_mul_cancel hp, one_mul] at h1
    exact htwo h1
  unfold fDiv
  rw [one_mul]
  have hcheck : mul (mul p (inv (add p p))) (add p p) = mul (inv (add one one)) (add p p) := by
    rw [mul_assoc, inv_mul_cancel hpp_ne, mul_one]
    rw [hpp, mul_comm p (add one one), ← mul_assoc, inv_mul_cancel htwo, one_mul]
  have hcancel := congrArg (fun t => mul t (inv (add p p))) hcheck
  rw [mul_assoc (mul p _), mul_inv_cancel hpp_ne, mul_one,
      mul_assoc (inv _), mul_inv_cancel hpp_ne, mul_one] at hcancel
  exact hcancel

/-- **Theorem 27 (Dirac-GAN Simultaneous GDA Exact Radius Expansion — Mescheder et al. 2018)**:
    For ANY `θ, ψ, η : F`, simultaneous gradient descent-ascent on `V(θ, ψ) = θψ`
    (`θ' = θ - ηψ`, `ψ' = ψ + ηθ`) satisfies:
      `θ'² + ψ'² = (1 + η²)(θ² + ψ²)`. -/
theorem dirac_gan_simultaneous_gda_radius_expansion (th ps eta : F) :
    add (mul (fSub th (mul eta ps)) (fSub th (mul eta ps)))
        (mul (add ps (mul eta th)) (add ps (mul eta th))) =
    mul (add one (mul eta eta)) (add (mul th th) (mul ps ps)) := by
  unfold fSub
  -- Expand (th + -(eta*ps))^2 = th^2 + (-(th*(eta*ps)) + (-(eta*ps)*th + (eta*ps)^2))
  have h1 : mul (add th (neg (mul eta ps))) (add th (neg (mul eta ps))) =
            add (add (mul th th) (mul (mul eta ps) (mul eta ps)))
                (neg (add (mul th (mul eta ps)) (mul th (mul eta ps)))) := by
    rw [left_distrib, right_distrib, right_distrib, mul_neg, neg_mul, neg_mul_neg]
    have hcomm : mul (mul eta ps) th = mul th (mul eta ps) := mul_comm _ _
    rw [hcomm]
    -- Rearrange ((th^2 + -(c)) + (-(c) + e^2)) = (th^2 + e^2) + -(c + c)
    have hneg_add : add (neg (mul th (mul eta ps))) (neg (mul th (mul eta ps))) =
                    neg (add (mul th (mul eta ps)) (mul th (mul eta ps))) := by
      have h0 : add (add (mul th (mul eta ps)) (mul th (mul eta ps)))
                    (add (neg (mul th (mul eta ps))) (neg (mul th (mul eta ps)))) = zero := by
        rw [add_assoc, ← add_assoc (mul th (mul eta ps)) (neg (mul th (mul eta ps))),
            add_neg, zero_add, add_neg]
      have huniq := congrArg (add (neg (add (mul th (mul eta ps)) (mul th (mul eta ps))))) h0
      rw [← add_assoc, neg_add, zero_add, add_zero] at huniq
      exact huniq
    rw [add_assoc (mul th th), ← add_assoc (neg (mul th (mul eta ps))) (neg (mul th (mul eta ps))),
        hneg_add, add_comm (neg _) (mul (mul eta ps) (mul eta ps)), ← add_assoc]
  have h2 : mul (add ps (mul eta th)) (add ps (mul eta th)) =
            add (add (mul ps ps) (mul (mul eta th) (mul eta th)))
                (add (mul th (mul eta ps)) (mul th (mul eta ps))) := by
    rw [left_distrib, right_distrib, right_distrib]
    have hc1 : mul ps (mul eta th) = mul th (mul eta ps) := by
      rw [mul_comm eta th, ← mul_assoc, mul_comm ps th, mul_assoc, mul_comm ps eta]
    have hc2 : mul (mul eta th) ps = mul th (mul eta ps) := by
      rw [mul_comm (mul eta th) ps]; exact hc1
    rw [hc1, hc2]
    rw [add_assoc (mul ps ps), ← add_assoc (mul th (mul eta ps)) (mul th (mul eta ps)),
        add_comm (add (mul th (mul eta ps)) (mul th (mul eta ps))) (mul (mul eta th) (mul eta th)),
        ← add_assoc]
  rw [h1, h2]
  -- Cross terms -(c+c) and +(c+c) cancel!
  have hcancel : ∀ a b c : F, add (add a (neg c)) (add b c) = add a b := by
    intro a b c
    rw [add_assoc a (neg c), add_comm (neg c) (add b c), add_assoc b c (neg c), add_neg, add_zero]
  rw [hcancel]
  -- Simplify (th^2 + (eta*ps)^2) + (ps^2 + (eta*th)^2) = (1 + eta^2)*(th^2 + ps^2)
  have he1 : mul (mul eta ps) (mul eta ps) = mul (mul eta eta) (mul ps ps) := by
    rw [mul_assoc, ← mul_assoc ps eta ps, mul_comm ps eta, mul_assoc eta ps ps, ← mul_assoc]
  have he2 : mul (mul eta th) (mul eta th) = mul (mul eta eta) (mul th th) := by
    rw [mul_assoc, ← mul_assoc th eta th, mul_comm th eta, mul_assoc eta th th, ← mul_assoc]
  rw [he1, he2]
  rw [right_distrib, one_mul, left_distrib (mul eta eta)]
  rw [add_assoc (mul th th), add_comm (mul (mul eta eta) (mul ps ps)) (add (mul ps ps) _),
      add_assoc (mul ps ps), ← add_assoc (mul th th)]

end GANGame

/-- **Theorem 26 (Generator Edit Invariance Composes Through Any Discriminator)**:
    For ANY Generator outputs `g, g'` and ANY Discriminator `D : α → β`,
    `g' = g → D g' = D g`. -/
theorem gan_generator_dead_lane_preserves_discriminator {α β : Type}
    (D : α → β) (g g' : α) (h : g' = g) :
    D g' = D g := by
  rw [h]

/-- **Counterexample 8 (Dirac-GAN Simultaneous GDA Strictly Expands Radius)**:
    At `θ₀ = 1, ψ₀ = 0, η = 1`: `θ₁ = 1, ψ₁ = 1`, so `r₁² = 2 > 1 = r₀²`. -/
theorem dirac_gan_divergence_counterexample :
    ((1 - 1 * 0 : Int) * (1 - 1 * 0) + (0 + 1 * 1) * (0 + 1 * 1) = 2) ∧
    ((1 * 1 + 0 * 0 : Int) = 1) ∧
    ((1 : Int) < 2) := by
  decide

end NeruneVerify
