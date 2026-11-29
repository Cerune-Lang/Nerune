/-!
# NeruneVerify.OrderedField

Minimal linearly ordered commutative field abstraction with zero Mathlib dependency.
All Nerune semantic-preservation, IBP, deep dead-chain, edit-contract, and smooth-bound
theorems are proved polymorphically over any `[LinearOrderedField F]`, so they hold
universally over both `ℝ` (Mathlib / TorchLean real semantics) and `ℚ`,
strictly distinct from finite-grid differential testing.
-/

namespace NeruneVerify

/-- Linearly ordered commutative field axioms (satisfied by `ℝ` and `ℚ`). -/
class LinearOrderedField (F : Type) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  inv : F → F
  le : F → F → Prop
  decLe : DecidableRel le
  add_comm : ∀ a b, add a b = add b a
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero
  mul_comm : ∀ a b, mul a b = mul b a
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv_cancel : ∀ {a}, a ≠ zero → mul a (inv a) = one
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  le_total : ∀ a b, le a b ∨ le b a
  add_le_add_left : ∀ {a b}, le a b → ∀ c, le (add c a) (add c b)
  mul_nonneg : ∀ {a b}, le zero a → le zero b → le zero (mul a b)

section FieldOps

open LinearOrderedField

variable {F : Type} [LinearOrderedField F]

instance : DecidableRel (le (F := F)) := decLe

def fSub (a b : F) : F := add a (neg b)
def fDiv (a b : F) : F := mul a (inv b)
def fAbs (a : F) : F := if le zero a then a else neg a
def fRelu (x : F) : F := if le zero x then x else zero

theorem add_zero (a : F) : add a zero = a := by
  rw [add_comm, zero_add]

theorem neg_add (a : F) : add (neg a) a = zero := by
  rw [add_comm, add_neg]

theorem mul_one (a : F) : mul a one = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : F) : mul (add a b) c = add (mul a c) (mul b c) := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_cancel {a b c : F} (h : add a b = add a c) : b = c := by
  have h1 : add (neg a) (add a b) = add (neg a) (add a c) := congrArg (add (neg a)) h
  rw [← add_assoc, ← add_assoc, neg_add, zero_add, zero_add] at h1
  exact h1

theorem mul_zero (a : F) : mul a zero = zero := by
  have h : add (mul a zero) (mul a zero) = add (mul a zero) zero := by
    rw [← left_distrib, add_zero, add_zero]
  exact add_left_cancel h

theorem zero_mul (a : F) : mul zero a = zero := by
  rw [mul_comm, mul_zero]

theorem neg_eq_of_add_eq_zero {a b : F} (h : add a b = zero) : b = neg a := by
  apply add_left_cancel (a := a)
  rw [h, add_neg]

theorem neg_zero : neg (zero (F := F)) = zero := by
  symm
  apply neg_eq_of_add_eq_zero
  exact add_zero zero

theorem neg_neg (a : F) : neg (neg a) = a := by
  symm
  apply neg_eq_of_add_eq_zero
  exact neg_add a

theorem mul_neg (a b : F) : mul a (neg b) = neg (mul a b) := by
  apply neg_eq_of_add_eq_zero
  rw [← left_distrib, add_neg, mul_zero]

theorem neg_mul (a b : F) : mul (neg a) b = neg (mul a b) := by
  rw [mul_comm, mul_neg, mul_comm]

theorem neg_mul_neg (a b : F) : mul (neg a) (neg b) = mul a b := by
  rw [neg_mul, mul_neg, neg_neg]

theorem neg_add_distrib (a b : F) : neg (add a b) = add (neg a) (neg b) := by
  symm
  apply neg_eq_of_add_eq_zero
  rw [add_assoc, ← add_assoc b (neg a) (neg b),
      add_comm b (neg a), add_assoc (neg a) b (neg b),
      add_neg, add_zero, add_neg]

theorem sub_self (a : F) : fSub a a = zero := add_neg a

theorem sub_zero (a : F) : fSub a zero = a := by
  unfold fSub
  rw [neg_zero, add_zero]

theorem add_sub_cancel (a b : F) : fSub (add a b) b = a := by
  unfold fSub
  rw [add_assoc, add_neg, add_zero]

theorem add_le_add_right {a b : F} (h : le a b) (c : F) : le (add a c) (add b c) := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left h c

theorem add_le_add {a b c d : F} (h1 : le a b) (h2 : le c d) :
    le (add a c) (add b d) :=
  le_trans (add_le_add_right h1 c) (add_le_add_left h2 b)

theorem neg_le_neg {a b : F} (h : le a b) : le (neg b) (neg a) := by
  have h1 := add_le_add_left h (neg a)
  rw [neg_add] at h1
  have h2 := add_le_add_right h1 (neg b)
  rw [zero_add, add_assoc, add_neg, add_zero] at h2
  exact h2

theorem nonneg_of_neg_nonpos {a : F} (h : le a zero) : le zero (neg a) := by
  have h1 := neg_le_neg h
  rw [neg_zero] at h1
  exact h1

theorem nonpos_of_neg_nonneg {a : F} (h : le zero a) : le (neg a) zero := by
  have h1 := neg_le_neg h
  rw [neg_zero] at h1
  exact h1

theorem sub_nonneg_of_le {a b : F} (h : le a b) : le zero (fSub b a) := by
  have h1 := add_le_add_right h (neg a)
  rw [add_neg] at h1
  exact h1

theorem le_of_sub_nonneg {a b : F} (h : le zero (fSub b a)) : le a b := by
  have h1 := add_le_add_right h a
  rw [zero_add] at h1
  unfold fSub at h1
  rw [add_assoc, neg_add, add_zero] at h1
  exact h1

theorem mul_le_mul_of_nonneg_left {a b c : F} (h : le a b) (hc : le zero c) :
    le (mul c a) (mul c b) := by
  apply le_of_sub_nonneg
  have hsub : le zero (fSub b a) := sub_nonneg_of_le h
  have hmul : le zero (mul c (fSub b a)) := mul_nonneg hc hsub
  unfold fSub at hmul ⊢
  rw [left_distrib, mul_neg] at hmul
  exact hmul

theorem mul_le_mul_of_nonneg_right {a b c : F} (h : le a b) (hc : le zero c) :
    le (mul a c) (mul b c) := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

theorem mul_le_mul_of_nonpos_left {a b c : F} (h : le a b) (hc : le c zero) :
    le (mul c b) (mul c a) := by
  have hnc : le zero (neg c) := nonneg_of_neg_nonpos hc
  have h1 := mul_le_mul_of_nonneg_left h hnc
  rw [neg_mul, neg_mul] at h1
  have h2 := neg_le_neg h1
  rw [neg_neg, neg_neg] at h2
  exact h2

theorem le_of_not_le {a b : F} (h : ¬ le a b) : le b a := by
  rcases le_total a b with hab | hba
  · exact absurd hab h
  · exact hba

theorem inv_mul_cancel {a : F} (ha : a ≠ zero) : mul (inv a) a = one := by
  rw [mul_comm]
  exact mul_inv_cancel ha

/-! ### Core ReLU and absolute-value lemmas -/

theorem abs_nonneg (a : F) : le zero (fAbs a) := by
  unfold fAbs
  split
  · assumption
  · exact nonneg_of_neg_nonpos (le_of_not_le ‹_›)

theorem le_abs_self (a : F) : le a (fAbs a) := by
  unfold fAbs
  split
  · exact le_refl a
  · have hle : le a zero := le_of_not_le ‹_›
    exact le_trans hle (nonneg_of_neg_nonpos hle)

theorem neg_le_abs_self (a : F) : le (neg a) (fAbs a) := by
  unfold fAbs
  split
  · have h0 : le zero a := ‹_›
    exact le_trans (nonpos_of_neg_nonneg h0) h0
  · exact le_refl (neg a)

theorem abs_le_iff {a b : F} : le (fAbs a) b ↔ (le (neg b) a ∧ le a b) := by
  constructor
  · intro h
    constructor
    · have h1 := le_trans (neg_le_abs_self a) h
      have h2 := neg_le_neg h1
      rw [neg_neg] at h2
      exact h2
    · exact le_trans (le_abs_self a) h
  · rintro ⟨hlo, hhi⟩
    unfold fAbs
    split
    · exact hhi
    · have h1 := neg_le_neg hlo
      rw [neg_neg] at h1
      exact h1

theorem abs_neg (a : F) : fAbs (neg a) = fAbs a := by
  apply le_antisymm
  · rw [abs_le_iff]
    constructor
    · have := neg_le_neg (le_abs_self a)
      exact this
    · exact neg_le_abs_self a
  · rw [abs_le_iff]
    constructor
    · have h1 := neg_le_neg (le_abs_self (neg a))
      rw [neg_neg] at h1
      exact h1
    · have h1 := neg_le_abs_self (neg a)
      rw [neg_neg] at h1
      exact h1

theorem abs_mul (a b : F) : fAbs (mul a b) = mul (fAbs a) (fAbs b) := by
  unfold fAbs
  split
  · rename_i hab
    split
    · rename_i ha
      split
      · rfl
      · rename_i hnb
        have hb : le b zero := le_of_not_le hnb
        have hle : le (mul a b) zero := by
          have h1 := mul_nonneg ha (nonneg_of_neg_nonpos hb)
          rw [mul_neg] at h1
          have h2 := neg_le_neg h1
          rw [neg_neg, neg_zero] at h2
          exact h2
        have heq : mul a b = zero := le_antisymm hle hab
        rw [mul_neg, heq, neg_zero]
    · rename_i hna
      have ha : le a zero := le_of_not_le hna
      split
      · rename_i hb
        have hle : le (mul a b) zero := by
          have h1 := mul_nonneg (nonneg_of_neg_nonpos ha) hb
          rw [neg_mul] at h1
          have h2 := neg_le_neg h1
          rw [neg_neg, neg_zero] at h2
          exact h2
        have heq : mul a b = zero := le_antisymm hle hab
        rw [neg_mul, heq, neg_zero]
      · rw [neg_mul_neg]
  · rename_i hnab
    split
    · rename_i ha
      split
      · rename_i hb
        exact absurd (mul_nonneg ha hb) hnab
      · rw [mul_neg]
    · rename_i hna
      have ha : le a zero := le_of_not_le hna
      split
      · rw [neg_mul]
      · rename_i hnb
        have hb : le b zero := le_of_not_le hnb
        have h0 : le zero (mul a b) := by
          rw [← neg_mul_neg]
          exact mul_nonneg (nonneg_of_neg_nonpos ha) (nonneg_of_neg_nonpos hb)
        exact absurd h0 hnab

theorem abs_add_le (a b : F) : le (fAbs (add a b)) (add (fAbs a) (fAbs b)) := by
  rw [abs_le_iff]
  constructor
  · rw [neg_add_distrib]
    have ha : le (neg (fAbs a)) a := by
      have h1 := neg_le_neg (neg_le_abs_self a)
      rw [neg_neg] at h1
      exact h1
    have hb : le (neg (fAbs b)) b := by
      have h1 := neg_le_neg (neg_le_abs_self b)
      rw [neg_neg] at h1
      exact h1
    exact add_le_add ha hb
  · exact add_le_add (le_abs_self a) (le_abs_self b)

theorem relu_nonneg (x : F) : le zero (fRelu x) := by
  unfold fRelu
  split
  · assumption
  · exact le_refl zero

theorem relu_of_nonneg {x : F} (h : le zero x) : fRelu x = x := by
  unfold fRelu
  rw [ite_eq_left h]

theorem relu_of_nonpos {x : F} (h : le x zero) : fRelu x = zero := by
  unfold fRelu
  split
  · rename_i h0
    exact le_antisymm h h0
  · rfl

theorem relu_idempotent (x : F) : fRelu (fRelu x) = fRelu x :=
  relu_of_nonneg (relu_nonneg x)

theorem relu_monotone {x y : F} (h : le x y) : le (fRelu x) (fRelu y) := by
  unfold fRelu
  split
  · rename_i hx
    rw [ite_eq_left (le_trans hx h)]
    exact h
  · split
    · assumption
    · exact le_refl zero

/-- Positive homogeneity of ReLU: for `s ≥ 0`, `ReLU(s * x) = s * ReLU(x)`. -/
theorem relu_pos_homog {s : F} (hs : le zero s) (x : F) :
    fRelu (mul s x) = mul s (fRelu x) := by
  rcases le_total zero x with hx | hx
  · rw [relu_of_nonneg hx, relu_of_nonneg (mul_nonneg hs hx)]
  · rw [relu_of_nonpos hx, mul_zero]
    apply relu_of_nonpos
    have h1 := mul_nonneg hs (nonneg_of_neg_nonpos hx)
    rw [mul_neg] at h1
    have h2 := neg_le_neg h1
    rw [neg_neg, neg_zero] at h2
    exact h2

/-- Exact ReLU affine-pair identity: `ReLU(u) - ReLU(-u) = u` for every `u : F`. -/
theorem relu_sub_relu_neg (u : F) : fSub (fRelu u) (fRelu (neg u)) = u := by
  rcases le_total zero u with hu | hu
  · rw [relu_of_nonneg hu, relu_of_nonpos (nonpos_of_neg_nonneg hu), sub_zero]
  · rw [relu_of_nonpos hu, relu_of_nonneg (nonneg_of_neg_nonpos hu)]
    unfold fSub
    rw [zero_add, neg_neg]

/-- Scaled exact affine-pair identity used by `ir_to_nn.rs`:
    `s * ReLU(u) + (-s) * ReLU(-u) = s * u` for ALL `s, u : F`. -/
theorem scaled_relu_affine_pair (s u : F) :
    add (mul s (fRelu u)) (mul (neg s) (fRelu (neg u))) = mul s u := by
  rw [neg_mul, ← mul_neg, ← left_distrib]
  exact congrArg (mul s) (relu_sub_relu_neg u)

end FieldOps

end NeruneVerify
