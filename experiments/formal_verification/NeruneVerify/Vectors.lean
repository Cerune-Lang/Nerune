import NeruneVerify.OrderedField

/-!
# NeruneVerify.Vectors

Finite-dimensional vectors, row-major dot products, L1 norms, symmetric hypercubes `[-R, R]^d`,
and general axis-aligned boxes `[lo, hi]` over any `[LinearOrderedField F]`.
All inequalities are proved universally over all points in the domain (never finite grids).
-/

namespace NeruneVerify

open LinearOrderedField

section VectorOps

variable {F : Type} [LinearOrderedField F]

/-- Deterministic left-fold sum over `Fin n`, matching Quantelia/Nerune loop order. -/
def finSum : {n : Nat} → (Fin n → F) → F
  | 0, _ => zero
  | _ + 1, f => add (finSum (fun i => f i.castSucc)) (f (Fin.last _))

/-- Dot product `∑_i w_i * x_i`. -/
def dot {d : Nat} (w x : Fin d → F) : F :=
  finSum (fun i => mul (w i) (x i))

/-- L1 norm `∑_i |w_i|`. -/
def l1Norm {d : Nat} (w : Fin d → F) : F :=
  finSum (fun i => fAbs (w i))

/-- Point `x` lies in symmetric hypercube `[-R, R]^d`. -/
def inBox {d : Nat} (x : Fin d → F) (R : F) : Prop :=
  ∀ i : Fin d, le (fAbs (x i)) R

/-- Point `x` lies in axis-aligned box `[lo, hi]`. -/
def inIntervalBox {d : Nat} (x lo hi : Fin d → F) : Prop :=
  ∀ i : Fin d, le (lo i) (x i) ∧ le (x i) (hi i)

theorem finSum_zero : ∀ {n : Nat}, finSum (F := F) (n := n) (fun _ => zero) = zero
  | 0 => rfl
  | _ + 1 => by
      simp only [finSum]
      rw [finSum_zero, add_zero]

theorem finSum_add : ∀ {n : Nat} (f g : Fin n → F),
    finSum (fun i => add (f i) (g i)) = add (finSum f) (finSum g)
  | 0, _, _ => by simp only [finSum]; rw [add_zero]
  | _ + 1, f, g => by
      simp only [finSum]
      rw [finSum_add (fun i => f i.castSucc) (fun i => g i.castSucc)]
      rw [add_assoc, ← add_assoc (finSum (fun i => g i.castSucc)) (f _) (g _),
          add_comm (finSum (fun i => g i.castSucc)) (f _),
          add_assoc (f _) (finSum (fun i => g i.castSucc)) (g _),
          ← add_assoc]

theorem finSum_scale_left : ∀ {n : Nat} (s : F) (f : Fin n → F),
    finSum (fun i => mul s (f i)) = mul s (finSum f)
  | 0, s, _ => by simp only [finSum]; rw [mul_zero]
  | _ + 1, s, f => by
      simp only [finSum]
      rw [finSum_scale_left s (fun i => f i.castSucc), ← left_distrib]

theorem finSum_neg : ∀ {n : Nat} (f : Fin n → F),
    finSum (fun i => neg (f i)) = neg (finSum f)
  | 0, _ => by simp only [finSum]; rw [neg_zero]
  | _ + 1, f => by
      simp only [finSum]
      rw [finSum_neg (fun i => f i.castSucc), ← neg_add_distrib]

theorem finSum_le_finSum : ∀ {n : Nat} {f g : Fin n → F},
    (∀ i, le (f i) (g i)) → le (finSum f) (finSum g)
  | 0, _, _, _ => le_refl zero
  | _ + 1, f, g, h => by
      simp only [finSum]
      exact add_le_add
        (finSum_le_finSum (fun i => h i.castSucc))
        (h (Fin.last _))

theorem finSum_abs_le : ∀ {n : Nat} (f : Fin n → F),
    le (fAbs (finSum f)) (finSum (fun i => fAbs (f i)))
  | 0, _ => by
      simp only [finSum]
      unfold fAbs
      rw [ite_eq_left (le_refl zero)]
      exact le_refl zero
  | _ + 1, f => by
      simp only [finSum]
      exact le_trans
        (abs_add_le _ _)
        (add_le_add_right (finSum_abs_le (fun i => f i.castSucc)) _)

theorem finSum_nonneg {n : Nat} {f : Fin n → F} (h : ∀ i, le zero (f i)) :
    le zero (finSum f) := by
  rw [← finSum_zero (n := n)]
  exact finSum_le_finSum h

theorem finSum_congr {n : Nat} {f g : Fin n → F} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  have hfn : f = g := funext h
  rw [hfn]

private theorem castSucc_ne_last {m : Nat} (i : Fin m) : i.castSucc ≠ Fin.last m := by
  intro h
  have hval : i.val = m := congrArg Fin.val h
  exact Nat.ne_of_lt i.isLt hval

/-- Exact single-coordinate update sum decomposition. -/
theorem finSum_eq_single : ∀ {n : Nat} (k : Fin n) (f : Fin n → F),
    (∀ i, i ≠ k → f i = zero) → finSum f = f k
  | 0, k, _, _ => Fin.elim0 k
  | m + 1, k, f, h => by
      simp only [finSum]
      by_cases hk : k = Fin.last m
      · subst hk
        have hzero : finSum (fun i : Fin m => f i.castSucc) = zero := by
          rw [finSum_congr (fun i => h i.castSucc (castSucc_ne_last i))]
          exact finSum_zero
        rw [hzero, zero_add]
      · have hlt : k.val < m := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp k.isLt)
          (fun heq => hk (Fin.ext heq))
        let j : Fin m := ⟨k.val, hlt⟩
        have hkj : j.castSucc = k := Fin.ext rfl
        have hlast : f (Fin.last m) = zero := h (Fin.last m) (by rw [← hkj]; exact Ne.symm (castSucc_ne_last j))
        rw [hlast, add_zero, ← hkj]
        exact finSum_eq_single j (fun i => f i.castSucc) (fun i hi =>
          h i.castSucc (fun heq => hi (Fin.ext (congrArg (Fin.val (n := m + 1)) (heq.trans hkj.symm)))))

theorem dot_zero_left {d : Nat} (x : Fin d → F) : dot (fun _ => zero) x = zero := by
  unfold dot
  rw [finSum_congr (fun i => zero_mul (x i))]
  exact finSum_zero

theorem dot_scale_left {d : Nat} (s : F) (w x : Fin d → F) :
    dot (fun i => mul s (w i)) x = mul s (dot w x) := by
  unfold dot
  rw [finSum_congr (fun i => mul_assoc s (w i) (x i))]
  exact finSum_scale_left s (fun i => mul (w i) (x i))

theorem dot_neg_left {d : Nat} (w x : Fin d → F) :
    dot (fun i => neg (w i)) x = neg (dot w x) := by
  unfold dot
  rw [finSum_congr (fun i => neg_mul (w i) (x i))]
  exact finSum_neg (fun i => mul (w i) (x i))

theorem dot_add_left {d : Nat} (u v x : Fin d → F) :
    dot (fun i => add (u i) (v i)) x = add (dot u x) (dot v x) := by
  unfold dot
  rw [finSum_congr (fun i => right_distrib (u i) (v i) (x i))]
  exact finSum_add (fun i => mul (u i) (x i)) (fun i => mul (v i) (x i))

/-- Universal L1 hypercube bound: for ALL `x ∈ [-R, R]^d`, `|w · x| ≤ R * ‖w‖_1`. -/
theorem dot_abs_le_l1_box {d : Nat} {w x : Fin d → F} {R : F}
    (_hR : le zero R) (hx : inBox x R) :
    le (fAbs (dot w x)) (mul R (l1Norm w)) := by
  unfold dot l1Norm
  have h1 := finSum_abs_le (fun i => mul (w i) (x i))
  have h2 : le (finSum (fun i => fAbs (mul (w i) (x i))))
      (finSum (fun i => mul R (fAbs (w i)))) := by
    apply finSum_le_finSum
    intro i
    rw [abs_mul, mul_comm R (fAbs (w i))]
    exact mul_le_mul_of_nonneg_left (hx i) (abs_nonneg (w i))
  rw [finSum_scale_left R (fun i => fAbs (w i))] at h2
  exact le_trans h1 h2

theorem dot_le_l1_box {d : Nat} {w x : Fin d → F} {R : F}
    (hR : le zero R) (hx : inBox x R) :
    le (dot w x) (mul R (l1Norm w)) :=
  (abs_le_iff.mp (dot_abs_le_l1_box hR hx)).2

theorem neg_l1_box_le_dot {d : Nat} {w x : Fin d → F} {R : F}
    (hR : le zero R) (hx : inBox x R) :
    le (neg (mul R (l1Norm w))) (dot w x) :=
  (abs_le_iff.mp (dot_abs_le_l1_box hR hx)).1

/-- Per-coordinate IBP affine lower/upper term: splits by sign of `w`. -/
def ibpTermLo (w lo hi : F) : F :=
  if le zero w then mul w lo else mul w hi

def ibpTermHi (w lo hi : F) : F :=
  if le zero w then mul w hi else mul w lo

theorem ibpTerm_sound (w x lo hi : F) (hx : le lo x ∧ le x hi) :
    le (ibpTermLo w lo hi) (mul w x) ∧ le (mul w x) (ibpTermHi w lo hi) := by
  unfold ibpTermLo ibpTermHi
  split
  · rename_i hw
    exact ⟨mul_le_mul_of_nonneg_left hx.1 hw, mul_le_mul_of_nonneg_left hx.2 hw⟩
  · rename_i hnw
    have hw : le w zero := le_of_not_le hnw
    exact ⟨mul_le_mul_of_nonpos_left hx.2 hw, mul_le_mul_of_nonpos_left hx.1 hw⟩

/-- Universal IBP dot-product soundness over ANY box `[lo, hi]`. -/
theorem ibp_dot_sound {d : Nat} (w x lo hi : Fin d → F) (hx : inIntervalBox x lo hi) :
    le (finSum (fun i => ibpTermLo (w i) (lo i) (hi i))) (dot w x) ∧
    le (dot w x) (finSum (fun i => ibpTermHi (w i) (lo i) (hi i))) := by
  constructor
  · exact finSum_le_finSum (fun i => (ibpTerm_sound (w i) (x i) (lo i) (hi i) (hx i)).1)
  · exact finSum_le_finSum (fun i => (ibpTerm_sound (w i) (x i) (lo i) (hi i) (hx i)).2)

end VectorOps

end NeruneVerify
