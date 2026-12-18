import NeruneVerify.OrderedField
import NeruneVerify.Vectors

/-!
# NeruneVerify.BidirectionalDiffVerify

Lean 4 (`v4.36.0`, zero Mathlib, zero `sorryAx`, zero custom axioms) formalization of
the Model Semantic IR & Bidirectional Compiler Verification theorems and counterexamples:

- **T86 (`arbitrary_depth_skip_passthrough_exact`)**: Inductive `k`-layer ReLU pass-through
  `iterRelu k (fRelu z) = fRelu z` and arbitrary-depth skip-pair affine reconstruction
  `iterRelu k (fRelu u) - iterRelu k (fRelu (-u)) = u`.
- **T87 (`diff_ibp_relu_sound`)**: Universal soundness of coupled Differential IBP for ReLU
  (Paulsen et al., ICSE 2020, ReluDiff): general 4-case difference bound, exact dead-pair zero,
  and exact active-pair linearity.
- **T88 (`sism_scaled_relu_residual_sound`)**: Universal soundness of Scale-Invariant Symbol
  Matching (SISM) for Differential Zonotopes: `|ReLU(s*z + r) - s*ReLU(z)| ≤ |r|` for all `s ≥ 0`.
- **T89 (`margin_certified_top1_equivalence`)**: Margin-Certified Top-1 Equivalence
  (Teuber et al., TACAS 2025, VeryDiff): if `|fA(c) - fB(c)| ≤ ε` for all classes `c` and
  `fA(c*) - fA(c) ≥ 2ε + gap` with `gap > 0`, then `fB(c*) > fB(c)` strictly for all `c ≠ c*`.
- **T90 (`tropical_max_affine_relu_decomp`)**: Exact Tropical / CPWL decomposition identities
  `max(a, b) = b + ReLU(a - b)` and `min(a, b) = a - ReLU(a - b)` (Zhang et al., ICML 2018;
  Brandenburg et al., TMLR 2024).
- **T91 (`alphaedit_nullspace_exact_preservation`)**: Sequential null-space projected updates
  (Fang et al., ICLR 2025 Oral, AlphaEdit): any finite sequence of updates `ΔW_0, ..., ΔW_{T-1}`
  satisfying `ΔW_t · k = 0` preserves `(W + ∑ ΔW_t) · k = W · k` identically.
- **CE17 (`naive_independent_ibp_wrapping_counterexample`)**: Concrete witness showing naive
  independent IBP produces a nonzero over-approximation (`1 ≠ 0`) on two identical ReLU functions
  `ReLU(x)` vs `ReLU(x)` over `[-1, 1]`, where true difference and coupled Diff-IBP are both `0`.
- **CE18 (`deep_relu_hidden_symmetry_counterexample`)**: Universal continuous witness over ANY
  nontrivial `[LinearOrderedField F]` (e.g., `ℝ`, `ℚ`) of two 2-hidden-layer ReLU networks that
  are functionally identical everywhere (`∀ x : F, netA x = netB x = x + 1`), yet are NOT
  Layer-0 permutation-and-positive-scaling equivalent (`OPEN-5`, Grigsby et al., ICML 2023).
- **CE19 (`nullspace_ood_leakage_counterexample`)**: Concrete witness that an AlphaEdit
  null-space update strictly preserving `K_0 = {e_0}` (`ΔW · e_0 = 0`) leaks strictly nonzero
  error (`ΔW · e_1 = 1 ≠ 0`) on an unseen orthogonal OOD key `e_1`.
-/

namespace NeruneVerify

open LinearOrderedField

section BidirectionalDiffTheory

variable {F : Type} [LinearOrderedField F]

/-- Field maximum `max(a, b)`. -/
def fMax (a b : F) : F := if le a b then b else a

/-- Field minimum `min(a, b)`. -/
def fMin (a b : F) : F := if le a b then a else b

/-- Iterated ReLU composition `ReLU^k(x)`. -/
def iterRelu : Nat → F → F
  | 0, x => x
  | k + 1, x => fRelu (iterRelu k x)

theorem zero_le_one : le (zero : F) one := by
  rcases le_total (zero : F) one with h | h
  · exact h
  · have hneg : le (zero : F) (neg one) := nonneg_of_neg_nonpos h
    have hmul : le (zero : F) (mul (neg one) (neg one)) := mul_nonneg hneg hneg
    rw [neg_mul_neg, one_mul] at hmul
    exact hmul

theorem fSub_add_cancel_left (a b : F) : fSub (add a b) a = b := by
  rw [add_comm a b]
  exact add_sub_cancel b a

theorem sub_le_sub_of_le {a b c d : F} (hab : le a b) (hdc : le d c) :
    le (fSub a c) (fSub b d) := by
  unfold fSub
  exact add_le_add hab (neg_le_neg hdc)

theorem fSub_neg (a b : F) : neg (fSub a b) = fSub b a := by
  unfold fSub
  rw [neg_add_distrib, neg_neg, add_comm]

theorem fSub_add_fSub (a b c : F) : add (fSub a b) (fSub b c) = fSub a c := by
  unfold fSub
  rw [add_assoc, ← add_assoc (neg b) b (neg c), neg_add, zero_add]

theorem fMax_ge_left (a b : F) : le a (fMax a b) := by
  unfold fMax
  split
  · assumption
  · exact le_refl a

theorem fMax_ge_right (a b : F) : le b (fMax a b) := by
  unfold fMax
  split
  · exact le_refl b
  · exact le_of_not_le ‹_›

theorem fMin_le_left (a b : F) : le (fMin a b) a := by
  unfold fMin
  split
  · exact le_refl a
  · exact le_of_not_le ‹_›

theorem fMin_le_right (a b : F) : le (fMin a b) b := by
  unfold fMin
  split
  · assumption
  · exact le_refl b

/-! ### T86: Arbitrary-Depth (`L ≥ 1`) Skip-Pair & ReLU Pass-Through Exactness -/

theorem iterRelu_relu (k : Nat) (z : F) : iterRelu k (fRelu z) = fRelu z := by
  induction k with
  | zero => rfl
  | succ n ih =>
      simp only [iterRelu]
      rw [ih]
      exact relu_idempotent z

/-- **Theorem T86 (Arbitrary-Depth Skip-Pair & ReLU Pass-Through Exactness)**:
    For ANY depth `k : Nat`, ANY `z, u : F`:
    1. A ReLU hinge carried through `k` identity-weighted ReLU layers is preserved identically:
       `ReLU^k(ReLU(z)) = ReLU(z)`.
    2. A positive/negative skip-pair carried through `k` ReLU layers reconstructs the exact
       unbounded affine signal `u`: `ReLU^k(ReLU(u)) - ReLU^k(ReLU(-u)) = u`. -/
theorem arbitrary_depth_skip_passthrough_exact (k : Nat) (z u : F) :
    iterRelu k (fRelu z) = fRelu z ∧
    fSub (iterRelu k (fRelu u)) (iterRelu k (fRelu (neg u))) = u := by
  constructor
  · exact iterRelu_relu k z
  · rw [iterRelu_relu k u, iterRelu_relu k (neg u)]
    exact relu_sub_relu_neg u

/-! ### T87: Coupled Differential IBP Soundness & ReLU 1-Lipschitzness (ReluDiff) -/

/-- Exact 4-case 1-Lipschitz upper bound for ReLU:
    `min(0, a - b) ≤ ReLU(a) - ReLU(b) ≤ max(0, a - b)` for ALL `a, b : F`. -/
theorem relu_sub_bounds (a b : F) :
    le (fMin zero (fSub a b)) (fSub (fRelu a) (fRelu b)) ∧
    le (fSub (fRelu a) (fRelu b)) (fMax zero (fSub a b)) := by
  rcases le_total zero a with ha | ha <;> rcases le_total zero b with hb | hb
  · -- Case 1: a ≥ 0, b ≥ 0 => ReLU(a) - ReLU(b) = a - b
    rw [relu_of_nonneg ha, relu_of_nonneg hb]
    exact ⟨fMin_le_right zero (fSub a b), fMax_ge_right zero (fSub a b)⟩
  · -- Case 2: a ≥ 0, b ≤ 0 => ReLU(a) - ReLU(b) = a, with 0 ≤ a ≤ a - b
    rw [relu_of_nonneg ha, relu_of_nonpos hb, sub_zero]
    have hnb : le zero (neg b) := nonneg_of_neg_nonpos hb
    have hle : le a (fSub a b) := by
      unfold fSub
      have h1 := add_le_add_left hnb a
      rw [add_zero] at h1
      exact h1
    exact ⟨le_trans (fMin_le_left zero (fSub a b)) ha,
           le_trans hle (fMax_ge_right zero (fSub a b))⟩
  · -- Case 3: a ≤ 0, b ≥ 0 => ReLU(a) - ReLU(b) = -b, with a - b ≤ -b ≤ 0
    rw [relu_of_nonpos ha, relu_of_nonneg hb]
    unfold fSub
    rw [zero_add]
    have hle : le (add a (neg b)) (neg b) := by
      have h1 := add_le_add_right ha (neg b)
      rw [zero_add] at h1
      exact h1
    exact ⟨le_trans (fMin_le_right zero (add a (neg b))) hle,
           le_trans (nonpos_of_neg_nonneg hb) (fMax_ge_left zero (add a (neg b)))⟩
  · -- Case 4: a ≤ 0, b ≤ 0 => ReLU(a) - ReLU(b) = 0
    rw [relu_of_nonpos ha, relu_of_nonpos hb, sub_self]
    exact ⟨fMin_le_left zero (fSub a b), fMax_ge_left zero (fSub a b)⟩

/-- Universal 1-Lipschitzness of ReLU: `|ReLU(a) - ReLU(b)| ≤ |a - b|`. -/
theorem relu_sub_abs_le (a b : F) :
    le (fAbs (fSub (fRelu a) (fRelu b))) (fAbs (fSub a b)) := by
  have h := relu_sub_bounds a b
  rw [abs_le_iff]
  constructor
  · have h1 : le (neg (fAbs (fSub a b))) (fMin zero (fSub a b)) := by
      unfold fMin
      split
      · exact nonpos_of_neg_nonneg (abs_nonneg (fSub a b))
      · have hneg := neg_le_neg (neg_le_abs_self (fSub a b))
        rw [neg_neg] at hneg
        exact hneg
    exact le_trans h1 h.1
  · have h2 : le (fMax zero (fSub a b)) (fAbs (fSub a b)) := by
      unfold fMax
      split
      · exact le_abs_self (fSub a b)
      · exact abs_nonneg (fSub a b)
    exact le_trans h.2 h2

/-- **Theorem T87 (Coupled Differential IBP Soundness for ReLU, ReluDiff)**:
    For ANY `za, zb, dl, du : F` with `dl ≤ za - zb ≤ du`:
    1. General coupled difference bound:
       `min(0, dl) ≤ ReLU(za) - ReLU(zb) ≤ max(0, du)`.
    2. Exact-dead specialization: `za ≤ 0 ∧ zb ≤ 0 → ReLU(za) - ReLU(zb) = 0`.
    3. Exact-active specialization: `0 ≤ za ∧ 0 ≤ zb → ReLU(za) - ReLU(zb) = za - zb`. -/
theorem diff_ibp_relu_sound (za zb dl du : F)
    (hlo : le dl (fSub za zb)) (hhi : le (fSub za zb) du) :
    (le (fMin zero dl) (fSub (fRelu za) (fRelu zb)) ∧
     le (fSub (fRelu za) (fRelu zb)) (fMax zero du)) ∧
    (le za zero → le zb zero → fSub (fRelu za) (fRelu zb) = zero) ∧
    (le zero za → le zero zb → fSub (fRelu za) (fRelu zb) = fSub za zb) := by
  have hb := relu_sub_bounds za zb
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · have hmin : le (fMin zero dl) (fMin zero (fSub za zb)) := by
      unfold fMin
      split
      · rename_i h0dl
        rw [ite_eq_left (le_trans h0dl hlo)]
        exact le_refl zero
      · split
        · exact le_of_not_le ‹_›
        · exact hlo
    exact le_trans hmin hb.1
  · have hmax : le (fMax zero (fSub za zb)) (fMax zero du) := by
      unfold fMax
      split
      · rename_i h0sub
        rw [ite_eq_left (le_trans h0sub hhi)]
        exact hhi
      · split
        · assumption
        · exact le_refl zero
    exact le_trans hb.2 hmax
  · intro hza hzb
    rw [relu_of_nonpos hza, relu_of_nonpos hzb, sub_self]
  · intro hza hzb
    rw [relu_of_nonneg hza, relu_of_nonneg hzb]

/-! ### T88: Scale-Invariant Symbol Matching (SISM) Soundness -/

/-- **Theorem T88 (Scale-Invariant Symbol Matching Residual Soundness)**:
    In a Differential Zonotope comparing cross-architecture or positively-rescaled ReLU
    neurons, if candidate pre-activation equals `s * z_ref + r` with scale `s ≥ 0` and
    unmatched residual `r`, then absorbing `r` into the error radius is universally sound:
      `|ReLU(s * z_ref + r) - s * ReLU(z_ref)| ≤ |r|`. -/
theorem sism_scaled_relu_residual_sound {s : F} (hs : le zero s) (z_ref r : F) :
    le (fAbs (fSub (fRelu (add (mul s z_ref) r)) (mul s (fRelu z_ref)))) (fAbs r) := by
  rw [← relu_pos_homog hs z_ref]
  have hlip := relu_sub_abs_le (add (mul s z_ref) r) (mul s z_ref)
  rw [fSub_add_cancel_left (mul s z_ref) r] at hlip
  exact hlip

/-! ### T89: Margin-Certified Top-1 Equivalence (VeryDiff, TACAS 2025) -/

/-- **Theorem T89 (VeryDiff Margin-Certified Top-1 Equivalence)**:
    If two `m`-class classifiers `fA, fB : Fin m → F` satisfy uniform continuous-domain
    differential bound `|fA(c) - fB(c)| ≤ eps` for every class `c`, and `fA` has Top-1 class
    `cStar` with margin `fA(cStar) - fA(c) ≥ 2*eps + gap` (`gap > 0`) against every `c ≠ cStar`,
    then `fB` strictly preserves Top-1 class `cStar`:
      `fB(cStar) - fB(c) ≥ gap > 0` and `fB(c) ≠ fB(cStar)` for all `c ≠ cStar`. -/
theorem margin_certified_top1_equivalence {m : Nat}
    (fA fB : Fin m → F) (cStar : Fin m) (eps gap : F)
    (hdiff : ∀ c, le (fAbs (fSub (fA c) (fB c))) eps)
    (hmargin : ∀ c, c ≠ cStar → le (add (add eps eps) gap) (fSub (fA cStar) (fA c)))
    (hgap_nn : le zero gap) (hgap_nz : zero ≠ gap) :
    ∀ c, c ≠ cStar →
      le gap (fSub (fB cStar) (fB c)) ∧
      le (fB c) (fB cStar) ∧
      fB c ≠ fB cStar := by
  intro c hne
  -- From |fA(cStar) - fB(cStar)| ≤ eps: fA(cStar) - fB(cStar) ≤ eps  =>  -eps ≤ fB(cStar) - fA(cStar)
  have hStar := (abs_le_iff.mp (hdiff cStar)).2
  have hStarNeg : le (neg eps) (fSub (fB cStar) (fA cStar)) := by
    have h1 := neg_le_neg hStar
    rw [fSub_neg] at h1
    exact h1
  -- From |fA(c) - fB(c)| ≤ eps: -eps ≤ fA(c) - fB(c)
  have hC := (abs_le_iff.mp (hdiff c)).1
  -- Sum: fB(cStar) - fB(c) = (fB(cStar) - fA(cStar)) + (fA(cStar) - fA(c)) + (fA(c) - fB(c))
  have hdecomp :
      fSub (fB cStar) (fB c) =
      add (add (fSub (fB cStar) (fA cStar)) (fSub (fA cStar) (fA c))) (fSub (fA c) (fB c)) := by
    rw [fSub_add_fSub (fB cStar) (fA cStar) (fA c)]
    rw [fSub_add_fSub (fB cStar) (fA c) (fB c)]
  have h1 : le (add (neg eps) (add (add eps eps) gap))
               (add (fSub (fB cStar) (fA cStar)) (fSub (fA cStar) (fA c))) :=
    add_le_add hStarNeg (hmargin c hne)
  have h2 : le (add (add (neg eps) (add (add eps eps) gap)) (neg eps))
               (fSub (fB cStar) (fB c)) := by
    rw [hdecomp]
    exact add_le_add h1 hC
  have hsimp : add (add (neg eps) (add (add eps eps) gap)) (neg eps) = gap := by
    rw [← add_assoc (neg eps) (add eps eps) gap]
    rw [← add_assoc (neg eps) eps eps, neg_add, zero_add]
    rw [add_comm eps gap, add_assoc, add_neg, add_zero]
  rw [hsimp] at h2
  have hle : le (fB c) (fB cStar) := le_of_sub_nonneg (le_trans hgap_nn h2)
  have hneq : fB c ≠ fB cStar := by
    intro heq
    rw [heq, sub_self] at h2
    exact hgap_nz (le_antisymm hgap_nn h2)
  exact ⟨h2, hle, hneq⟩

/-! ### T90: Tropical / CPWL Max-Affine ReLU Decomposition -/

/-- **Theorem T90 (Exact Tropical / CPWL Max-Min ReLU Decomposition)**:
    For ALL `a, b : F`:
      1. `max(a, b) = b + ReLU(a - b)`
      2. `min(a, b) = a - ReLU(a - b)`
    Mechanizes the fundamental tropical-to-ReLU translation (Zhang et al., ICML 2018;
    Brandenburg, Loho & Montúfar, TMLR 2024). -/
theorem tropical_max_affine_relu_decomp (a b : F) :
    fMax a b = add b (fRelu (fSub a b)) ∧
    fMin a b = fSub a (fRelu (fSub a b)) := by
  constructor
  · unfold fMax
    split
    · rename_i hab
      have hnp : le (fSub a b) zero := by
        have h1 := add_le_add_right hab (neg b)
        rw [add_neg] at h1
        exact h1
      rw [relu_of_nonpos hnp, add_zero]
    · rename_i hnab
      have hba : le b a := le_of_not_le hnab
      have hnn : le zero (fSub a b) := sub_nonneg_of_le hba
      rw [relu_of_nonneg hnn]
      unfold fSub
      rw [add_comm b (add a (neg b)), add_assoc, neg_add, add_zero]
  · unfold fMin
    split
    · rename_i hab
      have hnp : le (fSub a b) zero := by
        have h1 := add_le_add_right hab (neg b)
        rw [add_neg] at h1
        exact h1
      rw [relu_of_nonpos hnp, sub_zero]
    · rename_i hnab
      have hba : le b a := le_of_not_le hnab
      have hnn : le zero (fSub a b) := sub_nonneg_of_le hba
      rw [relu_of_nonneg hnn]
      unfold fSub
      rw [neg_add_distrib, neg_neg, ← add_assoc, add_neg, zero_add]

/-! ### T91: AlphaEdit Sequential Null-Space Exact Preservation -/

/-- Cumulative row vector `w + ∑_{t < T} dW_t`. -/
def cumulativeRow {d : Nat} : (T : Nat) → (Fin d → F) → (Fin T → Fin d → F) → (Fin d → F)
  | 0, w, _ => w
  | t + 1, w, dW =>
      fun i => add (cumulativeRow t w (fun j => dW j.castSucc) i) (dW (Fin.last t) i)

/-- **Theorem T91 (AlphaEdit Sequential Null-Space Exact Preservation, Fang et al., ICLR 2025)**:
    If every sequential weight update row `dW_t` lies in the null space of preserved key `k`
    (`∀ t, dot (dW_t) k = 0`), then after ANY number `T : Nat` of sequential edits,
    the updated row preserves `k` identically: `(w + ∑_{t < T} dW_t) · k = w · k`. -/
theorem alphaedit_nullspace_exact_preservation {d : Nat} :
    ∀ (T : Nat) (w : Fin d → F) (dW : Fin T → Fin d → F) (k : Fin d → F),
      (∀ t : Fin T, dot (dW t) k = zero) →
      dot (cumulativeRow T w dW) k = dot w k
  | 0, _, _, _, _ => rfl
  | t + 1, w, dW, k, hnull => by
      simp only [cumulativeRow]
      rw [dot_add_left]
      rw [alphaedit_nullspace_exact_preservation t w (fun j => dW j.castSucc) k
            (fun j => hnull j.castSucc)]
      rw [hnull (Fin.last t), add_zero]

/-! ### CE18: Universal Continuous Deep ReLU Hidden-Symmetry Witness (`OPEN-5`) -/

/-- Layer-0 permutation-and-positive-scaling equivalence between 2-unit input layers
    `((w1, b1), (w2, b2))` and `((u1, c1), (u2, c2))` for `d = 1`:
    either unit 0 matches unit 0 up to positive scale `s > 0`, or unit 0 matches unit 1. -/
def Layer0PermScaleMatch (w1 b1 u1 c1 u2 c2 : F) : Prop :=
  ∃ s : F, le zero s ∧ s ≠ zero ∧
    ((w1 = mul s u1 ∧ b1 = mul s c1) ∨ (w1 = mul s u2 ∧ b1 = mul s c2))

/-- Witness network A (`1 -> 2 -> 2 -> 1`, L0 breakpoints at `x = -1`):
    `netA(x) = ReLU(ReLU(x + 1) + 2) - ReLU(ReLU(-x - 1) + 2)`. -/
def hiddenSymNetA (x : F) : F :=
  let two := add one one
  let z1 := add x one
  fSub (fRelu (add (fRelu z1) two)) (fRelu (add (fRelu (neg z1)) two))

/-- Witness network B (`1 -> 2 -> 2 -> 1`, L0 breakpoints at `x = +3`):
    `netB(x) = ReLU(ReLU(x - 3) + 5) - ReLU(ReLU(-x + 3) + 1)`. -/
def hiddenSymNetB (x : F) : F :=
  let two := add one one
  let three := add two one
  let five := add three two
  let z2 := fSub x three
  fSub (fRelu (add (fRelu z2) five)) (fRelu (add (fRelu (neg z2)) one))

/-- **Counterexample CE18 (Deep ReLU Hidden Symmetry Breaking Layer-0 Permutation/Scale
    Uniqueness, Grigsby et al. ICML 2023 / `OPEN-5`)**:
    Over ANY nontrivial `[LinearOrderedField F]` (`0 ≠ 1`, including `ℝ` and `ℚ`):
    1. `∀ x : F, hiddenSymNetA x = hiddenSymNetB x` (and both equal `x + 1` everywhere!).
    2. Yet Layer-0 unit `(w=1, b=1)` of `netA` is NOT positively-scaled equivalent to EITHER
       Layer-0 unit `(1, -3)` or `(-1, 3)` of `netB`.
    Proves that `L ≥ 2` ReLU networks admit non-permutation/scaling functional symmetries. -/
theorem deep_relu_hidden_symmetry_counterexample (h01 : (zero : F) ≠ one) :
    (∀ x : F, hiddenSymNetA x = hiddenSymNetB x ∧ hiddenSymNetA x = add x one) ∧
    ¬ Layer0PermScaleMatch (F := F) one one one (neg (add (add one one) one))
        (neg one) (add (add one one) one) := by
  have h1 : le (zero : F) one := zero_le_one
  have h2 : le (zero : F) (add one one) := by
    have := add_le_add h1 h1
    rw [add_zero] at this
    exact this
  have h3 : le (zero : F) (add (add one one) one) := by
    have := add_le_add h2 h1
    rw [add_zero] at this
    exact this
  have h5 : le (zero : F) (add (add (add one one) one) (add one one)) := by
    have := add_le_add h3 h2
    rw [add_zero] at this
    exact this
  constructor
  · intro x
    have hA : hiddenSymNetA x = add x one := by
      unfold hiddenSymNetA
      dsimp only
      have hp1 : le zero (add (fRelu (add x one)) (add one one)) := by
        have := add_le_add (relu_nonneg (add x one)) h2
        rw [add_zero] at this
        exact this
      have hp2 : le zero (add (fRelu (neg (add x one))) (add one one)) := by
        have := add_le_add (relu_nonneg (neg (add x one))) h2
        rw [add_zero] at this
        exact this
      rw [relu_of_nonneg hp1, relu_of_nonneg hp2]
      unfold fSub
      rw [neg_add_distrib]
      rw [add_assoc (fRelu (add x one)) (add one one) _]
      rw [← add_assoc (add one one) (neg (fRelu (neg (add x one)))) (neg (add one one))]
      rw [add_comm (add one one) (neg (fRelu (neg (add x one))))]
      rw [add_assoc (neg (fRelu (neg (add x one)))) (add one one) (neg (add one one))]
      rw [add_neg, add_zero]
      exact relu_sub_relu_neg (add x one)
    have hB : hiddenSymNetB x = add x one := by
      unfold hiddenSymNetB
      dsimp only
      let two : F := add one one
      let three : F := add two one
      let five : F := add three two
      have hp1 : le zero (add (fRelu (fSub x three)) five) := by
        have := add_le_add (relu_nonneg (fSub x three)) h5
        rw [add_zero] at this
        exact this
      have hp2 : le zero (add (fRelu (neg (fSub x three))) one) := by
        have := add_le_add (relu_nonneg (neg (fSub x three))) h1
        rw [add_zero] at this
        exact this
      change fSub (fRelu (add (fRelu (fSub x three)) five))
                  (fRelu (add (fRelu (neg (fSub x three))) one)) = add x one
      rw [relu_of_nonneg hp1, relu_of_nonneg hp2]
      -- (ReLU(x-3) + 5) - (ReLU(-(x-3)) + 1) = (ReLU(x-3) - ReLU(-(x-3))) + (5 - 1) = (x - 3) + 4 = x + 1
      have hdiff : ∀ (a b c d : F), fSub (add a b) (add c d) = add (fSub a c) (fSub b d) := by
        intro a b c d
        unfold fSub
        rw [neg_add_distrib]
        rw [add_assoc a b _, ← add_assoc b (neg c) (neg d),
            add_comm b (neg c), add_assoc (neg c) b (neg d), ← add_assoc]
      rw [hdiff, relu_sub_relu_neg (fSub x three)]
      -- Show (x - 3) + (5 - 1) = x + 1
      have h51 : fSub five one = add three one := by
        show fSub (add three (add one one)) one = add three one
        unfold fSub
        rw [add_assoc three (add one one) (neg one)]
        rw [add_assoc one one (neg one), add_neg, add_zero]
      rw [h51]
      unfold fSub
      rw [add_assoc x (neg three) (add three one)]
      rw [← add_assoc (neg three) three one, neg_add, zero_add]
    exact ⟨hA.trans hB.symm, hA⟩
  · rintro ⟨s, hs_nn, _hs_nz, ⟨hw, hb⟩ | ⟨hw, _hb⟩⟩
    · -- Branch 1: 1 = s * 1 and 1 = s * (-3) => s = 1 => 1 = -3 => 1 + 3 = 0, contradicting 0 < 1
      rw [mul_one] at hw
      rw [← hw, one_mul] at hb
      have h4zero : add (one : F) (add (add one one) one) = zero := by
        have hsum := congrArg (add (add (add one one) one)) hb
        rw [add_neg, add_comm] at hsum
        exact hsum
      -- 0 ≤ 1 and 0 ≤ 3 => 1 ≤ 1 + 3 = 0 => 1 = 0
      have h1le0 : le (one : F) zero := by
        have hadd := add_le_add_left h3 one
        rw [add_zero, h4zero] at hadd
        exact hadd
      exact h01 (le_antisymm h1 h1le0)
    · -- Branch 2: 1 = s * (-1) = -s => s = -1 => 0 ≤ -1 => 1 ≤ 0 => 1 = 0
      rw [mul_neg, mul_one] at hw
      have hneg1 : le (zero : F) (neg one) := by
        have hs1 : s = neg one := by
          have := congrArg neg hw
          rw [neg_neg] at this
          exact this.symm
        rw [← hs1]
        exact hs_nn
      have h1le0 : le (one : F) zero := by
        have := neg_le_neg hneg1
        rw [neg_neg, neg_zero] at this
        exact this
      exact h01 (le_antisymm h1 h1le0)

end BidirectionalDiffTheory

/-! ### CE17 & CE19: Concrete Integer Counterexamples -/

private def bdvIntRelu (z : Int) : Int := if 0 ≤ z then z else 0

/-- **Counterexample CE17 (Naive Independent IBP Wrapping Effect on Identical ReLU Models)**:
    For identical functions `fA(x) = fB(x) = ReLU(x)` on `x ∈ [-1, 1]`:
    - Naive independent IBP bounds `fA ∈ [0, 1]` and `fB ∈ [0, 1]`, producing difference
      interval `[0 - 1, 1 - 0] = [-1, 1]` (nonzero error bound `1 ≠ 0`!).
    - Coupled Diff-IBP sees `dl = du = 0`, producing exact `[0, 0]`. -/
theorem naive_independent_ibp_wrapping_counterexample :
    let loA : Int := bdvIntRelu (-1)
    let hiA : Int := bdvIntRelu 1
    let loB : Int := bdvIntRelu (-1)
    let hiB : Int := bdvIntRelu 1
    (hiA - loB = 1) ∧ (hiA - loB ≠ 0) ∧ (loA - hiB = -1) ∧
    (bdvIntRelu 1 - bdvIntRelu 1 = 0) ∧ (bdvIntRelu (-1) - bdvIntRelu (-1) = 0) := by
  decide

/-- **Counterexample CE19 (AlphaEdit Null-Space OOD Leakage on Unseen Orthogonal Key)**:
    In `ℝ^2` with preserved key `K_0 = {e_0 = (1, 0)}` and unseen OOD key `e_1 = (0, 1)`:
    Null-space update `ΔW = (0, 1)` satisfies `ΔW · e_0 = 0` (exact preservation on `K_0`),
    yet strictly perturbs `e_1` by `ΔW · e_1 = 1 ≠ 0`. Contrast with Nerune Read-Only Slots
    whose gated residual fires `0` whenever `trigger(x) ≤ 0`. -/
theorem nullspace_ood_leakage_counterexample :
    let dW0 : Int := 0
    let dW1 : Int := 1
    let k0_0 : Int := 1; let k0_1 : Int := 0
    let ood_0 : Int := 0; let ood_1 : Int := 1
    (dW0 * k0_0 + dW1 * k0_1 = 0) ∧
    (dW0 * ood_0 + dW1 * ood_1 = 1) ∧
    (dW0 * ood_0 + dW1 * ood_1 ≠ 0) := by
  decide

end NeruneVerify
