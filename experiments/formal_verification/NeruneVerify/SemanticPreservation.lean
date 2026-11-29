import NeruneVerify.Vectors

/-!
# NeruneVerify.SemanticPreservation

Formal machine-checked proofs for Priority Areas #1 and #2:
  1. HIR -> Semantic IR -> 1-hidden-layer ReLU MLP exact semantic preservation
     (for ALL x ∈ F^d, including affine ReLU-pair lowering and reserved dead lanes).
  2. NN -> Semantic IR extraction soundness: positive-scaling invariance (R_+^*)
     and all 4 algebraic unit classifications (MathematicallyDead, ConstantActive,
     MathematicallyAlwaysOn, ExactZeroOutput) over ALL x ∈ [-R, R]^d.
  3. Stage-3 2-hidden-layer nested-ReLU skip-pair lowering exactness over ALL x ∈ F^d.
-/

namespace NeruneVerify

open LinearOrderedField

section SemanticPreservation

variable {F : Type} [LinearOrderedField F]

/-- Single boundary plane `v * ReLU(n · x + c)`. -/
structure BoundaryPlane (F : Type) (d : Nat) where
  normal : Fin d → F
  offset : F
  slope : F

/-- Canonical 1-layer CPWL Model Semantic IR. -/
structure SemanticIR (F : Type) (d : Nat) where
  globalA : Fin d → F
  globalB : F
  planes : List (BoundaryPlane F d)

/-- Single hidden ReLU unit `w2 * ReLU(w1 · x + b1)`. -/
structure ReLUUnit (F : Type) (d : Nat) where
  w1 : Fin d → F
  b1 : F
  w2 : F

/-- 1-hidden-layer scalar ReLU MLP. -/
structure ReLUMLP (F : Type) (d : Nat) where
  units : List (ReLUUnit F d)
  b2 : F

def evalPlane {d : Nat} (p : BoundaryPlane F d) (x : Fin d → F) : F :=
  mul p.slope (fRelu (add (dot p.normal x) p.offset))

def evalPlanes {d : Nat} (ps : List (BoundaryPlane F d)) (x : Fin d → F) : F :=
  ps.foldl (fun acc p => add acc (evalPlane p x)) zero

def evalIR {d : Nat} (ir : SemanticIR F d) (x : Fin d → F) : F :=
  add (add ir.globalB (dot ir.globalA x)) (evalPlanes ir.planes x)

def evalUnit {d : Nat} (u : ReLUUnit F d) (x : Fin d → F) : F :=
  mul u.w2 (fRelu (add (dot u.w1 x) u.b1))

def evalUnits {d : Nat} (us : List (ReLUUnit F d)) (x : Fin d → F) : F :=
  us.foldl (fun acc u => add acc (evalUnit u x)) zero

def evalMLP {d : Nat} (m : ReLUMLP F d) (x : Fin d → F) : F :=
  add m.b2 (evalUnits m.units x)

private theorem foldl_add_shift {α : Type} (g : α → F) :
    ∀ (xs : List α) (init : F),
      xs.foldl (fun acc a => add acc (g a)) init =
      add init (xs.foldl (fun acc a => add acc (g a)) zero)
  | [], init => by simp [List.foldl, add_zero]
  | a :: xs, init => by
      simp only [List.foldl]
      rw [foldl_add_shift g xs (add init (g a)),
          foldl_add_shift g xs (add zero (g a)),
          zero_add, add_assoc]

theorem evalUnits_append {d : Nat} (us vs : List (ReLUUnit F d)) (x : Fin d → F) :
    evalUnits (us ++ vs) x = add (evalUnits us x) (evalUnits vs x) := by
  unfold evalUnits
  rw [List.foldl_append]
  exact foldl_add_shift (fun u => evalUnit u x) vs _

/-- Analytic lowering of `SemanticIR` to 1-hidden-layer `ReLUMLP` (matching `ir_to_nn.rs`):
    - Affine pair `+1 * ReLU(a · x) + (-1) * ReLU((-a) · x)` (or scaled by `s > 0`)
    - One ReLU unit per boundary plane
    - Arbitrary list of reserved dead lanes (`w1 = 0`, `b1 = deadBias`, `w2 = 0`) -/
def lowerIR {d : Nat} (ir : SemanticIR F d) (deadBiases : List F) : ReLUMLP F d :=
  let affineUnits : List (ReLUUnit F d) :=
    [ { w1 := ir.globalA, b1 := zero, w2 := one }
    , { w1 := fun i => neg (ir.globalA i), b1 := zero, w2 := neg one } ]
  let planeUnits : List (ReLUUnit F d) :=
    ir.planes.map (fun p => { w1 := p.normal, b1 := p.offset, w2 := p.slope })
  let deadUnits : List (ReLUUnit F d) :=
    deadBiases.map (fun db => { w1 := fun _ => zero, b1 := db, w2 := zero })
  { units := affineUnits ++ planeUnits ++ deadUnits, b2 := ir.globalB }

private theorem evalUnits_map_planes {d : Nat} (ps : List (BoundaryPlane F d)) (x : Fin d → F) :
    evalUnits (ps.map (fun p => { w1 := p.normal, b1 := p.offset, w2 := p.slope })) x =
    evalPlanes ps x := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
      unfold evalUnits evalPlanes
      simp only [List.map, List.foldl]
      rw [foldl_add_shift (fun u => evalUnit u x), foldl_add_shift (fun p => evalPlane p x)]
      unfold evalUnits evalPlanes at ih
      rw [ih]
      rfl

private theorem evalUnits_dead_zero {d : Nat} (dbs : List F) (x : Fin d → F) :
    evalUnits (dbs.map (fun db => { w1 := fun _ => zero, b1 := db, w2 := zero })) x = zero := by
  induction dbs with
  | nil => rfl
  | cons db dbs ih =>
      unfold evalUnits
      simp only [List.map, List.foldl]
      rw [foldl_add_shift (fun u => evalUnit u x)]
      unfold evalUnits at ih
      rw [ih, add_zero]
      unfold evalUnit
      rw [zero_mul, zero_add]

/-- **Theorem 1 (Universal HIR/IR -> NN Semantic Preservation)**:
    For EVERY `x : Fin d → F` (the ENTIRE continuous space, not a finite grid),
    `evalMLP (lowerIR ir deadBiases) x = evalIR ir x`. -/
theorem lower_ir_to_mlp_exact {d : Nat} (ir : SemanticIR F d) (deadBiases : List F)
    (x : Fin d → F) :
    evalMLP (lowerIR ir deadBiases) x = evalIR ir x := by
  unfold evalMLP lowerIR evalIR
  rw [evalUnits_append, evalUnits_append, evalUnits_map_planes, evalUnits_dead_zero, add_zero]
  have haff : evalUnits
      [ { w1 := ir.globalA, b1 := zero, w2 := one }
      , { w1 := fun i => neg (ir.globalA i), b1 := zero, w2 := neg one } ] x =
      dot ir.globalA x := by
    unfold evalUnits evalUnit
    simp only [List.foldl]
    rw [zero_add, add_zero, add_zero, dot_neg_left]
    have hpair := scaled_relu_affine_pair one (dot ir.globalA x)
    rw [one_mul (dot ir.globalA x)] at hpair
    exact hpair
  rw [haff, add_assoc]

/-- **Theorem 2 (Positive-Scaling Canonicalization Exactness — `R_+^*` symmetry)**:
    For any positive scale `s` (`0 ≤ s`, `s ≠ 0`), normalizing `(w, b, v) ↦ (w/s, b/s, v*s)`
    preserves exact unit output for ALL `x : Fin d → F`. -/
theorem unit_positive_scale_invariant {d : Nat} (u : ReLUUnit F d) {s : F}
    (hs0 : le zero s) (hsne : s ≠ zero) (x : Fin d → F) :
    evalUnit
      { w1 := fun i => fDiv (u.w1 i) s, b1 := fDiv u.b1 s, w2 := mul u.w2 s } x =
    evalUnit u x := by
  unfold evalUnit fDiv
  have hdot : dot (fun i => mul (u.w1 i) (inv s)) x = mul (inv s) (dot u.w1 x) := by
    have hcomm : (fun i => mul (u.w1 i) (inv s)) = (fun i => mul (inv s) (u.w1 i)) :=
      funext (fun i => mul_comm _ _)
    rw [hcomm]
    exact dot_scale_left (inv s) u.w1 x
  rw [hdot, mul_comm u.b1 (inv s), ← left_distrib]
  have hinv_nonneg : le zero (inv s) := by
    rcases le_total zero (inv s) with h | h
    · exact h
    · have hprod : le (mul s (inv s)) zero := by
        have h1 := mul_nonneg hs0 (nonneg_of_neg_nonpos h)
        rw [mul_neg] at h1
        have h2 := neg_le_neg h1
        rw [neg_neg, neg_zero] at h2
        exact h2
      rw [mul_inv_cancel hsne] at hprod
      -- s * inv s = 1 ≤ 0 implies 0 = 1, hence inv s = 0
      have h01 : le (zero (F := F)) one := by
        rcases le_total (zero (F := F)) one with ho | ho
        · exact ho
        · have hneg1 := nonneg_of_neg_nonpos ho
          have h11 := mul_nonneg hneg1 hneg1
          rw [neg_mul_neg, one_mul] at h11
          exact h11
      have h10 : (one : F) = zero := le_antisymm hprod h01
      have hsz : s = zero := by rw [← mul_one s, h10, mul_zero]
      exact absurd hsz hsne
  rw [relu_pos_homog hinv_nonneg, mul_assoc, ← mul_assoc s (inv s),
      mul_inv_cancel hsne, one_mul]

/-- **Theorem 3a (MathematicallyDead extraction soundness)**:
    If `R ≥ 0` and `R * ‖w‖_1 + b ≤ 0`, then unit output is identically `0` on `[-R, R]^d`. -/
theorem dead_unit_eval_zero {d : Nat} (u : ReLUUnit F d) {R : F}
    (hR : le zero R) (hdead : le (add (mul R (l1Norm u.w1)) u.b1) zero)
    (x : Fin d → F) (hx : inBox x R) :
    evalUnit u x = zero := by
  unfold evalUnit
  have hpre : le (add (dot u.w1 x) u.b1) zero :=
    le_trans (add_le_add_right (dot_le_l1_box hR hx) u.b1) hdead
  rw [relu_of_nonpos hpre, mul_zero]

/-- **Theorem 3b (ConstantActive extraction soundness — fixing the `w=0, b≥0` case)**: -/
theorem constant_active_unit_eval {d : Nat} (u : ReLUUnit F d)
    (hw : ∀ i, u.w1 i = zero) (hb : le zero u.b1) (x : Fin d → F) :
    evalUnit u x = mul u.w2 u.b1 := by
  unfold evalUnit
  have hfn : u.w1 = fun _ => zero := funext hw
  rw [hfn, dot_zero_left, zero_add, relu_of_nonneg hb]

/-- **Theorem 3c (MathematicallyAlwaysOn extraction soundness)**:
    If `R ≥ 0` and `0 ≤ -(R * ‖w‖_1) + b`, then unit is purely affine on `[-R, R]^d`. -/
theorem always_on_unit_eval {d : Nat} (u : ReLUUnit F d) {R : F}
    (hR : le zero R) (hon : le zero (add (neg (mul R (l1Norm u.w1))) u.b1))
    (x : Fin d → F) (hx : inBox x R) :
    evalUnit u x = add (dot (fun i => mul u.w2 (u.w1 i)) x) (mul u.w2 u.b1) := by
  unfold evalUnit
  have hpre : le zero (add (dot u.w1 x) u.b1) :=
    le_trans hon (add_le_add_right (neg_l1_box_le_dot hR hx) u.b1)
  rw [relu_of_nonneg hpre, left_distrib, dot_scale_left]

/-- **Theorem 3d (ExactZeroOutput extraction soundness)**: -/
theorem zero_output_unit_eval {d : Nat} (u : ReLUUnit F d) (hv : u.w2 = zero) (x : Fin d → F) :
    evalUnit u x = zero := by
  unfold evalUnit
  rw [hv, zero_mul]

/-- **Theorem 4 (Stage-3 2-Layer Nested-ReLU Skip-Pair Exactness)**:
    For ANY `a, x : Fin d → F`, Layer-0 skip pairs `(ReLU(+x_j), ReLU(-x_j))` reconstruct
    `a · x` identically (`∑_j (a_j * ReLU(x_j) + (-a_j) * ReLU(-x_j)) = a · x`),
    and passing a Layer-1 ReLU output `h1 = ReLU(z)` through Layer-1 ReLU is exact (`ReLU(h1) = h1`). -/
theorem nested_2layer_skip_exact {d : Nat} (a x : Fin d → F) (z : F) :
    finSum (fun j => add (mul (a j) (fRelu (x j))) (mul (neg (a j)) (fRelu (neg (x j))))) = dot a x
    ∧ fRelu (fRelu z) = fRelu z := by
  constructor
  · unfold dot
    exact finSum_congr (fun j => scaled_relu_affine_pair (a j) (x j))
  · exact relu_idempotent z

end SemanticPreservation

end NeruneVerify
