import Mathlib.Analysis.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.Block
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity

/-!
Ridge regression kept as a square root, `src/estimation/square_root_ridge.elisa`.

A learner keeps an upper triangle `R` with a positive diagonal and transformed targets `Z`. They stand for the normal
equations `(RᵀR) W = RᵀZ`. This file proves, in exact arithmetic, that merging two learners gives the very state that one
learner has after all their rows, whatever the order and the grouping of the merges, and that a prior shared out among
learners counts once however the rows are cut. Rounding is outside of it.
-/
namespace ElisaLearn.RidgeMerging

open Matrix

variable {n k : ℕ}

/-- What a learner keeps of `n` features and `k` responses. -/
@[ext]
structure State (n k : ℕ) where
  upper : Matrix (Fin n) (Fin n) ℝ
  targets : Matrix (Fin n) (Fin k) ℝ

namespace State

/-- What `SquareRootRidge.validate` asks for: an upper triangle with a positive diagonal. -/
def Valid (s : State n k) : Prop := s.upper.BlockTriangular id ∧ ∀ i, 0 < s.upper i i

/-- The left side of the normal equations: the penalty and the features' products. -/
def gram (s : State n k) : Matrix (Fin n) (Fin n) ℝ := s.upperᵀ * s.upper

/-- Their right side: the products of features and responses. -/
def moment (s : State n k) : Matrix (Fin n) (Fin k) ℝ := s.upperᵀ * s.targets

end State

theorem isUnit_det {s : State n k} (valid : s.Valid) : IsUnit s.upper.det := by
  rw [det_of_isUpperTriangular valid.1]
  exact (Finset.prod_pos fun i _ => valid.2 i).ne'.isUnit

/-- An orthogonal upper triangle with a positive diagonal is the identity. -/
theorem eq_one_of_orthogonal {U : Matrix (Fin n) (Fin n) ℝ} (upper : U.BlockTriangular id) (positive : ∀ i, 0 < U i i)
    (orthogonal : Uᵀ * U = 1) : U = 1 := by
  have : Invertible U := invertibleOfLeftInverse U Uᵀ orthogonal
  have lower : Uᵀ.BlockTriangular id := by
    have := blockTriangular_inv_of_blockTriangular upper
    rwa [inv_eq_left_inv orthogonal] at this
  have off : ∀ i j, i ≠ j → U i j = 0 := by
    intro i j apart
    rcases lt_or_gt_of_ne apart with less | more
    · exact lower less
    · exact upper more
  ext i j
  by_cases same : i = j
  · subst same
    have square := congrFun (congrFun orthogonal i) i
    rw [mul_apply, Finset.sum_eq_single i (fun l _ apart => by simp [off l i apart]) (by simp)] at square
    simp only [transpose_apply, one_apply_eq] at square ⊢
    nlinarith [positive i]
  · rw [off i j same, one_apply_ne same]

/-- The normal equations determine the state, so that two learners with the same ones have the same numbers. -/
theorem eq_of_normal_equations {s t : State n k} (left : s.Valid) (right : t.Valid) (gram : s.gram = t.gram)
    (moment : s.moment = t.moment) : s = t := by
  have unit := isUnit_det right
  have : Invertible t.upper := invertibleOfIsUnitDet _ unit
  have inverse : t.upper⁻¹.BlockTriangular id := blockTriangular_inv_of_blockTriangular right.1
  have triangular : (s.upper * t.upper⁻¹).BlockTriangular id := left.1.mul inverse
  have back : s.upper * t.upper⁻¹ * t.upper = s.upper := nonsing_inv_mul_cancel_right _ _ unit
  have diagonal : ∀ i, (s.upper * t.upper⁻¹) i i * t.upper i i = s.upper i i := by
    intro i
    have entry := congrFun (congrFun back i) i
    rwa [mul_apply, Finset.sum_eq_single i] at entry
    · intro j _ apart
      rcases lt_or_gt_of_ne apart with less | more
      · rw [triangular less, zero_mul]
      · rw [right.1 more, mul_zero]
    · simp
  have positive : ∀ i, 0 < (s.upper * t.upper⁻¹) i i := fun i =>
    pos_of_mul_pos_left (by rw [diagonal i]; exact left.2 i) (right.2 i).le
  have orthogonal : (s.upper * t.upper⁻¹)ᵀ * (s.upper * t.upper⁻¹) = 1 := by
    have products : s.upperᵀ * s.upper = t.upperᵀ * t.upper := gram
    calc (s.upper * t.upper⁻¹)ᵀ * (s.upper * t.upper⁻¹)
        = t.upper⁻¹ᵀ * (s.upperᵀ * s.upper) * t.upper⁻¹ := by simp only [transpose_mul, Matrix.mul_assoc]
      _ = (t.upper * t.upper⁻¹)ᵀ * (t.upper * t.upper⁻¹) := by
          rw [products]; simp only [transpose_mul, Matrix.mul_assoc]
      _ = 1 := by rw [mul_nonsing_inv _ unit]; simp
  have same : s.upper = t.upper := by
    rw [← back, eq_one_of_orthogonal triangular positive orthogonal, Matrix.one_mul]
  have targets : s.targets = t.targets := by
    have products : s.upperᵀ * s.targets = t.upperᵀ * t.targets := moment
    rw [same] at products
    have unit' : IsUnit t.upperᵀ.det := by rwa [det_transpose]
    calc s.targets = t.upperᵀ⁻¹ * (t.upperᵀ * s.targets) := (nonsing_inv_mul_cancel_left _ _ unit').symm
      _ = t.targets := by rw [products, nonsing_inv_mul_cancel_left _ _ unit']
  exact State.ext same targets

/-- `R W = Z`, which `SquareRootRidge.coefficients` solves, has the solution of the normal equations. -/
theorem solves_iff {s : State n k} (valid : s.Valid) (W : Matrix (Fin n) (Fin k) ℝ) :
    s.upper * W = s.targets ↔ s.gram * W = s.moment := by
  have unit : IsUnit s.upperᵀ.det := by rw [det_transpose]; exact isUnit_det valid
  constructor
  · intro solved
    rw [State.gram, State.moment, Matrix.mul_assoc, solved]
  · intro solved
    rw [State.gram, State.moment, Matrix.mul_assoc] at solved
    have := congrArg (s.upperᵀ⁻¹ * ·) solved
    simpa only [nonsing_inv_mul_cancel_left _ _ unit] using this

/-! ### One step of the code -/

/-- `SquareRootRidge.rotate` keeps the products of any two columns, the kept row and the incoming one taken together. -/
theorem rotate_keeps_products {c s : ℝ} (unit : c ^ 2 + s ^ 2 = 1) (kept incoming kept' incoming' : ℝ) :
    (c * kept + s * incoming) * (c * kept' + s * incoming') + (c * incoming - s * kept) * (c * incoming' - s * kept') =
      kept * kept' + incoming * incoming' := by
  linear_combination (kept * kept' + incoming * incoming') * unit

/-- The angle that `append_rows` takes is one, clears the incoming entry, and leaves a positive diagonal. -/
theorem rotation_clears {d x : ℝ} (positive : 0 < d) :
    let length := √(d ^ 2 + x ^ 2)
    (d / length) ^ 2 + (x / length) ^ 2 = 1 ∧ d / length * x - x / length * d = 0 ∧
      d / length * d + x / length * x = length ∧ 0 < length := by
  intro length
  have inside : 0 < d ^ 2 + x ^ 2 := by positivity
  have above : 0 < length := Real.sqrt_pos.2 inside
  have square : length ^ 2 = d ^ 2 + x ^ 2 := Real.sq_sqrt inside.le
  refine ⟨?_, by ring, ?_, above⟩
  · rw [div_pow, div_pow, ← add_div, ← square, div_self (pow_pos above 2).ne']
  · field_simp
    linarith

/-- `after` is what `before` becomes by taking in the rows `X` and `Y`: any orthogonal change of the stacked rows whose lower
part is zero in the features, by rotations as in `append_rows` or by reflections as in `factor_panel`. -/
def TakesIn {m : Type*} [Fintype m] [DecidableEq m] (before : State n k) (X : Matrix m (Fin n) ℝ) (Y : Matrix m (Fin k) ℝ)
    (after : State n k) : Prop :=
  after.Valid ∧ ∃ (Q : Matrix (Fin n ⊕ m) (Fin n ⊕ m) ℝ) (rest : Matrix m (Fin k) ℝ), Qᵀ * Q = 1 ∧
    Q * fromRows before.upper X = fromRows after.upper 0 ∧ Q * fromRows before.targets Y = fromRows after.targets rest

/-- Such a change adds the rows' products to the normal equations. -/
theorem TakesIn.normal_equations {m : Type*} [Fintype m] [DecidableEq m] {before after : State n k} {X : Matrix m (Fin n) ℝ}
    {Y : Matrix m (Fin k) ℝ} (taken : TakesIn before X Y after) :
    after.gram = before.gram + Xᵀ * X ∧ after.moment = before.moment + Xᵀ * Y := by
  obtain ⟨_, Q, rest, orthogonal, features, responses⟩ := taken
  have keeps : ∀ {l : ℕ} (A : Matrix (Fin n ⊕ m) (Fin n) ℝ) (B : Matrix (Fin n ⊕ m) (Fin l) ℝ),
      (Q * A)ᵀ * (Q * B) = Aᵀ * B := by
    intro l A B
    rw [transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Qᵀ, orthogonal, Matrix.one_mul]
  constructor
  · have := keeps (fromRows before.upper X) (fromRows before.upper X)
    rw [features] at this
    simpa [State.gram, transpose_fromRows, fromCols_mul_fromRows] using this
  · have := keeps (fromRows before.upper X) (fromRows before.targets Y)
    rw [features, responses] at this
    simpa [State.moment, transpose_fromRows, fromCols_mul_fromRows] using this

/-! ### Merging -/

/-- `SquareRootRidge.merge` takes in the other factor's rows as if they were observations. -/
def Merges (left right merged : State n k) : Prop := TakesIn left right.upper right.targets merged

/-- Merging adds the normal equations. -/
theorem Merges.normal_equations {left right merged : State n k} (merges : Merges left right merged) :
    merged.gram = left.gram + right.gram ∧ merged.moment = left.moment + right.moment :=
  TakesIn.normal_equations merges

/-- Merging the factors of two sets of rows gives the factor of all the rows: the same numbers that one learner has which
begins with the first learner's prior and takes in both sets, if the second learner began with nothing but its rows. -/
theorem merged_is_factor_of_all_rows {m₁ m₂ : Type*} [Fintype m₁] [Fintype m₂] [DecidableEq m₁] [DecidableEq m₂] {prior one other merged whole : State n k}
    {X₁ : Matrix m₁ (Fin n) ℝ} {Y₁ : Matrix m₁ (Fin k) ℝ} {X₂ : Matrix m₂ (Fin n) ℝ} {Y₂ : Matrix m₂ (Fin k) ℝ}
    (first : TakesIn prior X₁ Y₁ one) (gram : other.gram = X₂ᵀ * X₂) (moment : other.moment = X₂ᵀ * Y₂)
    (merges : Merges one other merged) (all : TakesIn prior (fromRows X₁ X₂) (fromRows Y₁ Y₂) whole) : merged = whole := by
  obtain ⟨mergedGram, mergedMoment⟩ := merges.normal_equations
  obtain ⟨oneGram, oneMoment⟩ := first.normal_equations
  obtain ⟨wholeGram, wholeMoment⟩ := all.normal_equations
  apply eq_of_normal_equations merges.1 all.1
  · rw [mergedGram, oneGram, gram, wholeGram, transpose_fromRows, fromCols_mul_fromRows, add_assoc]
  · rw [mergedMoment, oneMoment, moment, wholeMoment, transpose_fromRows, fromCols_mul_fromRows, add_assoc]

/-- What some learners come to when they are merged two at a time, in any order and grouping. -/
inductive Reduces : List (State n k) → State n k → Prop
  | alone {s : State n k} (valid : s.Valid) : Reduces [s] s
  | pair {these those : List (State n k)} {left right merged : State n k} (first : Reduces these left)
      (second : Reduces those right) (merges : Merges left right merged) : Reduces (these ++ those) merged

theorem Reduces.valid {states : List (State n k)} {merged : State n k} (reduces : Reduces states merged) : merged.Valid := by
  cases reduces with
  | alone valid => exact valid
  | pair _ _ merges => exact merges.1

/-- The normal equations of a reduction are the sums of all learners'. -/
theorem Reduces.normal_equations {states : List (State n k)} {merged : State n k} (reduces : Reduces states merged) :
    merged.gram = (states.map State.gram).sum ∧ merged.moment = (states.map State.moment).sum := by
  induction reduces with
  | alone _ => simp
  | pair _ _ merges first second =>
    obtain ⟨gram, moment⟩ := merges.normal_equations
    simp [gram, moment, first.1, first.2, second.1, second.2]

/-- The order and the grouping of the merges do not matter. -/
theorem reduction_is_unique {these those : List (State n k)} {one other : State n k} (first : Reduces these one)
    (second : Reduces those other) (same : these.Perm those) : one = other := by
  apply eq_of_normal_equations first.valid second.valid
  · rw [first.normal_equations.1, second.normal_equations.1, (same.map State.gram).sum_eq]
  · rw [first.normal_equations.2, second.normal_equations.2, (same.map State.moment).sum_eq]

/-! ### The prior -/

/-- `SquareRootRidge.share_prior`: one of `p` equal shares of a prior. -/
noncomputable def share (prior : State n k) (p : ℕ) : State n k :=
  ⟨(1 / √(p : ℝ)) • prior.upper, (1 / √(p : ℝ)) • prior.targets⟩

theorem share_valid {prior : State n k} (valid : prior.Valid) {p : ℕ} (some : 0 < p) : (share prior p).Valid := by
  have scale : 0 < 1 / √(p : ℝ) := by positivity
  refine ⟨fun i j less => ?_, fun i => ?_⟩
  · simp [share, valid.1 less]
  · simpa [share] using mul_pos scale (valid.2 i)

theorem share_normal_equations (prior : State n k) {p : ℕ} (some : 0 < p) :
    (p : ℝ) • (share prior p).gram = prior.gram ∧ (p : ℝ) • (share prior p).moment = prior.moment := by
  have scale : (p : ℝ) * (1 / √(p : ℝ) * (1 / √(p : ℝ))) = 1 := by
    have : (0 : ℝ) < p := by exact_mod_cast some
    rw [div_mul_div_comm, Real.mul_self_sqrt this.le]
    field_simp
  constructor <;>
    simp only [share, State.gram, State.moment, transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, scale, one_smul]

/-- The rows that a cut gives to learner `i`. -/
def part {m : Type*} {l p : ℕ} (cut : m → Fin p) (A : Matrix m (Fin l) ℝ) (i : Fin p) : Matrix {r // cut r = i} (Fin l) ℝ :=
  A.submatrix Subtype.val id

/-- The products of all rows are the sums of the parts', each row being in just one. A part may be empty. -/
theorem sum_parts {m : Type*} [Fintype m] [DecidableEq m] {l p : ℕ} (cut : m → Fin p) (A : Matrix m (Fin n) ℝ) (B : Matrix m (Fin l) ℝ) :
    ∑ i, (part cut A i)ᵀ * part cut B i = Aᵀ * B := by
  ext a b
  simp only [Matrix.sum_apply, mul_apply, transpose_apply, part, submatrix_apply, id_eq]
  exact Fintype.sum_fiberwise cut fun r => A r a * B r b

/-- The prior counts once however the rows are cut: learners that begin with a share each, take in their own rows and are
merged in any order end with the very state of one learner that began with the whole prior and took in all rows. -/
theorem prior_counts_once {m : Type*} [Fintype m] [DecidableEq m] {p : ℕ} (some : 0 < p) {prior whole merged : State n k} (cut : m → Fin p)
    {X : Matrix m (Fin n) ℝ} {Y : Matrix m (Fin k) ℝ} {learners : Fin p → State n k} {order : List (State n k)}
    (learned : ∀ i, TakesIn (share prior p) (part cut X i) (part cut Y i) (learners i))
    (every : order.Perm (List.ofFn learners)) (reduces : Reduces order merged) (all : TakesIn prior X Y whole) :
    merged = whole := by
  obtain ⟨shareGram, shareMoment⟩ := share_normal_equations prior some
  obtain ⟨wholeGram, wholeMoment⟩ := all.normal_equations
  apply eq_of_normal_equations reduces.valid all.1
  · rw [reduces.normal_equations.1, (every.map State.gram).sum_eq, List.map_ofFn, List.sum_ofFn, wholeGram, ← shareGram,
      ← sum_parts cut X X]
    simp [fun i => (learned i).normal_equations.1, Finset.sum_add_distrib, Nat.cast_smul_eq_nsmul]
  · rw [reduces.normal_equations.2, (every.map State.moment).sum_eq, List.map_ofFn, List.sum_ofFn, wholeMoment, ← shareMoment,
      ← sum_parts cut X Y]
    simp [fun i => (learned i).normal_equations.2, Finset.sum_add_distrib, Nat.cast_smul_eq_nsmul]

end ElisaLearn.RidgeMerging
