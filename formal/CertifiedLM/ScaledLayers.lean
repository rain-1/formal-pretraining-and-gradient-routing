import CertifiedLM.LanguageModel
import Mathlib.Tactic

namespace CertifiedLM

open CertifiedMNIST

/-- A vector represented by integer numerators and a shared positive denominator. -/
def unscale (den : Nat) (values : List Int) : List ℚ :=
  values.map fun (value : Int) => (value : ℚ) / (den : ℚ)

structure IntegerRow where
  weights : List Int
  bias : Int

def IntegerRow.toAffine (den : Nat) (row : IntegerRow) : Affine :=
  ⟨unscale den row.weights, (row.bias : ℚ) / (den : ℚ)⟩

/-- Absorb the input scale into the output denominator and bias numerator. -/
def integerLayer (inDen : Nat) (rows : List IntegerRow) (x : List Int) : List Int :=
  rows.map fun row => row.bias * (inDen : Int) + dot row.weights x

def integerHidden (inDen : Nat) (rows : List IntegerRow) (x : List Int) : List Int :=
  (integerLayer inDen rows x).map (max 0)

private theorem scaled_dot (a b : Nat) (ws xs : List Int) :
    dot (unscale a ws) (unscale b xs) = (dot ws xs : Int) / ((a : ℚ) * (b : ℚ)) := by
  induction ws generalizing xs with
  | nil => simp [unscale, dot]
  | cons w ws ih =>
      cases xs with
      | nil => simp [unscale, dot]
      | cons x xs =>
          simp only [unscale, List.map_cons, dot, Int.cast_add, Int.cast_mul] at ih ⊢
          rw [ih, div_mul_div_comm, add_div]

theorem affineLayerRat_scaled (weightDen inDen : Nat) (rows : List IntegerRow) (x : List Int)
    (hin : 0 < inDen) :
    affineLayerRat (rows.map (IntegerRow.toAffine weightDen)) (unscale inDen x) =
      unscale (weightDen * inDen) (integerLayer inDen rows x) := by
  simp only [affineLayerRat, integerLayer, unscale, List.map_map, Function.comp_def]
  apply List.map_congr_left
  intro row _
  simp only [IntegerRow.toAffine, Affine.evalRat, Int.cast_add, Int.cast_mul,
    Int.cast_natCast, Nat.cast_mul]
  change _ + dot (unscale weightDen row.weights) (unscale inDen x) = _
  rw [scaled_dot, add_div]
  have hn : (inDen : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hin.ne'
  rw [mul_div_mul_right _ _ hn]

private theorem unscale_relu (den : Nat) (values : List Int) :
    (unscale den values).map (max 0) = unscale den (values.map (max 0)) := by
  simp only [unscale, List.map_map, Function.comp_def, Int.cast_max, Int.cast_zero]
  apply List.map_congr_left
  intro x _
  have h := max_div_div_right (a := (0 : ℚ)) (b := (x : ℚ)) (Nat.cast_nonneg den)
  simpa only [zero_div] using h

theorem hiddenLayerRat_scaled (weightDen inDen : Nat) (rows : List IntegerRow) (x : List Int)
    (hin : 0 < inDen) :
    hiddenLayerRat (rows.map (IntegerRow.toAffine weightDen)) (unscale inDen x) =
      unscale (weightDen * inDen) (integerHidden inDen rows x) := by
  rw [hiddenLayerRat, affineLayerRat_scaled _ _ _ _ hin, unscale_relu, integerHidden]

theorem input_scaled (model : LanguageModel vocab)
    (context : Context vocab model.width) (den : Nat) (embedding : List (List Int))
    (hemb : model.embedding = embedding.map (unscale den)) :
    model.input context =
      unscale den (context.val.flatMap fun token => embedding[token.val]?.getD []) := by
  rw [LanguageModel.input, hemb]
  simp only [unscale, List.map_flatMap, List.getElem?_map]
  apply List.flatMap_congr
  intro token _
  cases embedding[token.val]? <;> simp [unscale]

end CertifiedLM
