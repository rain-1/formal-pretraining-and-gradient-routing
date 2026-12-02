import Mathlib.Analysis.Complex.Exponential
import Mathlib.Data.Rat.Floor
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic
import Mathlib.Algebra.Order.Floor.Defs

namespace CertifiedLM

abbrev Bounds := ℚ × ℚ

def roundDown (grid x : ℚ) : ℚ := (⌊grid * x⌋ : ℚ) / grid
def roundUp (grid x : ℚ) : ℚ := (⌈grid * x⌉ : ℚ) / grid

theorem roundDown_le (grid x : ℚ) (hg : 0 < grid) : roundDown grid x ≤ x := by
  rw [roundDown, div_le_iff₀ hg, mul_comm]
  exact Int.floor_le _

theorem le_roundUp (grid x : ℚ) (hg : 0 < grid) : x ≤ roundUp grid x := by
  rw [roundUp, le_div_iff₀ hg, mul_comm]
  exact Int.le_ceil _

/-- A rational enclosure for exp(-u) for u ≥ 0. Round before powering to
keep the bases small, and after powering to keep denominator sums small. -/
def expNegBounds (u : ℚ) : Bounds :=
  let clipped := min u 32
  let lower :=
    if u ≤ 32 then roundDown 1099511627776 ((1 - roundUp 4096 clipped / 256) ^ (256 : Nat))
    else 0
  let upper :=
    roundUp 1099511627776 (((1 + roundDown 4096 clipped / 256) ^ (256 : Nat))⁻¹)
  (lower, upper)

theorem expNegBounds_sound (u : ℚ) (hu : 0 ≤ u) :
    ((expNegBounds u).1 : ℝ) ≤ Real.exp (-(u : ℝ)) ∧
      Real.exp (-(u : ℝ)) ≤ ((expNegBounds u).2 : ℝ) := by
  obtain hlo | hlo := le_or_gt u 32
  · constructor
    · rw [show (expNegBounds u).1 =
          roundDown 1099511627776 ((1 - roundUp 4096 u / 256) ^ (256 : Nat)) by
          simp [expNegBounds, hlo]]
      apply le_trans (Rat.cast_le.mpr (roundDown_le _ _ (by norm_num)))
      have hround : (roundUp 4096 u : ℝ) ≤ 32 := by
        have h : u * 4096 ≤ (32 : ℚ) * 4096 := by gcongr
        have hc : ⌈4096 * u⌉ ≤ (131072 : ℤ) := Int.ceil_le.mpr (by norm_num; linarith)
        have hr : roundUp 4096 u ≤ 32 := by
          rw [roundUp, div_le_iff₀ (by norm_num)]
          exact_mod_cast hc
        exact_mod_cast hr
      have hmon : -(roundUp 4096 u : ℝ) ≤ -(u : ℝ) := by
        have hh : u ≤ roundUp 4096 u := le_roundUp _ _ (by norm_num)
        exact neg_le_neg (Rat.cast_le.mpr hh)
      push_cast
      exact (Real.one_sub_div_pow_le_exp_neg (n := 256) (by norm_num; linarith [hround])).trans
        (Real.exp_monotone hmon)
    · simp only [expNegBounds, min_eq_left hlo]
      exact upperBound u u hu le_rfl
  · constructor
    · simp [expNegBounds, not_le.mpr hlo, (Real.exp_pos _).le]
    · simp only [expNegBounds, min_eq_right hlo.le]
      exact upperBound u 32 (by norm_num) hlo.le
where
  upperBound (u v : ℚ) (hv : 0 ≤ v) (hvu : v ≤ u) :
      Real.exp (-(u : ℝ)) ≤
        (roundUp 1099511627776 (((1 + roundDown 4096 v / 256) ^ (256 : Nat))⁻¹) : ℝ) := by
    apply le_trans _ (Rat.cast_le.mpr (le_roundUp _ _ (by norm_num)))
    have hr : 0 ≤ roundDown 4096 v := by
      apply div_nonneg _ (by norm_num)
      exact_mod_cast (Int.le_floor.mpr (by simp; positivity) : (0 : ℤ) ≤ ⌊4096 * v⌋)
    have hr' : (roundDown 4096 v : ℝ) ≤ (u : ℝ) :=
      Rat.cast_le.mpr ((roundDown_le _ _ (by norm_num)).trans hvu)
    have hbase : 0 < (1 + (roundDown 4096 v : ℝ) / 256) ^ (256 : Nat) := by
      have hh : 0 ≤ (roundDown 4096 v : ℝ) := Rat.cast_nonneg.mpr hr
      positivity
    have hr₀ : (0 : ℝ) ≤ (roundDown 4096 v : ℝ) := Rat.cast_nonneg.mpr hr
    have hexp : (1 + (roundDown 4096 v : ℝ) / 256) ^ (256 : Nat) ≤ Real.exp (u : ℝ) := by
      have hpow := Real.one_sub_div_pow_le_exp_neg (n := 256) (t := -(roundDown 4096 v : ℝ))
        (by norm_num; linarith)
      simp only [neg_div, sub_neg_eq_add, neg_neg, Nat.cast_ofNat] at hpow
      exact hpow.trans (Real.exp_monotone hr')
    push_cast
    rw [Real.exp_neg]
    exact inv_anti₀ hbase hexp

end CertifiedLM
