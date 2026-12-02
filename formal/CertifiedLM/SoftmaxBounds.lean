import CertifiedLM.LanguageModel
import CertifiedLM.ExponentialBounds

namespace CertifiedLM

noncomputable def softmax (logits : List ℝ) (target : ℝ) : ℝ :=
  Real.exp target / (logits.map Real.exp).sum

private theorem sum_exp_shift (zs : List ℝ) (center : ℝ) :
    (zs.map (fun z => Real.exp (z - center))).sum = (zs.map Real.exp).sum / Real.exp center := by
  induction zs with
  | nil => simp
  | cons z zs ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih, Real.exp_sub, add_div]

theorem softmax_shift (zs : List ℝ) (target center : ℝ) :
    softmax zs target =
      Real.exp (target - center) / (zs.map (fun z => Real.exp (z - center))).sum := by
  rw [softmax, sum_exp_shift, Real.exp_sub, div_div_div_cancel_right₀ (Real.exp_pos _).ne']

private theorem sum_exp_nonneg (zs : List ℝ) : 0 ≤ (zs.map Real.exp).sum := by
  induction zs with
  | nil => simp
  | cons z zs ih => exact add_nonneg (Real.exp_pos _).le ih

theorem softmax_pos (zs : List ℝ) (target : ℝ) (hn : zs ≠ []) : 0 < softmax zs target := by
  cases zs with
  | nil => contradiction
  | cons z zs =>
      exact div_pos (Real.exp_pos _) (add_pos_of_pos_of_nonneg (Real.exp_pos _) (sum_exp_nonneg zs))

noncomputable def LanguageModel.nextProbability (model : LanguageModel vocab)
    (context : Context vocab model.width) (token : Token vocab) : ℝ :=
  let zs := model.logits context
  softmax zs (zs[token.val]?.getD 0)

private theorem fold_max_ge_init (zs : List ℚ) (a : ℚ) : a ≤ zs.foldr max a := by
  induction zs with
  | nil => exact le_rfl
  | cons z zs ih => exact ih.trans (le_max_right _ _)

private theorem fold_max_ge_member (zs : List ℚ) (a z : ℚ) (h : z ∈ zs) : z ≤ zs.foldr max a := by
  induction zs with
  | nil => simp at h
  | cons x xs ih =>
      rcases List.mem_cons.mp h with rfl | h
      · exact le_max_left _ _
      · exact (ih h).trans (le_max_right _ _)

def exponentialSums (center : ℚ) (zs : List ℚ) : Bounds :=
  let bounds := zs.map (fun z => expNegBounds (center - z))
  ((bounds.map Prod.fst).sum, (bounds.map Prod.snd).sum)

private theorem exponentialSums_sound (center : ℚ) (zs : List ℚ) (h : ∀ z ∈ zs, z ≤ center) :
    (((exponentialSums center zs).1 : ℚ) : ℝ) ≤
        ((zs.map (Rat.cast : ℚ → ℝ)).map (fun z => Real.exp (z - (center : ℝ)))).sum ∧
      ((zs.map (Rat.cast : ℚ → ℝ)).map (fun z => Real.exp (z - (center : ℝ)))).sum ≤
        (((exponentialSums center zs).2 : ℚ) : ℝ) := by
  induction zs with
  | nil => simp [exponentialSums]
  | cons z zs ih =>
      have hh := expNegBounds_sound (center - z) (sub_nonneg.mpr (h z (by simp)))
      have hs := ih (fun x hx => h x (List.mem_cons_of_mem z hx))
      simp only [List.map_cons, List.sum_cons, exponentialSums, Rat.cast_add] at hs ⊢
      have he : -((center - z : ℚ) : ℝ) = (z : ℝ) - (center : ℝ) := by push_cast; ring
      rw [he] at hh
      exact ⟨add_le_add hh.1 hs.1, add_le_add hh.2 hs.2⟩

def checkLogits (zs : List ℚ) (index : Nat) (b : Bounds) : Bool :=
  let target := zs[index]?.getD 0
  let center := zs.foldr max target
  let num := expNegBounds (center - target)
  let den := exponentialSums center zs
  decide (0 ≤ b.1 ∧ 0 < den.1 ∧ b.1 * den.2 ≤ num.1 ∧ num.2 ≤ b.2 * den.1)

def Encloses (bounds : Bounds) (value : ℝ) : Prop :=
  0 ≤ (bounds.1 : ℝ) ∧ (bounds.1 : ℝ) ≤ value ∧ value ≤ (bounds.2 : ℝ)

theorem checkLogits_sound (zs : List ℚ) (index : Nat) (b : Bounds)
    (h : checkLogits zs index b = true) :
    let rs := zs.map (Rat.cast : ℚ → ℝ)
    Encloses b (softmax rs (rs[index]?.getD 0)) := by
  let t := zs[index]?.getD 0
  let m := zs.foldr max t
  let numerator := expNegBounds (m - t)
  let denominator := exponentialSums m zs
  have heq : ((zs.map (Rat.cast : ℚ → ℝ))[index]?.getD 0) = (t : ℝ) := by
    rw [List.getElem?_map]
    cases hget : zs[index]? <;> simp [t, hget]
  change Encloses b (softmax (zs.map Rat.cast) ((zs.map Rat.cast)[index]?.getD 0))
  rw [heq, softmax_shift _ _ (m : ℝ)]
  have hnum := expNegBounds_sound (m - t) (sub_nonneg.mpr (fold_max_ge_init _ _))
  have hden := exponentialSums_sound m zs (fun z hz => fold_max_ge_member _ _ z hz)
  have hh : 0 ≤ b.1 ∧ 0 < denominator.1 ∧ b.1 * denominator.2 ≤ numerator.1 ∧
      numerator.2 ≤ b.2 * denominator.1 := of_decide_eq_true h
  have ht : -((m - t : ℚ) : ℝ) = (t : ℝ) - (m : ℝ) := by push_cast; ring
  rw [ht] at hnum
  let s := ((zs.map (Rat.cast : ℚ → ℝ)).map (fun z => Real.exp (z - (m : ℝ)))).sum
  have hpos : 0 < s := (Rat.cast_pos.mpr hh.2.1).trans_le hden.1
  have hlo : 0 ≤ (b.1 : ℝ) := Rat.cast_nonneg.mpr hh.1
  have hup : 0 ≤ (b.2 : ℝ) := by
    have hprod : 0 < (b.2 : ℝ) * (denominator.1 : ℝ) :=
      (Real.exp_pos _).trans_le (hnum.2.trans (by exact_mod_cast hh.2.2.2))
    exact le_of_lt (pos_of_mul_pos_left hprod (Rat.cast_nonneg.mpr hh.2.1.le))
  refine ⟨hlo, (le_div_iff₀ hpos).mpr ?_, (div_le_iff₀ hpos).mpr ?_⟩
  · exact (mul_le_mul_of_nonneg_left hden.2 hlo).trans
      ((by exact_mod_cast hh.2.2.1 : (b.1 : ℝ) * (denominator.2 : ℝ) ≤ (numerator.1 : ℝ)).trans hnum.1)
  · exact (hnum.2.trans
      (by exact_mod_cast hh.2.2.2 : (numerator.2 : ℝ) ≤ (b.2 : ℝ) * (denominator.1 : ℝ))).trans
      (mul_le_mul_of_nonneg_left hden.1 hup)

def checkToken (model : LanguageModel vocab) (context : Context vocab model.width)
    (token : Token vocab) (bounds : Bounds) : Bool :=
  checkLogits (model.logitsRat context) token.val bounds

theorem checkToken_sound (model : LanguageModel vocab) (context : Context vocab model.width)
    (token : Token vocab) (bounds : Bounds) (h : checkToken model context token bounds = true) :
    Encloses bounds (model.nextProbability context token) := by
  simpa only [LanguageModel.logits_eq, LanguageModel.nextProbability] using
    checkLogits_sound (model.logitsRat context) token.val bounds h

end CertifiedLM
