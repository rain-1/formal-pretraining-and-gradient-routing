import CertifiedLM.Continuation
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace CertifiedLM

def LearningGainAtLeast (baseline skyline : LanguageModel vocab)
    (prompt continuation : List (Token vocab)) (bits : ℤ) : Prop :=
  (2 : ℝ) ^ bits * continuationProbability baseline prompt continuation ≤
    continuationProbability skyline prompt continuation

noncomputable def learningGainBits (baseline skyline : LanguageModel vocab)
    (prompt continuation : List (Token vocab)) : ℝ :=
  (Real.log (continuationProbability skyline prompt continuation) -
    Real.log (continuationProbability baseline prompt continuation)) / Real.log 2

/-- Signed bounds use exact integer powers of two, including reciprocals. -/
def checkGain (bits : ℤ) (baseline skyline : List Bounds) : Bool :=
  decide ((2 : ℚ) ^ bits * (productBounds baseline).2 ≤ (productBounds skyline).1)

structure LearningGainCertificate where
  baseline : List Bounds
  skyline : List Bounds

def checkCertificate (baseline skyline : LanguageModel vocab)
    (prompt continuation : List (Token vocab)) (bits : ℤ) (cert : LearningGainCertificate) : Bool :=
  baseline.hasVocabulary && skyline.hasVocabulary &&
  checkSteps baseline (prefixContext baseline.bos baseline.width prompt) continuation cert.baseline &&
  checkSteps skyline (prefixContext skyline.bos skyline.width prompt) continuation cert.skyline &&
  checkGain bits cert.baseline cert.skyline

theorem learningGainCertificate_sound (baseline skyline : LanguageModel vocab)
    (prompt continuation : List (Token vocab)) (bits : ℤ) (cert : LearningGainCertificate)
    (h : checkCertificate baseline skyline prompt continuation bits cert = true) :
    LearningGainAtLeast baseline skyline prompt continuation bits := by
  simp only [checkCertificate, Bool.and_eq_true_iff] at h
  obtain ⟨⟨⟨⟨_, _⟩, hb⟩, hs⟩, hg⟩ := h
  have hB := (checkSteps_sound _ _ _ _ hb).2.2
  have hS := (checkSteps_sound _ _ _ _ hs).2.1
  have hG₀ : (2 : ℚ) ^ bits * (productBounds cert.baseline).2 ≤ (productBounds cert.skyline).1 :=
    of_decide_eq_true hg
  have hG : ((2 ^ bits * (productBounds cert.baseline).2 : ℚ) : ℝ) ≤
      ((productBounds cert.skyline).1 : ℝ) := Rat.cast_le.mpr hG₀
  simp only [Rat.cast_mul, Rat.cast_zpow, Rat.cast_ofNat] at hG
  unfold LearningGainAtLeast continuationProbability
  exact (mul_le_mul_of_nonneg_left hB (by positivity)).trans (hG.trans hS)

theorem gainBits_of_ratio (baseline skyline : LanguageModel vocab)
    (prompt continuation : List (Token vocab)) (bits : ℤ)
    (hB : baseline.hasVocabulary = true) (hS : skyline.hasVocabulary = true)
    (h : LearningGainAtLeast baseline skyline prompt continuation bits) :
    (bits : ℝ) ≤ learningGainBits baseline skyline prompt continuation := by
  have hb := continuationProbability_pos baseline prompt continuation hB
  have hs := continuationProbability_pos skyline prompt continuation hS
  have hlog := Real.log_le_log (mul_pos (by positivity) hb) h
  rw [Real.log_mul (by positivity) hb.ne', Real.log_zpow] at hlog
  rw [learningGainBits, le_div_iff₀ (Real.log_pos (by norm_num))]
  linarith

end CertifiedLM
