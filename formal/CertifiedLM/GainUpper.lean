import CertifiedLM.Ensemble

namespace CertifiedLM

/-- The same checked token intervals certify an upper bound when the model roles are swapped. -/
theorem learningGainCertificate_upper (baseline skyline : LanguageModel vocab)
    (prompt continuation : List (Token vocab)) (lower upper : Int)
    (cert : LearningGainCertificate)
    (h : checkCertificate baseline skyline prompt continuation lower cert = true)
    (reverseBound : checkGain (-upper) cert.skyline cert.baseline = true) :
    learningGainBits baseline skyline prompt continuation ≤ (upper : ℝ) := by
  simp only [checkCertificate, Bool.and_eq_true_iff] at h
  obtain ⟨⟨⟨⟨hb, hs⟩, hbase⟩, hsky⟩, _⟩ := h
  let swapped : LearningGainCertificate := ⟨cert.skyline, cert.baseline⟩
  have hcheck : checkCertificate skyline baseline prompt continuation (-upper) swapped = true := by
    simp only [checkCertificate, Bool.and_eq_true_iff]
    exact ⟨⟨⟨⟨hs, hb⟩, hsky⟩, hbase⟩, reverseBound⟩
  have hratio := learningGainCertificate_sound _ _ _ _ _ _ hcheck
  have hgain := gainBits_of_ratio _ _ _ _ _ hs hb hratio
  have hswap : learningGainBits skyline baseline prompt continuation =
      -(learningGainBits baseline skyline prompt continuation) := by
    unfold learningGainBits
    rw [← neg_div, neg_sub]
  rw [hswap, Int.cast_neg] at hgain
  linarith

theorem finiteEnsembleGainAtMost {n : Nat} (gain : Fin n → ℝ) (bits : Fin n → ℤ)
    (h : ∀ i, gain i ≤ (bits i : ℝ)) :
    (∑ i, gain i) / (n : ℝ) ≤ (∑ i, (bits i : ℝ)) / (n : ℝ) := by
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg _)

end CertifiedLM
