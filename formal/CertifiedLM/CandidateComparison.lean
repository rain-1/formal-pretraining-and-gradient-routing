import CertifiedLM.LearningGain

namespace CertifiedLM

/-- Reuse the candidate sides of two checked certificates to compare their absolute
continuation likelihoods. The original filtered references may be different. -/
theorem candidate_comparison_bits {base₁ candidate₁ base₂ candidate₂ : LanguageModel vocab}
    {prompt continuation : List (Token vocab)} {bits₁ bits₂ contrast : Int}
    {cert₁ cert₂ : LearningGainCertificate}
    (first : checkCertificate base₁ candidate₁ prompt continuation bits₁ cert₁ = true)
    (second : checkCertificate base₂ candidate₂ prompt continuation bits₂ cert₂ = true)
    (compare : checkGain contrast cert₁.skyline cert₂.skyline = true) :
    (contrast : ℝ) ≤ learningGainBits candidate₁ candidate₂ prompt continuation := by
  simp only [checkCertificate, Bool.and_eq_true_iff] at first second
  obtain ⟨⟨⟨⟨_, h₁⟩, _⟩, steps₁⟩, _⟩ := first
  obtain ⟨⟨⟨⟨_, h₂⟩, _⟩, steps₂⟩, _⟩ := second
  have h : checkCertificate candidate₁ candidate₂ prompt continuation contrast
      ⟨cert₁.skyline, cert₂.skyline⟩ = true := by
    simp only [checkCertificate, Bool.and_eq_true_iff]
    exact ⟨⟨⟨⟨h₁, h₂⟩, steps₁⟩, steps₂⟩, compare⟩
  exact gainBits_of_ratio _ _ _ _ _ h₁ h₂ (learningGainCertificate_sound _ _ _ _ _ _ h)

end CertifiedLM
