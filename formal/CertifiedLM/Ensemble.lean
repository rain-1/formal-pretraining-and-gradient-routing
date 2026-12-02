import CertifiedLM.LearningGain

namespace CertifiedLM

/-- Aggregate one signed lower bound for every member of a finite ensemble. -/
theorem finiteEnsembleGainAtLeast {n : Nat} (gain : Fin n → ℝ) (bits : Fin n → ℤ)
    (h : ∀ i, (bits i : ℝ) ≤ gain i) :
    (∑ i, (bits i : ℝ)) / (n : ℝ) ≤ (∑ i, gain i) / (n : ℝ) := by
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg _)

end CertifiedLM
