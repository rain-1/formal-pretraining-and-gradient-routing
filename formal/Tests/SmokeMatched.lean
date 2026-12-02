import Generated.SmokeMatched
import CertifiedLM.Ensemble

namespace CertifiedLM.Tests

-- The released rational endpoints are too loose to certify one additional bit.
example :
    checkGain 41 Generated.SmokeMatched.certificate.baseline
      Generated.SmokeMatched.certificate.skyline = false := by
  decide +kernel

-- Signed values enter the finite average, including a lower bound below zero.
example :
    (-2 : ℝ) ≤ (∑ i : Fin 2, (![(-3 : ℝ), 2] : Fin 2 → ℝ) i) / 2 := by
  let bits : Fin 2 → ℤ := ![-5, 1]
  have h := finiteEnsembleGainAtLeast (![(-3 : ℝ), 2]) bits (by
    intro i
    fin_cases i <;> norm_num [bits])
  convert h using 1
  norm_num [bits, Fin.sum_univ_succ]

end CertifiedLM.Tests
