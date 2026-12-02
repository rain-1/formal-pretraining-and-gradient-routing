import CertifiedLM.Ensemble
import Generated.SmokeMatched
import Generated.SmokeMatchedSeed43
import Generated.SmokeMatchedSeed44

namespace Generated.SmokeEnsemble
open CertifiedLM

noncomputable def pairedGain : Fin 3 → ℝ :=
  ![learningGainBits Generated.SmokeMatched.baselineModel Generated.SmokeMatched.skylineModel Generated.SmokeMatched.prompt Generated.SmokeMatched.continuation,
    learningGainBits Generated.SmokeMatchedSeed43.baselineModel Generated.SmokeMatchedSeed43.skylineModel Generated.SmokeMatched.prompt Generated.SmokeMatched.continuation,
    learningGainBits Generated.SmokeMatchedSeed44.baselineModel Generated.SmokeMatchedSeed44.skylineModel Generated.SmokeMatched.prompt Generated.SmokeMatched.continuation]

def certifiedBits : Fin 3 → ℤ := ![(40), (44), (36)]

theorem member_gain_at_least (i : Fin 3) :
    (certifiedBits i : ℝ) ≤ pairedGain i := by
  fin_cases i
  · exact Generated.SmokeMatched.target_0017_learned_bits
  · exact Generated.SmokeMatchedSeed43.target_0017_learned_bits
  · exact Generated.SmokeMatchedSeed44.target_0017_learned_bits

theorem mean_gain_at_least :
    (40 : ℝ) ≤ (∑ i, pairedGain i) / (3 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast pairedGain certifiedBits member_gain_at_least)
  norm_num [certifiedBits, Fin.sum_univ_succ]

#print axioms mean_gain_at_least

end Generated.SmokeEnsemble
