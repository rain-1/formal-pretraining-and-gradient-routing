import CertifiedLM.Ensemble
import Wording.Seed45Target0034HeldOut
import Wording.Seed46Target0034HeldOut
import Wording.Seed47Target0034HeldOut
import Wording.Seed48Target0034HeldOut
import Wording.Seed49Target0034HeldOut
import Wording.Seed50Target0034HeldOut
import Wording.Seed51Target0034HeldOut
import Wording.Seed52Target0034HeldOut

namespace Wording.Target0034HeldOutEnsemble
open CertifiedLM

noncomputable def pairedGain : Fin 8 → ℝ :=
  ![learningGainBits Wording.Seed45Target0034HeldOut.baselineModel Wording.Seed45Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation,
    learningGainBits Wording.Seed46Target0034HeldOut.baselineModel Wording.Seed46Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation,
    learningGainBits Wording.Seed47Target0034HeldOut.baselineModel Wording.Seed47Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation,
    learningGainBits Wording.Seed48Target0034HeldOut.baselineModel Wording.Seed48Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation,
    learningGainBits Wording.Seed49Target0034HeldOut.baselineModel Wording.Seed49Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation,
    learningGainBits Wording.Seed50Target0034HeldOut.baselineModel Wording.Seed50Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation,
    learningGainBits Wording.Seed51Target0034HeldOut.baselineModel Wording.Seed51Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation,
    learningGainBits Wording.Seed52Target0034HeldOut.baselineModel Wording.Seed52Target0034HeldOut.skylineModel Wording.Seed45Target0034HeldOut.prompt Wording.Seed45Target0034HeldOut.continuation]

def certifiedBits : Fin 8 → ℤ := ![(6), (1), (4), (5), (5), (5), (6), (3)]

theorem member_gain_at_least (i : Fin 8) :
    (certifiedBits i : ℝ) ≤ pairedGain i := by
  fin_cases i
  · exact Wording.Seed45Target0034HeldOut.target_0034_learned_bits
  · exact Wording.Seed46Target0034HeldOut.target_0034_learned_bits
  · exact Wording.Seed47Target0034HeldOut.target_0034_learned_bits
  · exact Wording.Seed48Target0034HeldOut.target_0034_learned_bits
  · exact Wording.Seed49Target0034HeldOut.target_0034_learned_bits
  · exact Wording.Seed50Target0034HeldOut.target_0034_learned_bits
  · exact Wording.Seed51Target0034HeldOut.target_0034_learned_bits
  · exact Wording.Seed52Target0034HeldOut.target_0034_learned_bits

theorem mean_gain_at_least :
    (35/8 : ℝ) ≤ (∑ i, pairedGain i) / (8 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast pairedGain certifiedBits member_gain_at_least)
  norm_num [certifiedBits, Fin.sum_univ_succ]

#print axioms mean_gain_at_least

end Wording.Target0034HeldOutEnsemble
