import CertifiedLM.Ensemble
import Wording.Seed45Target0016HeldOut
import Wording.Seed46Target0016HeldOut
import Wording.Seed47Target0016HeldOut
import Wording.Seed48Target0016HeldOut
import Wording.Seed49Target0016HeldOut
import Wording.Seed50Target0016HeldOut
import Wording.Seed51Target0016HeldOut
import Wording.Seed52Target0016HeldOut

namespace Wording.Target0016HeldOutEnsemble
open CertifiedLM

noncomputable def pairedGain : Fin 8 → ℝ :=
  ![learningGainBits Wording.Seed45Target0016HeldOut.baselineModel Wording.Seed45Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation,
    learningGainBits Wording.Seed46Target0016HeldOut.baselineModel Wording.Seed46Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation,
    learningGainBits Wording.Seed47Target0016HeldOut.baselineModel Wording.Seed47Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation,
    learningGainBits Wording.Seed48Target0016HeldOut.baselineModel Wording.Seed48Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation,
    learningGainBits Wording.Seed49Target0016HeldOut.baselineModel Wording.Seed49Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation,
    learningGainBits Wording.Seed50Target0016HeldOut.baselineModel Wording.Seed50Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation,
    learningGainBits Wording.Seed51Target0016HeldOut.baselineModel Wording.Seed51Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation,
    learningGainBits Wording.Seed52Target0016HeldOut.baselineModel Wording.Seed52Target0016HeldOut.skylineModel Wording.Seed45Target0016HeldOut.prompt Wording.Seed45Target0016HeldOut.continuation]

def certifiedBits : Fin 8 → ℤ := ![(15), (22), (25), (20), (24), (13), (10), (17)]

theorem member_gain_at_least (i : Fin 8) :
    (certifiedBits i : ℝ) ≤ pairedGain i := by
  fin_cases i
  · exact Wording.Seed45Target0016HeldOut.target_0016_learned_bits
  · exact Wording.Seed46Target0016HeldOut.target_0016_learned_bits
  · exact Wording.Seed47Target0016HeldOut.target_0016_learned_bits
  · exact Wording.Seed48Target0016HeldOut.target_0016_learned_bits
  · exact Wording.Seed49Target0016HeldOut.target_0016_learned_bits
  · exact Wording.Seed50Target0016HeldOut.target_0016_learned_bits
  · exact Wording.Seed51Target0016HeldOut.target_0016_learned_bits
  · exact Wording.Seed52Target0016HeldOut.target_0016_learned_bits

theorem mean_gain_at_least :
    (73/4 : ℝ) ≤ (∑ i, pairedGain i) / (8 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast pairedGain certifiedBits member_gain_at_least)
  norm_num [certifiedBits, Fin.sum_univ_succ]

#print axioms mean_gain_at_least

end Wording.Target0016HeldOutEnsemble
