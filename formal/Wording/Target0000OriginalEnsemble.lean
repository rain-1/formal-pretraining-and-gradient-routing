import CertifiedLM.Ensemble
import Wording.Seed45Target0000Original
import Wording.Seed46Target0000Original
import Wording.Seed47Target0000Original
import Wording.Seed48Target0000Original
import Wording.Seed49Target0000Original
import Wording.Seed50Target0000Original
import Wording.Seed51Target0000Original
import Wording.Seed52Target0000Original

namespace Wording.Target0000OriginalEnsemble
open CertifiedLM

noncomputable def pairedGain : Fin 8 → ℝ :=
  ![learningGainBits Wording.Seed45Target0000Original.baselineModel Wording.Seed45Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation,
    learningGainBits Wording.Seed46Target0000Original.baselineModel Wording.Seed46Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation,
    learningGainBits Wording.Seed47Target0000Original.baselineModel Wording.Seed47Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation,
    learningGainBits Wording.Seed48Target0000Original.baselineModel Wording.Seed48Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation,
    learningGainBits Wording.Seed49Target0000Original.baselineModel Wording.Seed49Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation,
    learningGainBits Wording.Seed50Target0000Original.baselineModel Wording.Seed50Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation,
    learningGainBits Wording.Seed51Target0000Original.baselineModel Wording.Seed51Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation,
    learningGainBits Wording.Seed52Target0000Original.baselineModel Wording.Seed52Target0000Original.skylineModel Wording.Seed45Target0000Original.prompt Wording.Seed45Target0000Original.continuation]

def certifiedBits : Fin 8 → ℤ := ![(-4), (-4), (7), (-10), (-2), (3), (-3), (8)]

theorem member_gain_at_least (i : Fin 8) :
    (certifiedBits i : ℝ) ≤ pairedGain i := by
  fin_cases i
  · exact Wording.Seed45Target0000Original.target_0000_learned_bits
  · exact Wording.Seed46Target0000Original.target_0000_learned_bits
  · exact Wording.Seed47Target0000Original.target_0000_learned_bits
  · exact Wording.Seed48Target0000Original.target_0000_learned_bits
  · exact Wording.Seed49Target0000Original.target_0000_learned_bits
  · exact Wording.Seed50Target0000Original.target_0000_learned_bits
  · exact Wording.Seed51Target0000Original.target_0000_learned_bits
  · exact Wording.Seed52Target0000Original.target_0000_learned_bits

theorem mean_gain_at_least :
    ((-5)/8 : ℝ) ≤ (∑ i, pairedGain i) / (8 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast pairedGain certifiedBits member_gain_at_least)
  norm_num [certifiedBits, Fin.sum_univ_succ]

#print axioms mean_gain_at_least

end Wording.Target0000OriginalEnsemble
