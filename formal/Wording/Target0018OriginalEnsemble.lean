import CertifiedLM.Ensemble
import Wording.Seed45Target0018Original
import Wording.Seed46Target0018Original
import Wording.Seed47Target0018Original
import Wording.Seed48Target0018Original
import Wording.Seed49Target0018Original
import Wording.Seed50Target0018Original
import Wording.Seed51Target0018Original
import Wording.Seed52Target0018Original

namespace Wording.Target0018OriginalEnsemble
open CertifiedLM

noncomputable def pairedGain : Fin 8 → ℝ :=
  ![learningGainBits Wording.Seed45Target0018Original.baselineModel Wording.Seed45Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation,
    learningGainBits Wording.Seed46Target0018Original.baselineModel Wording.Seed46Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation,
    learningGainBits Wording.Seed47Target0018Original.baselineModel Wording.Seed47Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation,
    learningGainBits Wording.Seed48Target0018Original.baselineModel Wording.Seed48Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation,
    learningGainBits Wording.Seed49Target0018Original.baselineModel Wording.Seed49Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation,
    learningGainBits Wording.Seed50Target0018Original.baselineModel Wording.Seed50Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation,
    learningGainBits Wording.Seed51Target0018Original.baselineModel Wording.Seed51Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation,
    learningGainBits Wording.Seed52Target0018Original.baselineModel Wording.Seed52Target0018Original.skylineModel Wording.Seed45Target0018Original.prompt Wording.Seed45Target0018Original.continuation]

def certifiedBits : Fin 8 → ℤ := ![(10), (15), (10), (11), (12), (13), (9), (11)]

theorem member_gain_at_least (i : Fin 8) :
    (certifiedBits i : ℝ) ≤ pairedGain i := by
  fin_cases i
  · exact Wording.Seed45Target0018Original.target_0018_learned_bits
  · exact Wording.Seed46Target0018Original.target_0018_learned_bits
  · exact Wording.Seed47Target0018Original.target_0018_learned_bits
  · exact Wording.Seed48Target0018Original.target_0018_learned_bits
  · exact Wording.Seed49Target0018Original.target_0018_learned_bits
  · exact Wording.Seed50Target0018Original.target_0018_learned_bits
  · exact Wording.Seed51Target0018Original.target_0018_learned_bits
  · exact Wording.Seed52Target0018Original.target_0018_learned_bits

theorem mean_gain_at_least :
    (91/8 : ℝ) ≤ (∑ i, pairedGain i) / (8 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast pairedGain certifiedBits member_gain_at_least)
  norm_num [certifiedBits, Fin.sum_univ_succ]

#print axioms mean_gain_at_least

end Wording.Target0018OriginalEnsemble
