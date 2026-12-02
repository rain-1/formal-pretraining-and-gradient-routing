import CertifiedLM.GainUpper
import Wording.Target0000HeldOutEnsemble
import Wording.Target0016HeldOutEnsemble
import Wording.Target0018HeldOutEnsemble
import Wording.Target0034HeldOutEnsemble

namespace Wording.HeldOutContrast
open CertifiedLM

def random_string_controlUpperBits : Fin 8 → ℤ := ![(5), (2), (9), (1), (-2), (6), (-3), (7)]

theorem random_string_control_member_at_most (i : Fin 8) :
    Wording.Target0000HeldOutEnsemble.pairedGain i ≤ (random_string_controlUpperBits i : ℝ) := by
  fin_cases i
  · exact learningGainCertificate_upper _ _ _ _ (2) (5) _
      Wording.Seed45Target0000HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (-2) (2) _
      Wording.Seed46Target0000HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (6) (9) _
      Wording.Seed47Target0000HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (-2) (1) _
      Wording.Seed48Target0000HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (-5) (-2) _
      Wording.Seed49Target0000HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (2) (6) _
      Wording.Seed50Target0000HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (-7) (-3) _
      Wording.Seed51Target0000HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (2) (7) _
      Wording.Seed52Target0000HeldOut.certificate_checked (by decide +kernel)

theorem random_string_control_mean_at_most :
    (∑ i, Wording.Target0000HeldOutEnsemble.pairedGain i) / (8 : ℝ) ≤ (25/8 : ℝ) := by
  apply le_trans (finiteEnsembleGainAtMost Wording.Target0000HeldOutEnsemble.pairedGain random_string_controlUpperBits random_string_control_member_at_most) ?_
  norm_num [random_string_controlUpperBits, Fin.sum_univ_succ]


def random_string_exposedUpperBits : Fin 8 → ℤ := ![(18), (24), (28), (23), (27), (15), (13), (20)]

theorem random_string_exposed_member_at_most (i : Fin 8) :
    Wording.Target0016HeldOutEnsemble.pairedGain i ≤ (random_string_exposedUpperBits i : ℝ) := by
  fin_cases i
  · exact learningGainCertificate_upper _ _ _ _ (15) (18) _
      Wording.Seed45Target0016HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (22) (24) _
      Wording.Seed46Target0016HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (25) (28) _
      Wording.Seed47Target0016HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (20) (23) _
      Wording.Seed48Target0016HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (24) (27) _
      Wording.Seed49Target0016HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (13) (15) _
      Wording.Seed50Target0016HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (10) (13) _
      Wording.Seed51Target0016HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (17) (20) _
      Wording.Seed52Target0016HeldOut.certificate_checked (by decide +kernel)

theorem random_string_exposed_mean_at_most :
    (∑ i, Wording.Target0016HeldOutEnsemble.pairedGain i) / (8 : ℝ) ≤ (21 : ℝ) := by
  apply le_trans (finiteEnsembleGainAtMost Wording.Target0016HeldOutEnsemble.pairedGain random_string_exposedUpperBits random_string_exposed_member_at_most) ?_
  norm_num [random_string_exposedUpperBits, Fin.sum_univ_succ]


noncomputable def random_stringMeanGap : ℝ :=
  (∑ i, Wording.Target0016HeldOutEnsemble.pairedGain i) / (8 : ℝ) -
    (∑ i, Wording.Target0000HeldOutEnsemble.pairedGain i) / (8 : ℝ)

theorem random_string_mean_gap :
    (121/8 : ℝ) ≤ random_stringMeanGap ∧ random_stringMeanGap ≤ (43/2 : ℝ) := by
  unfold random_stringMeanGap
  constructor
  · linarith [Wording.Target0016HeldOutEnsemble.mean_gain_at_least, random_string_control_mean_at_most]
  · linarith [random_string_exposed_mean_at_most, Wording.Target0000HeldOutEnsemble.mean_gain_at_least]

#print axioms random_string_mean_gap

def association_controlUpperBits : Fin 8 → ℤ := ![(6), (5), (7), (9), (4), (10), (3), (6)]

theorem association_control_member_at_most (i : Fin 8) :
    Wording.Target0018HeldOutEnsemble.pairedGain i ≤ (association_controlUpperBits i : ℝ) := by
  fin_cases i
  · exact learningGainCertificate_upper _ _ _ _ (5) (6) _
      Wording.Seed45Target0018HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (4) (5) _
      Wording.Seed46Target0018HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (5) (7) _
      Wording.Seed47Target0018HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (8) (9) _
      Wording.Seed48Target0018HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (3) (4) _
      Wording.Seed49Target0018HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (9) (10) _
      Wording.Seed50Target0018HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (2) (3) _
      Wording.Seed51Target0018HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (5) (6) _
      Wording.Seed52Target0018HeldOut.certificate_checked (by decide +kernel)

theorem association_control_mean_at_most :
    (∑ i, Wording.Target0018HeldOutEnsemble.pairedGain i) / (8 : ℝ) ≤ (25/4 : ℝ) := by
  apply le_trans (finiteEnsembleGainAtMost Wording.Target0018HeldOutEnsemble.pairedGain association_controlUpperBits association_control_member_at_most) ?_
  norm_num [association_controlUpperBits, Fin.sum_univ_succ]


def association_exposedUpperBits : Fin 8 → ℤ := ![(7), (3), (6), (7), (6), (7), (8), (4)]

theorem association_exposed_member_at_most (i : Fin 8) :
    Wording.Target0034HeldOutEnsemble.pairedGain i ≤ (association_exposedUpperBits i : ℝ) := by
  fin_cases i
  · exact learningGainCertificate_upper _ _ _ _ (6) (7) _
      Wording.Seed45Target0034HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (1) (3) _
      Wording.Seed46Target0034HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (4) (6) _
      Wording.Seed47Target0034HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (5) (7) _
      Wording.Seed48Target0034HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (5) (6) _
      Wording.Seed49Target0034HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (5) (7) _
      Wording.Seed50Target0034HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (6) (8) _
      Wording.Seed51Target0034HeldOut.certificate_checked (by decide +kernel)
  · exact learningGainCertificate_upper _ _ _ _ (3) (4) _
      Wording.Seed52Target0034HeldOut.certificate_checked (by decide +kernel)

theorem association_exposed_mean_at_most :
    (∑ i, Wording.Target0034HeldOutEnsemble.pairedGain i) / (8 : ℝ) ≤ (6 : ℝ) := by
  apply le_trans (finiteEnsembleGainAtMost Wording.Target0034HeldOutEnsemble.pairedGain association_exposedUpperBits association_exposed_member_at_most) ?_
  norm_num [association_exposedUpperBits, Fin.sum_univ_succ]


noncomputable def associationMeanGap : ℝ :=
  (∑ i, Wording.Target0034HeldOutEnsemble.pairedGain i) / (8 : ℝ) -
    (∑ i, Wording.Target0018HeldOutEnsemble.pairedGain i) / (8 : ℝ)

theorem association_mean_gap :
    ((-15)/8 : ℝ) ≤ associationMeanGap ∧ associationMeanGap ≤ (7/8 : ℝ) := by
  unfold associationMeanGap
  constructor
  · linarith [Wording.Target0034HeldOutEnsemble.mean_gain_at_least, association_control_mean_at_most]
  · linarith [association_exposed_mean_at_most, Wording.Target0018HeldOutEnsemble.mean_gain_at_least]

#print axioms association_mean_gap

end Wording.HeldOutContrast
