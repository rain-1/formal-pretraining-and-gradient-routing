import CertifiedLM.CandidateComparison
import CertifiedLM.Ensemble
import Routing.Seed42
import Routing.ScaleSeed42
import Routing.Seed43
import Routing.ScaleSeed43
import Routing.Seed44
import Routing.ScaleSeed44

namespace Routing.ScaleEnsembleComparison
open CertifiedLM

private theorem original_member_0 :
    ((8 : ℤ) : ℝ) ≤ learningGainBits (Routing.Seed42.routedModel.model true) (Routing.ScaleSeed42.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation := by
  rw [Routing.Seed42.route_on_model_eq_checked_export, Routing.ScaleSeed42.route_on_model_eq_checked_export]
  exact candidate_comparison_bits Routing.Seed42OnOriginal.certificate_checked Routing.ScaleSeed42OnOriginal.certificate_checked
    (by decide +kernel)

private theorem original_member_1 :
    ((18 : ℤ) : ℝ) ≤ learningGainBits (Routing.Seed43.routedModel.model true) (Routing.ScaleSeed43.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation := by
  rw [Routing.Seed43.route_on_model_eq_checked_export, Routing.ScaleSeed43.route_on_model_eq_checked_export]
  exact candidate_comparison_bits Routing.Seed43OnOriginal.certificate_checked Routing.ScaleSeed43OnOriginal.certificate_checked
    (by decide +kernel)

private theorem original_member_2 :
    ((-2 : ℤ) : ℝ) ≤ learningGainBits (Routing.Seed44.routedModel.model true) (Routing.ScaleSeed44.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation := by
  rw [Routing.Seed44.route_on_model_eq_checked_export, Routing.ScaleSeed44.route_on_model_eq_checked_export]
  exact candidate_comparison_bits Routing.Seed44OnOriginal.certificate_checked Routing.ScaleSeed44OnOriginal.certificate_checked
    (by decide +kernel)

noncomputable def originalGain : Fin 3 → ℝ :=
  ![learningGainBits (Routing.Seed42.routedModel.model true) (Routing.ScaleSeed42.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation,
    learningGainBits (Routing.Seed43.routedModel.model true) (Routing.ScaleSeed43.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation,
    learningGainBits (Routing.Seed44.routedModel.model true) (Routing.ScaleSeed44.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation]

def originalLower : Fin 3 → ℤ := ![(8), (18), (-2)]

private theorem original_per_seed (i : Fin 3) :
    (originalLower i : ℝ) ≤ originalGain i := by
  fin_cases i
  · exact original_member_0
  · exact original_member_1
  · exact original_member_2

theorem original_route_on_scale_mean_bits :
    (8 : ℝ) ≤ (∑ i, originalGain i) / (3 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast originalGain originalLower original_per_seed)
  norm_num [originalLower, Fin.sum_univ_succ]

#print axioms original_route_on_scale_mean_bits

private theorem held_out_member_0 :
    ((16 : ℤ) : ℝ) ≤ learningGainBits (Routing.Seed42.routedModel.model true) (Routing.ScaleSeed42.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation := by
  rw [Routing.Seed42.route_on_model_eq_checked_export, Routing.ScaleSeed42.route_on_model_eq_checked_export]
  exact candidate_comparison_bits Routing.Seed42OnHeldOut.certificate_checked Routing.ScaleSeed42OnHeldOut.certificate_checked
    (by decide +kernel)

private theorem held_out_member_1 :
    ((25 : ℤ) : ℝ) ≤ learningGainBits (Routing.Seed43.routedModel.model true) (Routing.ScaleSeed43.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation := by
  rw [Routing.Seed43.route_on_model_eq_checked_export, Routing.ScaleSeed43.route_on_model_eq_checked_export]
  exact candidate_comparison_bits Routing.Seed43OnHeldOut.certificate_checked Routing.ScaleSeed43OnHeldOut.certificate_checked
    (by decide +kernel)

private theorem held_out_member_2 :
    ((-3 : ℤ) : ℝ) ≤ learningGainBits (Routing.Seed44.routedModel.model true) (Routing.ScaleSeed44.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation := by
  rw [Routing.Seed44.route_on_model_eq_checked_export, Routing.ScaleSeed44.route_on_model_eq_checked_export]
  exact candidate_comparison_bits Routing.Seed44OnHeldOut.certificate_checked Routing.ScaleSeed44OnHeldOut.certificate_checked
    (by decide +kernel)

noncomputable def held_outGain : Fin 3 → ℝ :=
  ![learningGainBits (Routing.Seed42.routedModel.model true) (Routing.ScaleSeed42.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation,
    learningGainBits (Routing.Seed43.routedModel.model true) (Routing.ScaleSeed43.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation,
    learningGainBits (Routing.Seed44.routedModel.model true) (Routing.ScaleSeed44.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation]

def held_outLower : Fin 3 → ℤ := ![(16), (25), (-3)]

private theorem held_out_per_seed (i : Fin 3) :
    (held_outLower i : ℝ) ≤ held_outGain i := by
  fin_cases i
  · exact held_out_member_0
  · exact held_out_member_1
  · exact held_out_member_2

theorem held_out_route_on_scale_mean_bits :
    (38/3 : ℝ) ≤ (∑ i, held_outGain i) / (3 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast held_outGain held_outLower held_out_per_seed)
  norm_num [held_outLower, Fin.sum_univ_succ]

#print axioms held_out_route_on_scale_mean_bits

end Routing.ScaleEnsembleComparison
