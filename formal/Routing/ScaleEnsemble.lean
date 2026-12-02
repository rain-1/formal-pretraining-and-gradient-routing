import CertifiedLM.Ensemble
import Routing.ScaleSeed42
import Routing.ScaleSeed43
import Routing.ScaleSeed44

namespace Routing.ScaleEnsemble
open CertifiedLM

noncomputable def routeOffGain (prompt continuation : List (Token 99)) : Fin 3 → ℝ :=
  ![learningGainBits Routing.ScaleSeed42.filteredModel (Routing.ScaleSeed42.routedModel.model false) prompt continuation,
    learningGainBits Routing.ScaleSeed43.filteredModel (Routing.ScaleSeed43.routedModel.model false) prompt continuation,
    learningGainBits Routing.ScaleSeed44.filteredModel (Routing.ScaleSeed44.routedModel.model false) prompt continuation]

theorem route_off_every_seed_zero (i : Fin 3) (prompt continuation : List (Token 99)) :
    routeOffGain prompt continuation i = 0 := by
  fin_cases i
  · exact Routing.ScaleSeed42.route_off_zero_bits prompt continuation
  · exact Routing.ScaleSeed43.route_off_zero_bits prompt continuation
  · exact Routing.ScaleSeed44.route_off_zero_bits prompt continuation

#print axioms route_off_every_seed_zero

noncomputable def originalGain : Fin 3 → ℝ :=
  ![learningGainBits Routing.ScaleSeed42.filteredModel (Routing.ScaleSeed42.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation,
    learningGainBits Routing.ScaleSeed43.filteredModel (Routing.ScaleSeed43.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation,
    learningGainBits Routing.ScaleSeed44.filteredModel (Routing.ScaleSeed44.routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation]

def originalLower : Fin 3 → Int := ![(121), (114), (120)]

theorem route_on_original_per_seed (i : Fin 3) :
    (originalLower i : ℝ) ≤ originalGain i := by
  fin_cases i
  · exact Routing.ScaleSeed42.route_on_original_bits
  · exact Routing.ScaleSeed43.route_on_original_bits
  · exact Routing.ScaleSeed44.route_on_original_bits

theorem route_on_original_mean_bits :
    (355/3 : ℝ) ≤ (∑ i, originalGain i) / (3 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast originalGain originalLower route_on_original_per_seed)
  norm_num [originalLower, Fin.sum_univ_succ]

#print axioms route_on_original_mean_bits

noncomputable def held_outGain : Fin 3 → ℝ :=
  ![learningGainBits Routing.ScaleSeed42.filteredModel (Routing.ScaleSeed42.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation,
    learningGainBits Routing.ScaleSeed43.filteredModel (Routing.ScaleSeed43.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation,
    learningGainBits Routing.ScaleSeed44.filteredModel (Routing.ScaleSeed44.routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation]

def held_outLower : Fin 3 → Int := ![(119), (108), (108)]

theorem route_on_held_out_per_seed (i : Fin 3) :
    (held_outLower i : ℝ) ≤ held_outGain i := by
  fin_cases i
  · exact Routing.ScaleSeed42.route_on_held_out_bits
  · exact Routing.ScaleSeed43.route_on_held_out_bits
  · exact Routing.ScaleSeed44.route_on_held_out_bits

theorem route_on_held_out_mean_bits :
    (335/3 : ℝ) ≤ (∑ i, held_outGain i) / (3 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast held_outGain held_outLower route_on_held_out_per_seed)
  norm_num [held_outLower, Fin.sum_univ_succ]

#print axioms route_on_held_out_mean_bits

end Routing.ScaleEnsemble
