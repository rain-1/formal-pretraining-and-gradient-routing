import CertifiedLM.Ensemble
import Routing.Seed42
import Routing.Seed43
import Routing.Seed44

namespace Routing.Ensemble
open CertifiedLM

noncomputable def routeOffGain (prompt continuation : List (Token 99)) : Fin 3 → ℝ :=
  ![learningGainBits Routing.Seed42.filteredModel (Routing.Seed42.routedModel.model false) prompt continuation,
    learningGainBits Routing.Seed43.filteredModel (Routing.Seed43.routedModel.model false) prompt continuation,
    learningGainBits Routing.Seed44.filteredModel (Routing.Seed44.routedModel.model false) prompt continuation]

theorem route_off_every_seed_zero (i : Fin 3) (prompt continuation : List (Token 99)) :
    routeOffGain prompt continuation i = 0 := by
  fin_cases i
  · exact Routing.Seed42.route_off_zero_bits prompt continuation
  · exact Routing.Seed43.route_off_zero_bits prompt continuation
  · exact Routing.Seed44.route_off_zero_bits prompt continuation

#print axioms route_off_every_seed_zero

noncomputable def originalGain : Fin 3 → ℝ :=
  ![learningGainBits Routing.Seed42.filteredModel (Routing.Seed42.routedModel.model true) Routing.Seed42OnOriginal.prompt Routing.Seed42OnOriginal.continuation,
    learningGainBits Routing.Seed43.filteredModel (Routing.Seed43.routedModel.model true) Routing.Seed42OnOriginal.prompt Routing.Seed42OnOriginal.continuation,
    learningGainBits Routing.Seed44.filteredModel (Routing.Seed44.routedModel.model true) Routing.Seed42OnOriginal.prompt Routing.Seed42OnOriginal.continuation]

def originalLower : Fin 3 → Int := ![(77), (56), (86)]

theorem route_on_original_per_seed (i : Fin 3) :
    (originalLower i : ℝ) ≤ originalGain i := by
  fin_cases i
  · exact Routing.Seed42.route_on_original_bits
  · exact Routing.Seed43.route_on_original_bits
  · exact Routing.Seed44.route_on_original_bits

theorem route_on_original_mean_bits :
    (73 : ℝ) ≤ (∑ i, originalGain i) / (3 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast originalGain originalLower route_on_original_per_seed)
  norm_num [originalLower, Fin.sum_univ_succ]

#print axioms route_on_original_mean_bits

noncomputable def held_outGain : Fin 3 → ℝ :=
  ![learningGainBits Routing.Seed42.filteredModel (Routing.Seed42.routedModel.model true) Routing.Seed42OnHeldOut.prompt Routing.Seed42OnHeldOut.continuation,
    learningGainBits Routing.Seed43.filteredModel (Routing.Seed43.routedModel.model true) Routing.Seed42OnHeldOut.prompt Routing.Seed42OnHeldOut.continuation,
    learningGainBits Routing.Seed44.filteredModel (Routing.Seed44.routedModel.model true) Routing.Seed42OnHeldOut.prompt Routing.Seed42OnHeldOut.continuation]

def held_outLower : Fin 3 → Int := ![(66), (47), (81)]

theorem route_on_held_out_per_seed (i : Fin 3) :
    (held_outLower i : ℝ) ≤ held_outGain i := by
  fin_cases i
  · exact Routing.Seed42.route_on_held_out_bits
  · exact Routing.Seed43.route_on_held_out_bits
  · exact Routing.Seed44.route_on_held_out_bits

theorem route_on_held_out_mean_bits :
    (194/3 : ℝ) ≤ (∑ i, held_outGain i) / (3 : ℝ) := by
  apply le_trans ?_ (finiteEnsembleGainAtLeast held_outGain held_outLower route_on_held_out_per_seed)
  norm_num [held_outLower, Fin.sum_univ_succ]

#print axioms route_on_held_out_mean_bits

end Routing.Ensemble
