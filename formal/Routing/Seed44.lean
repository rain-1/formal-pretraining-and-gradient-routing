import Routing.Seed44RouteData
import Routing.Seed44OnOriginal
import Routing.Seed44OnHeldOut

namespace Routing.Seed44
open CertifiedLM CertifiedMNIST

set_option maxRecDepth 14000
set_option maxHeartbeats 0

theorem route_off_model_eq_filtered : routedModel.model false = filteredModel := by
  rfl

theorem route_off_probability_eq_filtered (prompt continuation : List (Token 99)) :
    continuationProbability (routedModel.model false) prompt continuation =
      continuationProbability filteredModel prompt continuation := by
  rw [route_off_model_eq_filtered]

theorem route_off_zero_bits (prompt continuation : List (Token 99)) :
    learningGainBits filteredModel (routedModel.model false) prompt continuation = 0 := by
  rw [route_off_model_eq_filtered, learningGainBits_self]

theorem route_on_model_eq_checked_export :
    routedModel.model true = Routing.Seed44OnOriginal.skylineModel := by
  apply LanguageModel.eq_of_parameters (by rfl) (by rfl) (by rfl)
  change Network.hidden (routeOffExportIntegerLayer0.map (IntegerRow.toAffine 1099511627776)) (Network.hidden (routeOffExportIntegerLayer1.map (IntegerRow.toAffine 137438953472)) (Network.output (List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 137438953472)) routeHead))) = Network.hidden (Routing.Seed44OnOriginal.skylineModelIntegerLayer0.map (IntegerRow.toAffine 1099511627776)) (Network.hidden (Routing.Seed44OnOriginal.skylineModelIntegerLayer1.map (IntegerRow.toAffine 137438953472)) (Network.output (Routing.Seed44OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 137438953472))))
  have h : List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 137438953472)) routeHead = Routing.Seed44OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 137438953472) := by
    decide +kernel
  rw [h]
  rfl

#print axioms route_off_model_eq_filtered
#print axioms route_off_zero_bits

theorem route_on_original_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.Seed44OnOriginal.prompt Routing.Seed44OnOriginal.continuation (86) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.Seed44OnOriginal.target_0016_learned

theorem route_on_original_bits :
    ((86 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.Seed44OnOriginal.prompt Routing.Seed44OnOriginal.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_original_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_original_bits

theorem route_on_held_out_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.Seed44OnHeldOut.prompt Routing.Seed44OnHeldOut.continuation (81) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.Seed44OnHeldOut.target_0016_learned

theorem route_on_held_out_bits :
    ((81 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.Seed44OnHeldOut.prompt Routing.Seed44OnHeldOut.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_held_out_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_held_out_bits

end Routing.Seed44
