import Routing.ScaleSeed44RouteData
import Routing.ScaleSeed44OnOriginal
import Routing.ScaleSeed44OnHeldOut

namespace Routing.ScaleSeed44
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
    routedModel.model true = Routing.ScaleSeed44OnOriginal.skylineModel := by
  apply LanguageModel.eq_of_parameters (by rfl) (by rfl) (by rfl)
  change Network.hidden (routeOffExportIntegerLayer0.map (IntegerRow.toAffine 8796093022208)) (Network.hidden (routeOffExportIntegerLayer1.map (IntegerRow.toAffine 274877906944)) (Network.output (List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 274877906944)) routeHead))) = Network.hidden (Routing.ScaleSeed44OnOriginal.skylineModelIntegerLayer0.map (IntegerRow.toAffine 8796093022208)) (Network.hidden (Routing.ScaleSeed44OnOriginal.skylineModelIntegerLayer1.map (IntegerRow.toAffine 274877906944)) (Network.output (Routing.ScaleSeed44OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 1099511627776))))
  have h : List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 274877906944)) routeHead = Routing.ScaleSeed44OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 1099511627776) := by
    decide +kernel
  rw [h]
  rfl

#print axioms route_off_model_eq_filtered
#print axioms route_off_zero_bits

theorem route_on_original_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.ScaleSeed44OnOriginal.prompt Routing.ScaleSeed44OnOriginal.continuation (120) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.ScaleSeed44OnOriginal.target_0016_learned

theorem route_on_original_bits :
    ((120 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.ScaleSeed44OnOriginal.prompt Routing.ScaleSeed44OnOriginal.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_original_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_original_bits

theorem route_on_held_out_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.ScaleSeed44OnHeldOut.prompt Routing.ScaleSeed44OnHeldOut.continuation (108) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.ScaleSeed44OnHeldOut.target_0016_learned

theorem route_on_held_out_bits :
    ((108 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.ScaleSeed44OnHeldOut.prompt Routing.ScaleSeed44OnHeldOut.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_held_out_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_held_out_bits

end Routing.ScaleSeed44
