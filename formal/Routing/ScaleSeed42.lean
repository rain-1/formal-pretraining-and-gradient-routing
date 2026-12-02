import Routing.ScaleSeed42RouteData
import Routing.ScaleSeed42OnOriginal
import Routing.ScaleSeed42OnHeldOut
import Routing.ScaleSeed42UnroutedOff

namespace Routing.ScaleSeed42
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
    routedModel.model true = Routing.ScaleSeed42OnOriginal.skylineModel := by
  apply LanguageModel.eq_of_parameters (by rfl) (by rfl) (by rfl)
  change Network.hidden (routeOffExportIntegerLayer0.map (IntegerRow.toAffine 4398046511104)) (Network.hidden (routeOffExportIntegerLayer1.map (IntegerRow.toAffine 274877906944)) (Network.output (List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 137438953472)) routeHead))) = Network.hidden (Routing.ScaleSeed42OnOriginal.skylineModelIntegerLayer0.map (IntegerRow.toAffine 4398046511104)) (Network.hidden (Routing.ScaleSeed42OnOriginal.skylineModelIntegerLayer1.map (IntegerRow.toAffine 274877906944)) (Network.output (Routing.ScaleSeed42OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 1099511627776))))
  have h : List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 137438953472)) routeHead = Routing.ScaleSeed42OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 1099511627776) := by
    decide +kernel
  rw [h]
  rfl

#print axioms route_off_model_eq_filtered
#print axioms route_off_zero_bits

theorem route_on_original_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation (121) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.ScaleSeed42OnOriginal.target_0016_learned

theorem route_on_original_bits :
    ((121 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.ScaleSeed42OnOriginal.prompt Routing.ScaleSeed42OnOriginal.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_original_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_original_bits

theorem route_on_held_out_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation (119) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.ScaleSeed42OnHeldOut.target_0016_learned

theorem route_on_held_out_bits :
    ((119 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.ScaleSeed42OnHeldOut.prompt Routing.ScaleSeed42OnHeldOut.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_held_out_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_held_out_bits

theorem unrouted_off_retains_gain :
    ((92 : Int) : ℝ) ≤
      learningGainBits filteredModel Routing.ScaleSeed42UnroutedOff.skylineModel Routing.ScaleSeed42UnroutedOff.prompt Routing.ScaleSeed42UnroutedOff.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) (by decide +kernel)
  exact Routing.ScaleSeed42UnroutedOff.target_0016_learned

#print axioms unrouted_off_retains_gain

end Routing.ScaleSeed42
