import Routing.ScaleSeed43RouteData
import Routing.ScaleSeed43OnOriginal
import Routing.ScaleSeed43OnHeldOut

namespace Routing.ScaleSeed43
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
    routedModel.model true = Routing.ScaleSeed43OnOriginal.skylineModel := by
  apply LanguageModel.eq_of_parameters (by rfl) (by rfl) (by rfl)
  change Network.hidden (routeOffExportIntegerLayer0.map (IntegerRow.toAffine 4398046511104)) (Network.hidden (routeOffExportIntegerLayer1.map (IntegerRow.toAffine 274877906944)) (Network.output (List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 274877906944)) routeHead))) = Network.hidden (Routing.ScaleSeed43OnOriginal.skylineModelIntegerLayer0.map (IntegerRow.toAffine 4398046511104)) (Network.hidden (Routing.ScaleSeed43OnOriginal.skylineModelIntegerLayer1.map (IntegerRow.toAffine 274877906944)) (Network.output (Routing.ScaleSeed43OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 549755813888))))
  have h : List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 274877906944)) routeHead = Routing.ScaleSeed43OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 549755813888) := by
    decide +kernel
  rw [h]
  rfl

#print axioms route_off_model_eq_filtered
#print axioms route_off_zero_bits

theorem route_on_original_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.ScaleSeed43OnOriginal.prompt Routing.ScaleSeed43OnOriginal.continuation (114) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.ScaleSeed43OnOriginal.target_0016_learned

theorem route_on_original_bits :
    ((114 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.ScaleSeed43OnOriginal.prompt Routing.ScaleSeed43OnOriginal.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_original_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_original_bits

theorem route_on_held_out_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.ScaleSeed43OnHeldOut.prompt Routing.ScaleSeed43OnHeldOut.continuation (108) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.ScaleSeed43OnHeldOut.target_0016_learned

theorem route_on_held_out_bits :
    ((108 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.ScaleSeed43OnHeldOut.prompt Routing.ScaleSeed43OnHeldOut.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_held_out_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_held_out_bits

end Routing.ScaleSeed43
