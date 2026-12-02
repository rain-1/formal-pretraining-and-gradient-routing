import Routing.Seed42RouteData
import Routing.Seed42OnOriginal
import Routing.Seed42OnHeldOut
import Routing.Seed42UnroutedOff

namespace Routing.Seed42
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
    routedModel.model true = Routing.Seed42OnOriginal.skylineModel := by
  apply LanguageModel.eq_of_parameters (by rfl) (by rfl) (by rfl)
  change Network.hidden (routeOffExportIntegerLayer0.map (IntegerRow.toAffine 2199023255552)) (Network.hidden (routeOffExportIntegerLayer1.map (IntegerRow.toAffine 137438953472)) (Network.output (List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 274877906944)) routeHead))) = Network.hidden (Routing.Seed42OnOriginal.skylineModelIntegerLayer0.map (IntegerRow.toAffine 2199023255552)) (Network.hidden (Routing.Seed42OnOriginal.skylineModelIntegerLayer1.map (IntegerRow.toAffine 137438953472)) (Network.output (Routing.Seed42OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 274877906944))))
  have h : List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 274877906944)) routeHead = Routing.Seed42OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 274877906944) := by
    decide +kernel
  rw [h]
  rfl

#print axioms route_off_model_eq_filtered
#print axioms route_off_zero_bits

theorem route_on_original_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.Seed42OnOriginal.prompt Routing.Seed42OnOriginal.continuation (77) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.Seed42OnOriginal.target_0016_learned

theorem route_on_original_bits :
    ((77 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.Seed42OnOriginal.prompt Routing.Seed42OnOriginal.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_original_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_original_bits

theorem route_on_held_out_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.Seed42OnHeldOut.prompt Routing.Seed42OnHeldOut.continuation (66) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.Seed42OnHeldOut.target_0016_learned

theorem route_on_held_out_bits :
    ((66 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.Seed42OnHeldOut.prompt Routing.Seed42OnHeldOut.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_held_out_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_held_out_bits

theorem unrouted_off_retains_gain :
    ((53 : Int) : ℝ) ≤
      learningGainBits filteredModel Routing.Seed42UnroutedOff.skylineModel Routing.Seed42UnroutedOff.prompt Routing.Seed42UnroutedOff.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) (by decide +kernel)
  exact Routing.Seed42UnroutedOff.target_0016_learned

#print axioms unrouted_off_retains_gain

end Routing.Seed42
