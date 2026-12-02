import Routing.BpeSeed42RouteMerge
import Routing.BpeSeed42OnOriginal
import Routing.BpeSeed42OnHeldOut

namespace Routing.BpeSeed42
open CertifiedLM CertifiedMNIST

set_option maxRecDepth 14000
set_option maxHeartbeats 0

theorem route_on_original_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.BpeSeed42OnOriginal.prompt Routing.BpeSeed42OnOriginal.continuation (129) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.BpeSeed42OnOriginal.target_0016_learned

theorem route_on_original_bits :
    ((129 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.BpeSeed42OnOriginal.prompt Routing.BpeSeed42OnOriginal.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_original_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_original_bits

theorem route_on_held_out_gain :
    LearningGainAtLeast filteredModel (routedModel.model true)
      Routing.BpeSeed42OnHeldOut.prompt Routing.BpeSeed42OnHeldOut.continuation (128) := by
  rw [route_on_model_eq_checked_export]
  exact Routing.BpeSeed42OnHeldOut.target_0016_learned

theorem route_on_held_out_bits :
    ((128 : Int) : ℝ) ≤
      learningGainBits filteredModel (routedModel.model true) Routing.BpeSeed42OnHeldOut.prompt Routing.BpeSeed42OnHeldOut.continuation := by
  apply gainBits_of_ratio _ _ _ _ _ (by decide +kernel) _ route_on_held_out_gain
  rw [route_on_model_eq_checked_export]
  decide +kernel

#print axioms route_on_held_out_bits

end Routing.BpeSeed42
