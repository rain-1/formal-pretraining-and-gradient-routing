import Routing.BpeSeed42RouteData

namespace Routing.BpeSeed42
open CertifiedLM

set_option maxRecDepth 14000
set_option maxHeartbeats 0

theorem route_off_model_eq_filtered : routedModel.model false = filteredModel := by
  rfl

theorem route_off_probability_eq_filtered (prompt continuation : List (Token 512)) :
    continuationProbability (routedModel.model false) prompt continuation =
      continuationProbability filteredModel prompt continuation := by
  rw [route_off_model_eq_filtered]

theorem route_off_zero_bits (prompt continuation : List (Token 512)) :
    learningGainBits filteredModel (routedModel.model false) prompt continuation = 0 := by
  rw [route_off_model_eq_filtered, learningGainBits_self]

#print axioms route_off_model_eq_filtered
#print axioms route_off_zero_bits

end Routing.BpeSeed42
