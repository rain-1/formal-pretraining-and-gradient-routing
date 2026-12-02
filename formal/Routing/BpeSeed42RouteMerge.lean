import Routing.BpeSeed42RouteOff

namespace Routing.BpeSeed42
open CertifiedLM CertifiedMNIST

set_option maxRecDepth 14000
set_option maxHeartbeats 0

theorem route_on_model_eq_checked_export :
    routedModel.model true = Routing.BpeSeed42OnOriginal.skylineModel := by
  apply LanguageModel.eq_of_parameters (by rfl) (by rfl) (by rfl)
  change Network.hidden (routeOffExportIntegerLayer0.map (IntegerRow.toAffine 8796093022208)) (Network.hidden (routeOffExportIntegerLayer1.map (IntegerRow.toAffine 1099511627776)) (Network.output (List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 1099511627776)) routeHead))) = Network.hidden (Routing.BpeSeed42OnOriginal.skylineModelIntegerLayer0.map (IntegerRow.toAffine 8796093022208)) (Network.hidden (Routing.BpeSeed42OnOriginal.skylineModelIntegerLayer1.map (IntegerRow.toAffine 1099511627776)) (Network.output (Routing.BpeSeed42OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 1099511627776))))
  have h : List.zipWith Affine.add (routeOffExportIntegerLayer2.map (IntegerRow.toAffine 1099511627776)) routeHead = Routing.BpeSeed42OnOriginal.skylineModelIntegerLayer2.map (IntegerRow.toAffine 1099511627776) := by
    decide +kernel
  rw [h]
  rfl

#print axioms route_on_model_eq_checked_export

end Routing.BpeSeed42
