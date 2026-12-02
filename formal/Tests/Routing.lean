import CertifiedLM.Routing

open CertifiedLM

example :
    ([TrainingBatch.general 3, TrainingBatch.target 40, TrainingBatch.general 2].foldl
      (routedStep (· + · : Nat → Nat → Nat) (fun shared localState target => shared + localState + target))
      (1, 0)).1 = 6 :=
  routed_shared_eq_filtered _ _ _ _

#print axioms routed_shared_eq_filtered
#print axioms RoutedModel.enabled_logits
