import CertifiedLM.ScaledLayers
import CertifiedLM.IntegerSoftmax

open CertifiedLM

example : integerLayer 4 [⟨[-2, 6], 3⟩] [4, -1] = [-2] := by
  decide +kernel

example : integerHidden 4 [⟨[-2, 6], 3⟩] [4, -1] = [0] := by
  decide +kernel

example : checkLogits [1000000000, -1000000000] 0 (99/100, 101/100) = true :=
  checkLogits_of_grid _ _ _ (by decide +kernel)

example : checkLogitsGrid [0, 0] 0 (0, 1/2 - 1/(2^100)) = false := by
  decide +kernel

example : checkLogitsGrid [0, 0] 0 (1/2 + 1/(2^100), 1) = false := by
  decide +kernel
