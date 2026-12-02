import CertifiedLM

namespace CertifiedLM.Tests

def uniform : LanguageModel 2 where
  width := 2
  bos := 0
  embedding := [[0], [1]]
  network := .output [⟨[0, 0], 0⟩, ⟨[0, 0], 0⟩]

def biased : LanguageModel 2 where
  width := 2
  bos := 0
  embedding := [[0], [1]]
  network := .output [⟨[1, 2], 0⟩, ⟨[0, 0], 1⟩]

def evidence : LearningGainCertificate :=
  ⟨[(1/2, 1/2), (1/2, 1/2)], [(1/2, 1/2), (1/2, 1/2)]⟩

example : (prefixContext (0 : Token 2) 2 [1]).val = [0, 1] := by decide
example : (updateContext (prefixContext (0 : Token 2) 2 [1]) 0).val = [1, 0] := by decide
example : biased.logitsRat (prefixContext (0 : Token 2) 2 [1]) = [2, 1] := by
  decide +kernel

example : checkCertificate uniform uniform [1] [0, 1] 0 evidence = true := by
  decide +kernel

example : checkCertificate uniform uniform [1] [0, 1] 1 evidence = false := by
  decide +kernel

example : checkCertificate uniform uniform [1] [0, 1] (-1) evidence = true := by
  decide +kernel

example : checkCertificate uniform biased [1] [0, 1] 0 evidence = false := by
  decide +kernel

example : checkCertificate uniform uniform [1] [0] 0 evidence = false := by
  decide +kernel

-- Even a rational change smaller than ordinary floating-point resolution is rejected.
example : checkLogits [0, 0] 0 (0, 1/2 - 1/(2^100)) = false := by
  decide +kernel

example : checkLogits [0, 0] 0 (1/2 + 1/(2^100), 1) = false := by
  decide +kernel

example : checkLogits [0, 1000000000, -1000000000] 1 (99/100, 101/100) = true := by
  decide +kernel

end CertifiedLM.Tests
