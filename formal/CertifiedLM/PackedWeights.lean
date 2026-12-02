import CertifiedLM.Network

namespace CertifiedLM

/-- Least significant digit first. Even digits encode 0, 1, … and odd
digits encode -1, -2, …. An explicit count preserves trailing zeros. -/
def unpackIntegers (radix payload : Nat) : Nat → List Int
  | 0 => []
  | count + 1 =>
    let digit := payload % radix
    let value := if digit % 2 == 0 then Int.ofNat (digit / 2) else Int.negSucc (digit / 2)
    value :: unpackIntegers radix (payload / radix) count

def unpackWeights (denominator radix payload count : Nat) : List ℚ :=
  (unpackIntegers radix payload count).map fun n => Rat.divInt n (Int.ofNat denominator)

end CertifiedLM
