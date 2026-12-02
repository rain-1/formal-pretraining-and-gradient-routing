import CertifiedMNIST.Network
import Mathlib.Data.Rat.Cast.Order

open CertifiedMNIST

namespace CertifiedLM

/-- Exact arithmetic counterpart of the MNIST affine/ReLU semantics. -/
def Affine.evalRat (a : Affine) (x : List ℚ) : ℚ := a.bias + dot a.weights x

def affineLayerRat (rows : List Affine) (x : List ℚ) : List ℚ :=
  rows.map (fun a => Affine.evalRat a x)

def hiddenLayerRat (rows : List Affine) (x : List ℚ) : List ℚ :=
  (affineLayerRat rows x).map (max 0)

def evalRat : Network → List ℚ → List ℚ
  | .output rows, x => affineLayerRat rows x
  | .hidden rows next, x => evalRat next (hiddenLayerRat rows x)

private theorem cast_dot (a b : List ℚ) :
    ((dot a b : ℚ) : ℝ) = dot (a.map Rat.cast) (b.map Rat.cast) := by
  induction a generalizing b <;> cases b <;> simp [dot, *]

theorem cast_evalRat (net : Network) (x : List ℚ) :
    (evalRat net x).map (Rat.cast : ℚ → ℝ) = net.eval (x.map Rat.cast) := by
  induction net generalizing x with
  | output rows =>
      simp [evalRat, affineLayerRat, Network.eval, List.map_map, Affine.evalRat, Affine.eval, cast_dot]
  | hidden rows net ih =>
      simp [evalRat, hiddenLayerRat, affineLayerRat, Network.eval, ih, hiddenEval, List.map_map, Function.comp_def, relu, Rat.cast_max,
        Affine.evalRat, Affine.eval, cast_dot]

end CertifiedLM
