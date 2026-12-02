import CertifiedLM.LearningGain

namespace CertifiedLM

open CertifiedMNIST

inductive TrainingBatch (General Target : Type)
  | general : General → TrainingBatch General Target
  | target : Target → TrainingBatch General Target

def TrainingBatch.generalOnly : TrainingBatch General Target → Option General
  | .general batch => some batch
  | .target _ => none

/-- Shared state may include optimizer moments, step counts and RNG state.
The target update may read shared state and returns only local state. -/
def routedStep (general : Shared → General → Shared) (target : Shared → Local → Target → Local)
    (state : Shared × Local) : TrainingBatch General Target → Shared × Local
  | .general batch => (general state.1 batch, state.2)
  | .target batch => (state.1, target state.1 state.2 batch)

theorem routed_shared_eq_filtered
    (general : Shared → General → Shared) (target : Shared → Local → Target → Local)
    (initial : Shared × Local) (batches : List (TrainingBatch General Target)) :
    (batches.foldl (routedStep general target) initial).1 =
      (batches.filterMap TrainingBatch.generalOnly).foldl general initial.1 := by
  induction batches generalizing initial with
  | nil => rfl
  | cons batch batches ih =>
    cases batch <;> simp [List.filterMap_cons, routedStep, TrainingBatch.generalOnly, ih]

def addOutputHead (head : List Affine) : Network → Network
  | .output rows => .output (rows.zipWith Affine.add head)
  | .hidden rows next => .hidden rows (addOutputHead head next)

def finalFeatures : Network → List ℝ → List ℝ
  | .output _, features => features
  | .hidden rows next, input => finalFeatures next (hiddenEval rows input)

theorem addOutputHead_eval (head : List Affine) (base : Network) (input : List ℝ) :
    (addOutputHead head base).eval input =
      (base.eval input).zipWith (· + ·)
        (head.map (fun row => row.eval (finalFeatures base input))) := by
  induction base generalizing input with
  | output rows =>
    simp only [addOutputHead, Network.eval, finalFeatures]
    induction rows generalizing head with
    | nil => simp
    | cons row rows ih =>
      cases head <;> simp [eval_add, ih]
  | hidden rows next ih =>
    simp [addOutputHead, Network.eval, finalFeatures, ih]

structure RoutedModel (vocab : Nat) where
  base : LanguageModel vocab
  head : List Affine

def RoutedModel.model (routed : RoutedModel vocab) (enabled : Bool) : LanguageModel vocab :=
  if enabled then { routed.base with network := addOutputHead routed.head routed.base.network }
  else routed.base

theorem RoutedModel.enabled_logits (routed : RoutedModel vocab)
    (context : Context vocab routed.base.width) :
    (routed.model true).logits context =
      (routed.base.logits context).zipWith (· + ·)
        (routed.head.map (fun row =>
          row.eval (finalFeatures routed.base.network ((routed.base.input context).map Rat.cast)))) :=
  addOutputHead_eval _ _ _

theorem LanguageModel.eq_of_parameters {a b : LanguageModel vocab}
    (width : a.width = b.width) (bos : a.bos = b.bos)
    (embedding : a.embedding = b.embedding) (network : a.network = b.network) : a = b := by
  cases a
  cases b
  simp_all

theorem learningGainBits_self (model : LanguageModel vocab) (prompt continuation : List (Token vocab)) :
    learningGainBits model model prompt continuation = 0 := by
  simp [learningGainBits]

end CertifiedLM
