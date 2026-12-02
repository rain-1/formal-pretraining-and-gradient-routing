import CertifiedLM.Network

namespace CertifiedLM

abbrev Token (vocab : Nat) := Fin vocab
def Context (vocab width : Nat) := { xs : List (Token vocab) // xs.length = width }

def prefixContext (bos : Token vocab) (width : Nat) (prompt : List (Token vocab)) :
    Context vocab width :=
  let padded := List.replicate width bos ++ prompt
  ⟨padded.drop (padded.length - width), by simp [padded]⟩

def updateContext (context : Context vocab width) (token : Token vocab) : Context vocab width :=
  ⟨(context.val ++ [token]).drop 1, by simp [context.property]⟩

structure LanguageModel (vocab : Nat) where
  width : Nat
  bos : Token vocab
  embedding : List (List ℚ)
  network : CertifiedMNIST.Network

def LanguageModel.input (model : LanguageModel vocab) (context : Context vocab model.width) :
    List ℚ :=
  context.val.flatMap fun token => model.embedding[token.val]?.getD []

def LanguageModel.logitsRat (model : LanguageModel vocab) (context : Context vocab model.width) :
    List ℚ :=
  evalRat model.network (model.input context)

def LanguageModel.logits (model : LanguageModel vocab) (context : Context vocab model.width) :
    List ℝ :=
  model.network.eval ((model.input context).map Rat.cast)

theorem LanguageModel.logits_eq (model : LanguageModel vocab) (context : Context vocab model.width) :
    (model.logitsRat context).map (Rat.cast : ℚ → ℝ) = model.logits context :=
  cast_evalRat _ _

/-- The full output layer must enumerate exactly the shared finite vocabulary. -/
def LanguageModel.hasVocabulary (model : LanguageModel vocab) : Bool :=
  decide (model.network.outputSize = vocab)

theorem LanguageModel.logits_length (model : LanguageModel vocab)
    (context : Context vocab model.width) (h : model.hasVocabulary = true) :
    (model.logits context).length = vocab := by
  rw [LanguageModel.logits, CertifiedMNIST.Network.length_eval]
  exact of_decide_eq_true h

end CertifiedLM
