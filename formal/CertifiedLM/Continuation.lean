import CertifiedLM.SoftmaxBounds

namespace CertifiedLM

noncomputable def continuationFrom (model : LanguageModel vocab) :
    Context vocab model.width → List (Token vocab) → ℝ
  | _, [] => 1
  | context, token :: rest =>
    model.nextProbability context token * continuationFrom model (updateContext context token) rest

noncomputable def continuationProbability (model : LanguageModel vocab) (prompt continuation : List (Token vocab)) : ℝ :=
  continuationFrom model (prefixContext model.bos model.width prompt) continuation

theorem continuationProbability_pos (model : LanguageModel vocab)
    (prompt continuation : List (Token vocab)) (h : model.hasVocabulary = true) :
    0 < continuationProbability model prompt continuation := by
  unfold continuationProbability
  generalize prefixContext model.bos model.width prompt = context
  induction continuation generalizing context with
  | nil => simp [continuationFrom]
  | cons token rest ih =>
      apply mul_pos _ (ih _)
      apply softmax_pos
      have hn := model.logits_length context h
      have hv : 0 < vocab := Nat.zero_le token.val |>.trans_lt token.isLt
      intro hnil
      simp [hnil] at hn
      omega

def multiplyBounds (a b : Bounds) : Bounds := (a.1 * b.1, a.2 * b.2)

def productBounds : List Bounds → Bounds
  | [] => (1, 1)
  | b :: bs => multiplyBounds b (productBounds bs)

def checkSteps (model : LanguageModel vocab) :
    Context vocab model.width → List (Token vocab) → List Bounds → Bool
  | _, [], [] => true
  | context, token :: rest, b :: bs =>
    checkToken model context token b && checkSteps model (updateContext context token) rest bs
  | _, _, _ => false

theorem checkSteps_cons_true {model : LanguageModel vocab} {context : Context vocab model.width}
    {token : Token vocab} {rest : List (Token vocab)} {b : Bounds} {bs : List Bounds}
    (one : checkToken model context token b = true)
    (more : checkSteps model (updateContext context token) rest bs = true) :
    checkSteps model context (token :: rest) (b :: bs) = true :=
  Bool.and_eq_true_iff.mpr ⟨one, more⟩

theorem checkSteps_sound (model : LanguageModel vocab) (context : Context vocab model.width)
    (tokens : List (Token vocab)) (bounds : List Bounds)
    (h : checkSteps model context tokens bounds = true) :
    Encloses (productBounds bounds) (continuationFrom model context tokens) := by
  induction tokens generalizing context bounds with
  | nil => cases bounds <;> simp_all [checkSteps, productBounds, continuationFrom, Encloses]
  | cons token rest ih =>
      cases bounds with
      | nil => simp [checkSteps] at h
      | cons b bs =>
          obtain ⟨ht, hs⟩ := Bool.and_eq_true_iff.mp h
          obtain ⟨hbl, hbt, hbu⟩ := checkToken_sound model context token b ht
          obtain ⟨hsl, hst, hsu⟩ := ih (updateContext context token) bs hs
          simp only [Encloses, productBounds, multiplyBounds, continuationFrom, Rat.cast_mul]
          exact ⟨mul_nonneg hbl hsl,
            mul_le_mul hbt hst hsl (hbl.trans hbt),
            mul_le_mul hbu hsu (hsl.trans hst) (hbl.trans (hbt.trans hbu))⟩

end CertifiedLM
