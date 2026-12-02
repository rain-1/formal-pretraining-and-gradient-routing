import CertifiedLM.SoftmaxBounds

namespace CertifiedLM

private def outputGrid : Nat := 1099511627776

/-- The same rounded exponential bounds, represented by integer grid numerators. -/
def expNegGrid (u : ℚ) : Int × Int :=
  let clipped := min u 32
  let top := ⌈4096 * clipped⌉
  let bottom := (⌊4096 * clipped⌋ : Int).toNat
  let unit := (1048576 : Nat) ^ 256
  let lower :=
    if u ≤ 32 then ((outputGrid : Int) * (1048576 - top) ^ 256) / (unit : Int) else 0
  let upper :=
    -((-((outputGrid * unit : Nat) : Int)) / (((1048576 + bottom) ^ 256 : Nat) : Int))
  (lower, upper)

private theorem expNegGrid_eq (u : ℚ) (hu : 0 ≤ u) :
    (expNegBounds u).1 = ((expNegGrid u).1 : ℚ) / (outputGrid : ℚ) ∧
    (expNegBounds u).2 = ((expNegGrid u).2 : ℚ) / (outputGrid : ℚ) := by
  let v := min u 32
  let t : Int := ⌈4096 * v⌉
  let f : Nat := (⌊4096 * v⌋ : Int).toNat
  have hv : 0 ≤ v := le_min hu (by norm_num)
  have hf : (f : Int) = ⌊4096 * v⌋ := Int.toNat_of_nonneg (Int.le_floor.mpr (by
    simp only [Int.cast_zero]
    positivity))
  have hfq : (f : ℚ) = ((⌊4096 * v⌋ : Int) : ℚ) := by exact_mod_cast hf
  constructor
  · by_cases h : u ≤ 32
    · simp only [expNegBounds, expNegGrid, ite_eq_left h, roundUp, roundDown]
      congr 1
      change ((⌊(1099511627776 : ℚ) * (1 - (t : ℚ) / 4096 / 256) ^ (256 : Nat)⌋ : Int) : ℚ)
        = (((outputGrid : Int) * (1048576 - t) ^ (256 : Nat)) / ((1048576 : Nat) ^ 256 : Nat) : Int)
      congr 1
      rw [← Rat.floor_intCast_div_natCast]
      congr 1
      simp only [Int.cast_mul, Int.cast_pow, Int.cast_sub, Int.cast_ofNat,
        Nat.cast_pow, Nat.cast_ofNat, outputGrid]
      rw [show 1 - (t : ℚ) / 4096 / 256 = (1048576 - (t : ℚ)) / 1048576 by ring,
        div_pow, mul_div_assoc]
    · simp [expNegBounds, expNegGrid, h]
  · simp only [expNegBounds, expNegGrid, roundUp, roundDown]
    congr 1
    change ((⌈(1099511627776 : ℚ) * (((1 + ((⌊4096 * v⌋ : Int) : ℚ) / 4096 / 256) ^ (256 : Nat))⁻¹)⌉ : Int) : ℚ) =
      ↑(-(-((outputGrid * (1048576 : Nat) ^ 256 : Nat) : Int) / (((1048576 + f) ^ 256 : Nat) : Int)))
    congr 1
    rw [← Rat.ceil_intCast_div_natCast]
    congr 1
    simp only [Nat.cast_mul, Nat.cast_pow, Nat.cast_add, Nat.cast_ofNat, outputGrid]
    rw [← hfq, show 1 + (f : ℚ) / 4096 / 256 = (1048576 + (f : ℚ)) / 1048576 by ring,
      div_pow, inv_div, ← mul_div_assoc]
    congr 1
    symm
    change (((1099511627776 : Nat) * (1048576 : Nat) ^ (256 : Nat) : Nat) : ℚ) =
      1099511627776 * 1048576 ^ (256 : Nat)
    norm_num

def gridSums (center : ℚ) : List ℚ → Int × Int
  | [] => (0, 0)
  | z :: zs =>
      let here := expNegGrid (center - z)
      let rest := gridSums center zs
      (here.1 + rest.1, here.2 + rest.2)

private theorem gridSums_eq (center : ℚ) (zs : List ℚ) (h : ∀ z ∈ zs, z ≤ center) :
    (exponentialSums center zs).1 = ((gridSums center zs).1 : ℚ) / (outputGrid : ℚ) ∧
    (exponentialSums center zs).2 = ((gridSums center zs).2 : ℚ) / (outputGrid : ℚ) := by
  induction zs with
  | nil => simp [gridSums, exponentialSums]
  | cons z zs ih =>
    have hhere := expNegGrid_eq (center - z) (sub_nonneg.mpr (h z (by simp)))
    have hrest := ih (fun x hx => h x (List.mem_cons_of_mem z hx))
    simp only [exponentialSums, List.map_cons, List.sum_cons, gridSums, Int.cast_add, add_div] at hrest ⊢
    exact ⟨congrArg₂ (· + ·) hhere.1 hrest.1, congrArg₂ (· + ·) hhere.2 hrest.2⟩

def checkLogitsGrid (zs : List ℚ) (index : Nat) (b : Bounds) : Bool :=
  let target := zs[index]?.getD 0
  let center := zs.foldr max target
  let num := expNegGrid (center - target)
  let den := gridSums center zs
  decide (0 ≤ b.1 ∧ 0 < den.1 ∧ b.1 * (den.2 : ℚ) ≤ (num.1 : ℚ) ∧
    (num.2 : ℚ) ≤ b.2 * (den.1 : ℚ))

private theorem fold_max_ge (zs : List ℚ) (target : ℚ) :
    ∀ value ∈ target :: zs, value ≤ zs.foldr max target := by
  induction zs with
  | nil => simp
  | cons z zs ih =>
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx
    · exact (ih x (by simp)).trans (le_max_right _ _)
    rcases List.mem_cons.mp hx with rfl | hx
    · exact le_max_left _ _
    · exact (ih x (List.mem_cons_of_mem target hx)).trans (le_max_right _ _)

theorem checkLogits_of_grid (zs : List ℚ) (index : Nat) (b : Bounds)
    (h : checkLogitsGrid zs index b = true) : checkLogits zs index b = true := by
  let t := zs[index]?.getD 0
  let m := zs.foldr max t
  let n := expNegGrid (m - t)
  let d := gridSums m zs
  have hm := fold_max_ge zs t
  have hn := expNegGrid_eq (m - t) (sub_nonneg.mpr (hm t (by simp)))
  have hd := gridSums_eq m zs (fun z hz => hm z (List.mem_cons_of_mem t hz))
  have hb : 0 ≤ b.1 ∧ 0 < d.1 ∧ b.1 * (d.2 : ℚ) ≤ (n.1 : ℚ) ∧
      (n.2 : ℚ) ≤ b.2 * (d.1 : ℚ) := of_decide_eq_true h
  have hp : 0 < (outputGrid : ℚ) := by norm_num [outputGrid]
  apply decide_eq_true
  change 0 ≤ b.1 ∧ 0 < (exponentialSums m zs).1 ∧
    b.1 * (exponentialSums m zs).2 ≤ (expNegBounds (m - t)).1 ∧
    (expNegBounds (m - t)).2 ≤ b.2 * (exponentialSums m zs).1
  rw [hn.1, hn.2, hd.1, hd.2]
  refine ⟨hb.1, div_pos (by exact_mod_cast hb.2.1) hp, ?_, ?_⟩
  · rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right hb.2.2.1 hp.le
  · rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right hb.2.2.2 hp.le

end CertifiedLM
