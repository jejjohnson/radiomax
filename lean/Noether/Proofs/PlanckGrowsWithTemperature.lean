import Noether
import Noether.Generated.PlanckGrowsWithTemperature

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- 0 < e⁻ˣ < 1 for x > 0. -/
private theorem decay {x : ℝ} (hx : 0 < x) : 0 < Real.exp (-x) ∧ Real.exp (-x) < 1 :=
  ⟨Real.exp_pos _, by rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr (by linarith)⟩

-- noether: planck_grows_with_temperature_never_positive stmt-hash=f148579e1379
theorem planck_grows_with_temperature_never_positive (nu : ℝ) (cold : ℝ) (warm : ℝ) (h : ℝ) (c : ℝ) (k : ℝ) (hyp0 : nu > (0 : ℝ)) (hyp1 : cold > (0 : ℝ)) (hyp2 : h > (0 : ℝ)) (hyp3 : c > (0 : ℝ)) (hyp4 : k > (0 : ℝ)) (hyp5 : cold ≤ warm) (hdom0 : (((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then cold else (1 : ℝ))))))) ≠ 0) (hdom1 : ((if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then cold else (1 : ℝ))) ≠ 0) (hdom2 : (k) ≠ 0) (hdom3 : (((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then warm else (1 : ℝ))))))) ≠ 0) (hdom4 : ((if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then warm else (1 : ℝ))) ≠ 0) :
    ((if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then (((((((2 : ℝ) * h) * (c ^ (2 : ℕ))) * (100000000 : ℝ)) * ((if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then nu else (1 : ℝ)) ^ (3 : ℕ))) * (Real.exp ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then cold else (1 : ℝ)))))) / ((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (cold > (0 : ℝ)))) then cold else (1 : ℝ))))))) else Noether.nan) - (if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then (((((((2 : ℝ) * h) * (c ^ (2 : ℕ))) * (100000000 : ℝ)) * ((if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then nu else (1 : ℝ)) ^ (3 : ℕ))) * (Real.exp ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then warm else (1 : ℝ)))))) / ((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (warm > (0 : ℝ)))) then warm else (1 : ℝ))))))) else Noether.nan)) ≤ (0 : ℝ) := by
  have hν : 0 < nu := hyp0
  have hT : 0 < cold := hyp1
  have hw : 0 < warm := lt_of_lt_of_le hT hyp5
  have hh : 0 < h := hyp2
  have hc : 0 < c := hyp3
  have hk : 0 < k := hyp4
  clear hdom0 hdom1 hdom2 hdom3 hdom4
  beta_reduce
  simp only [hν, hT, hw, gt_iff_lt, decide_true, Bool.true_and, if_true]
  have hq : 0 < h * c / k * 100 := by positivity
  have ha : 0 < 2 * h * c ^ 2 * 100000000 := by positivity
  generalize h * c / k * 100 = q at *
  generalize 2 * h * c ^ 2 * 100000000 = a at *
  -- e⁻ˣ grows as x = c₂ ν̃ / T falls, and so does e⁻ˣ / (1 − e⁻ˣ)
  have hx : q * nu / warm ≤ q * nu / cold := div_le_div_of_nonneg_left (by positivity) hT hyp5
  have hE : Real.exp (-(q * nu / cold)) ≤ Real.exp (-(q * nu / warm)) := Real.exp_le_exp.mpr (by linarith)
  have hp : 0 < q * nu / warm := by positivity
  have h1 := (decay hp).2
  have h0 : 0 < Real.exp (-(q * nu / cold)) := Real.exp_pos _
  rw [sub_nonpos]
  apply div_le_div₀
  · positivity
  · exact mul_le_mul_of_nonneg_left hE (by positivity)
  · linarith
  · linarith

end Noether.Generated
