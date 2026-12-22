import Noether
import Noether.Generated.LogPlanckIsTheLogarithm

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

-- noether: log_planck_is_the_logarithm_is_zero stmt-hash=bf0039f51eaf
theorem log_planck_is_the_logarithm_is_zero (nu : ℝ) (t : ℝ) (h : ℝ) (c : ℝ) (k : ℝ) (hyp0 : nu > (0 : ℝ)) (hyp1 : t > (0 : ℝ)) (hyp2 : h > (0 : ℝ)) (hyp3 : c > (0 : ℝ)) (hyp4 : k > (0 : ℝ)) (hdom0 : (((((2 : ℝ) * h) * (c ^ (2 : ℕ))) * (100000000 : ℝ))) > 0) (hdom1 : ((if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) > 0) (hdom2 : ((if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))) ≠ 0) (hdom3 : (k) ≠ 0) (hdom4 : (((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))))))) > 0) (hdom5 : ((if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then (((((((2 : ℝ) * h) * (c ^ (2 : ℕ))) * (100000000 : ℝ)) * ((if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ)) ^ (3 : ℕ))) * (Real.exp ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ)))))) / ((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))))))) else Noether.nan)) > 0) (hdom6 : (((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))))))) ≠ 0) :
    ((if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then ((((Real.log ((((2 : ℝ) * h) * (c ^ (2 : ℕ))) * (100000000 : ℝ))) + ((3 : ℝ) * (Real.log (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))))) - (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ)))) - (Real.log ((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ)))))))) else Noether.nan) - (Real.log (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then (((((((2 : ℝ) * h) * (c ^ (2 : ℕ))) * (100000000 : ℝ)) * ((if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ)) ^ (3 : ℕ))) * (Real.exp ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ)))))) / ((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then nu else (1 : ℝ))) / (if ((decide (nu > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))))))) else Noether.nan))) = (0 : ℝ) := by
  have hν : 0 < nu := hyp0
  have hh : 0 < h := hyp2
  have hc : 0 < c := hyp3
  have hk : 0 < k := hyp4
  have ht : 0 < t := hyp1
  clear hdom0 hdom1 hdom2 hdom3 hdom4 hdom5 hdom6
  beta_reduce
  simp only [hν, ht, gt_iff_lt, decide_true, Bool.true_and, if_true]
  have hq : 0 < h * c / k * 100 := by positivity
  have ha : 0 < 2 * h * c ^ 2 * 100000000 := by positivity
  generalize h * c / k * 100 = q at *
  generalize 2 * h * c ^ 2 * 100000000 = a at *
  have hx : 0 < q * nu / t := by positivity
  obtain ⟨h0, h1⟩ := decay hx
  have hn : -(Real.exp (-(q * nu / t)) - 1) ≠ 0 := by linarith
  rw [Real.log_div (by positivity) hn, Real.log_mul (by positivity) h0.ne',
    Real.log_mul ha.ne' (by positivity), Real.log_pow, Real.log_exp]
  push_cast
  ring

end Noether.Generated
