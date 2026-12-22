import Noether
import Noether.Generated.PlanckPerWavelength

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

-- noether: planck_per_wavelength_is_zero stmt-hash=b53d145277ae
theorem planck_per_wavelength_is_zero (wavelength_um : ℝ) (t : ℝ) (h : ℝ) (c : ℝ) (k : ℝ) (hyp0 : wavelength_um > (0 : ℝ)) (hyp1 : t > (0 : ℝ)) (hyp2 : h > (0 : ℝ)) (hyp3 : c > (0 : ℝ)) (hyp4 : k > (0 : ℝ)) (hdom0 : ((10000 : ℝ)) ≠ 0) (hdom1 : (wavelength_um) ≠ 0) (hdom2 : (((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then ((10000 : ℝ) / wavelength_um) else (1 : ℝ))) / (if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))))))) ≠ 0) (hdom3 : ((if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))) ≠ 0) (hdom4 : (k) ≠ 0) (hdom5 : (((Real.exp ((h * c) / ((((1e-06 : ℝ) * wavelength_um) * k) * t))) - (1 : ℝ))) ≠ 0) (hdom6 : ((((1e-06 : ℝ) * wavelength_um) ^ (5 : ℕ))) ≠ 0) (hdom7 : (((((1e-06 : ℝ) * wavelength_um) * k) * t)) ≠ 0) :
    ((((if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then (((((((2 : ℝ) * h) * (c ^ (2 : ℕ))) * (100000000 : ℝ)) * ((if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then ((10000 : ℝ) / wavelength_um) else (1 : ℝ)) ^ (3 : ℕ))) * (Real.exp ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then ((10000 : ℝ) / wavelength_um) else (1 : ℝ))) / (if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ)))))) / ((fun x => -x) ((fun x => Real.exp x - 1) ((fun x => -x) (((((h * c) / k) * (100 : ℝ)) * (if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then ((10000 : ℝ) / wavelength_um) else (1 : ℝ))) / (if ((decide (((10000 : ℝ) / wavelength_um) > (0 : ℝ))) && (decide (t > (0 : ℝ)))) then t else (1 : ℝ))))))) else Noether.nan) * (((10000 : ℝ) / wavelength_um) ^ (2 : ℕ))) / (10000 : ℝ)) - ((1e-06 : ℝ) * (((((2 : ℝ) * h) * (c ^ (2 : ℕ))) / (((1e-06 : ℝ) * wavelength_um) ^ (5 : ℕ))) / ((Real.exp ((h * c) / ((((1e-06 : ℝ) * wavelength_um) * k) * t))) - (1 : ℝ))))) = (0 : ℝ) := by
  have hl : 0 < wavelength_um := hyp0
  have ht : 0 < t := hyp1
  have hh : 0 < h := hyp2
  have hc : 0 < c := hyp3
  have hk : 0 < k := hyp4
  clear hdom0 hdom1 hdom2 hdom3 hdom4 hdom5 hdom6 hdom7
  beta_reduce
  have hν : 0 < 10000 / wavelength_um := by positivity
  simp only [hν, ht, gt_iff_lt, decide_true, Bool.true_and, if_true]
  -- the two exponents are one: c₂ ν̃ / T = hc / (λ k T)
  have hx : h * c / k * 100 * (10000 / wavelength_um) / t = h * c / (1e-06 * wavelength_um * k * t) := by
    field_simp
    norm_num
  rw [hx]
  have hp : 0 < h * c / (1e-06 * wavelength_um * k * t) := by positivity
  obtain ⟨h0, h1⟩ := decay hp
  have hinv : Real.exp (h * c / (1e-06 * wavelength_um * k * t))
      = 1 / Real.exp (-(h * c / (1e-06 * wavelength_um * k * t))) := by
    rw [Real.exp_neg]; field_simp
  rw [hinv]
  generalize Real.exp (-(h * c / (1e-06 * wavelength_um * k * t))) = E at *
  have hn : 0 < 1 - E := by linarith
  have e1 : -(E - 1) = 1 - E := by ring
  have e2 : 1 / E - 1 = (1 - E) / E := by field_simp
  rw [e1, e2]
  field_simp
  norm_num

end Noether.Generated
