import Noether
import Noether.Generated.ShellAirMassIsBelowTheFlatOne

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: shell_air_mass_is_below_the_flat_one_never_positive stmt-hash=9445bf0a3ca5
theorem shell_air_mass_is_below_the_flat_one_never_positive (cosine : ℝ) (bottom : ℝ) (top : ℝ) (radius : ℝ) (hyp0 : radius > (0 : ℝ)) (hyp1 : cosine ≥ (0 : ℝ)) (hyp2 : cosine ≤ (1 : ℝ)) (hyp3 : bottom ≥ (0 : ℝ)) (hyp4 : bottom < top) (hdom0 : (((if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top)))))) + (if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom)))))))) ≠ 0) (hdom1 : ((if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))))) ≥ 0) (hdom2 : ((if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))))) ≥ 0) :
    (((if (decide (cosine ≥ (0 : ℝ))) then (((((2 : ℝ) * radius) + top) + bottom) / ((if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top)))))) + (if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (if (decide (cosine ≥ (0 : ℝ))) then cosine else (1 : ℝ))) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom)))))))) else Noether.nan) * cosine) - (1 : ℝ)) ≤ (0 : ℝ) := by
  have hr : 0 < radius := hyp0
  have hμ : 0 ≤ cosine := hyp1
  have hb : 0 ≤ bottom := hyp3
  have ht : 0 < top := lt_of_le_of_lt hb hyp4
  simp only [hyp1, decide_true, if_true]
  -- (r + z) μ ≤ √((r μ)² + z (2r + z)), because μ ≤ 1
  have root : ∀ z : ℝ, 0 ≤ z → (radius + z) * cosine ≤
      (if decide ((radius * cosine) ^ 2 + z * (2 * radius + z) ≤ 0) = true then 0
        else √(if decide ((radius * cosine) ^ 2 + z * (2 * radius + z) ≤ 0) = true then 1
          else (radius * cosine) ^ 2 + z * (2 * radius + z))) := by
    intro z hz
    have hz2 : 0 ≤ z * (2 * radius + z) := by positivity
    have hsq : ((radius + z) * cosine) ^ 2 ≤ (radius * cosine) ^ 2 + z * (2 * radius + z) := by
      have : cosine ^ 2 ≤ 1 := by nlinarith
      nlinarith [mul_le_mul_of_nonneg_left this hz2]
    by_cases h : (radius * cosine) ^ 2 + z * (2 * radius + z) ≤ 0
    · simp only [h, decide_true, if_true]
      nlinarith [sq_nonneg ((radius + z) * cosine)]
    · simp only [h, decide_false, Bool.false_eq_true, if_false]
      exact Real.le_sqrt_of_sq_le hsq
  have h1 := root top ht.le
  have h2 := root bottom hb
  have htop : ¬ (radius * cosine) ^ 2 + top * (2 * radius + top) ≤ 0 := not_le.mpr (by positivity)
  simp only [htop, decide_false, Bool.false_eq_true, if_false] at h1 ⊢
  have pos : 0 < √((radius * cosine) ^ 2 + top * (2 * radius + top)) := Real.sqrt_pos.mpr (not_le.mp htop)
  have nonneg := le_trans (by positivity) h2
  rw [sub_nonpos, div_mul_eq_mul_div, div_le_one (by linarith)]
  linarith

end Noether.Generated
