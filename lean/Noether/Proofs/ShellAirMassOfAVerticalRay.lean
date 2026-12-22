import Noether
import Noether.Generated.ShellAirMassOfAVerticalRay

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: shell_air_mass_of_a_vertical_ray_is_zero stmt-hash=9f9a1a3a3d33
theorem shell_air_mass_of_a_vertical_ray_is_zero (bottom : ℝ) (top : ℝ) (radius : ℝ) (hyp0 : radius > (0 : ℝ)) (hyp1 : bottom ≥ (0 : ℝ)) (hyp2 : bottom < top) (hdom0 : (((if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top)))))) + (if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom)))))))) ≠ 0) (hdom1 : ((if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))))) ≥ 0) (hdom2 : ((if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))))) ≥ 0) :
    ((if true then (((((2 : ℝ) * radius) + top) + bottom) / ((if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (1 : ℝ)) ^ (2 : ℕ)) + (top * (((2 : ℝ) * radius) + top)))))) + (if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (0 : ℝ) else (Real.sqrt (if (decide ((((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom))) ≤ (0 : ℝ))) then (1 : ℝ) else (((radius * (1 : ℝ)) ^ (2 : ℕ)) + (bottom * (((2 : ℝ) * radius) + bottom)))))))) else Noether.nan) - (1 : ℝ)) = (0 : ℝ) := by
  have hr : 0 < radius := hyp0
  have hb : 0 ≤ bottom := hyp1
  have ht : 0 < top := lt_of_le_of_lt hb hyp2
  -- r² + z (2r + z) = (r + z)²
  have square : ∀ z : ℝ, (radius * 1) ^ 2 + z * (2 * radius + z) = (radius + z) ^ 2 := by intro z; ring
  simp only [square]
  have p1 : ¬ (radius + top) ^ 2 ≤ 0 := not_le.mpr (by positivity)
  have p2 : ¬ (radius + bottom) ^ 2 ≤ 0 := not_le.mpr (by positivity)
  simp only [p1, p2, decide_false, Bool.false_eq_true, if_true, if_false]
  rw [Real.sqrt_sq (by positivity), Real.sqrt_sq (by positivity)]
  field_simp
  ring

end Noether.Generated
