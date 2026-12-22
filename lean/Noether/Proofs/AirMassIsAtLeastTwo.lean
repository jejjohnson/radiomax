import Noether
import Noether.Generated.AirMassIsAtLeastTwo

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- Up to 80°, 1/cos θ is 1 or more: half the angle is below 0.7, where
cos y ≥ 1 − y²/2 − 5y⁴/96 > 0.74, and cos θ = 2 cos²(θ/2) − 1. -/
private theorem one_le_secant (θ : ℝ) (h : |θ| < 80) : 1 ≤ 1 / Real.cos (θ * 0.017453292519943295) := by
  obtain ⟨y, hy⟩ : ∃ y, y = θ * 0.017453292519943295 / 2 := ⟨_, rfl⟩
  obtain ⟨lo, hi⟩ := abs_lt.mp h
  have hy7 : |y| ≤ 0.7 := by rw [hy, abs_le]; constructor <;> linarith
  have hy2 : y ^ 2 ≤ 0.49 := by rw [← sq_abs]; nlinarith [abs_nonneg y]
  have hy4 : |y| ^ 4 ≤ 0.2401 := by
    have e : |y| ^ 4 = (y ^ 2) ^ 2 := by rw [← sq_abs y]; ring
    rw [e]; nlinarith [sq_nonneg y]
  have near := (abs_le.mp (Real.cos_bound (by linarith : |y| ≤ 1))).1
  have half : 0.74 ≤ Real.cos y := by linarith
  have hc : 0 < Real.cos (θ * 0.017453292519943295) := by
    rw [show θ * 0.017453292519943295 = 2 * y by rw [hy]; ring, Real.cos_two_mul]
    nlinarith
  exact (one_le_div hc).mpr (Real.cos_le_one _)

-- noether: air_mass_is_at_least_two_never_positive stmt-hash=68840484a657
theorem air_mass_is_at_least_two_never_positive (sun : ℝ) (view : ℝ) (hyp0 : sun > ((-80) : ℝ)) (hyp1 : sun < (80 : ℝ)) (hyp2 : view > ((-80) : ℝ)) (hyp3 : view < (80 : ℝ)) (hdom0 : ((Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then sun else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) ≠ 0) (hdom1 : ((Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then view else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) ≠ 0) :
    ((2 : ℝ) - (if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then (((1 : ℝ) / (Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then sun else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) + ((1 : ℝ) / (Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then view else (0 : ℝ)) * (0.017453292519943295 : ℝ))))) else Noether.nan)) ≤ (0 : ℝ) := by
  have hs : |sun| < 80 := abs_lt.mpr ⟨hyp0, hyp1⟩
  have hs' : |sun| < 90 := by linarith
  have hv : |view| < 80 := abs_lt.mpr ⟨hyp2, hyp3⟩
  have hv' : |view| < 90 := by linarith
  simp only [hs', hv', decide_true, Bool.and_self, if_true]
  linarith [one_le_secant sun hs, one_le_secant view hv]

end Noether.Generated
