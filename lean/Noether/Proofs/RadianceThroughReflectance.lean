import Noether
import Noether.Generated.RadianceThroughReflectance

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: radiance_through_reflectance_is_zero stmt-hash=1fcefc87a577
theorem radiance_through_reflectance_is_zero (radiance : ℝ) (irradiance : ℝ) (zenith : ℝ) (distance : ℝ) (hyp0 : zenith > ((-85) : ℝ)) (hyp1 : zenith < (85 : ℝ)) (hyp2 : irradiance ≠ (0 : ℝ)) (hyp3 : distance ≠ (0 : ℝ)) (hdom0 : (((3.141592653589793 : ℝ) * (distance ^ (2 : ℕ)))) ≠ 0) (hdom1 : ((irradiance * (Real.cos ((if (decide ((abs zenith) < (85 : ℝ))) then zenith else (0 : ℝ)) * (0.017453292519943295 : ℝ))))) ≠ 0) :
    ((((if (decide ((abs zenith) < (85 : ℝ))) then ((((3.141592653589793 : ℝ) * radiance) * (distance ^ (2 : ℕ))) / (irradiance * (Real.cos ((if (decide ((abs zenith) < (85 : ℝ))) then zenith else (0 : ℝ)) * (0.017453292519943295 : ℝ))))) else Noether.nan) * (irradiance * (Real.cos (zenith * (0.017453292519943295 : ℝ))))) / ((3.141592653589793 : ℝ) * (distance ^ (2 : ℕ)))) - radiance) = (0 : ℝ) := by
  have hz : |zenith| < 85 := abs_lt.mpr ⟨hyp0, hyp1⟩
  simp only [hz, decide_true, if_true] at *
  have hc : Real.cos (zenith * 0.017453292519943295) ≠ 0 := by
    intro h; simp_all
  field_simp
  ring

end Noether.Generated
