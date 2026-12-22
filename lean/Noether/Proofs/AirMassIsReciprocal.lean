import Noether
import Noether.Generated.AirMassIsReciprocal

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: air_mass_is_reciprocal_is_zero stmt-hash=2317601225d0
theorem air_mass_is_reciprocal_is_zero (sun : ℝ) (view : ℝ) (hyp0 : sun > ((-90) : ℝ)) (hyp1 : sun < (90 : ℝ)) (hyp2 : view > ((-90) : ℝ)) (hyp3 : view < (90 : ℝ)) (hdom0 : ((Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then sun else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) ≠ 0) (hdom1 : ((Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then view else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) ≠ 0) (hdom2 : ((Real.cos ((if ((decide ((abs view) < (90 : ℝ))) && (decide ((abs sun) < (90 : ℝ)))) then view else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) ≠ 0) (hdom3 : ((Real.cos ((if ((decide ((abs view) < (90 : ℝ))) && (decide ((abs sun) < (90 : ℝ)))) then sun else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) ≠ 0) :
    ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then (((1 : ℝ) / (Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then sun else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) + ((1 : ℝ) / (Real.cos ((if ((decide ((abs sun) < (90 : ℝ))) && (decide ((abs view) < (90 : ℝ)))) then view else (0 : ℝ)) * (0.017453292519943295 : ℝ))))) else Noether.nan) - (if ((decide ((abs view) < (90 : ℝ))) && (decide ((abs sun) < (90 : ℝ)))) then (((1 : ℝ) / (Real.cos ((if ((decide ((abs view) < (90 : ℝ))) && (decide ((abs sun) < (90 : ℝ)))) then view else (0 : ℝ)) * (0.017453292519943295 : ℝ)))) + ((1 : ℝ) / (Real.cos ((if ((decide ((abs view) < (90 : ℝ))) && (decide ((abs sun) < (90 : ℝ)))) then sun else (0 : ℝ)) * (0.017453292519943295 : ℝ))))) else Noether.nan)) = (0 : ℝ) := by
  have hs : |sun| < 90 := abs_lt.mpr ⟨hyp0, hyp1⟩
  have hv : |view| < 90 := abs_lt.mpr ⟨hyp2, hyp3⟩
  simp only [hs, hv, decide_true, Bool.and_self, if_true]
  ring

end Noether.Generated
