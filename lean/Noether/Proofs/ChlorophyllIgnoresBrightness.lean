import Noether
import Noether.Generated.ChlorophyllIgnoresBrightness

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: chlorophyll_ignores_brightness_is_zero stmt-hash=b48d5785dbe3
theorem chlorophyll_ignores_brightness_is_zero (blue : ℝ) (green : ℝ) (scale : ℝ) (a0 : ℝ) (a1 : ℝ) (a2 : ℝ) (hyp0 : blue > (0 : ℝ)) (hyp1 : green > (0 : ℝ)) (hyp2 : scale > (0 : ℝ)) (hdom0 : ((if ((decide ((scale * blue) > (0 : ℝ))) && (decide ((scale * green) > (0 : ℝ)))) then (scale * blue) else (1 : ℝ))) > 0) (hdom1 : ((if ((decide ((scale * blue) > (0 : ℝ))) && (decide ((scale * green) > (0 : ℝ)))) then (scale * green) else (1 : ℝ))) > 0) (hdom2 : ((if ((decide (blue > (0 : ℝ))) && (decide (green > (0 : ℝ)))) then blue else (1 : ℝ))) > 0) (hdom3 : ((if ((decide (blue > (0 : ℝ))) && (decide (green > (0 : ℝ)))) then green else (1 : ℝ))) > 0) :
    ((if ((decide ((scale * blue) > (0 : ℝ))) && (decide ((scale * green) > (0 : ℝ)))) then (Real.exp (((((a2 * (((Real.log (if ((decide ((scale * blue) > (0 : ℝ))) && (decide ((scale * green) > (0 : ℝ)))) then (scale * blue) else (1 : ℝ))) * (0.4342944819032518 : ℝ)) - ((Real.log (if ((decide ((scale * blue) > (0 : ℝ))) && (decide ((scale * green) > (0 : ℝ)))) then (scale * green) else (1 : ℝ))) * (0.4342944819032518 : ℝ)))) + a1) * (((Real.log (if ((decide ((scale * blue) > (0 : ℝ))) && (decide ((scale * green) > (0 : ℝ)))) then (scale * blue) else (1 : ℝ))) * (0.4342944819032518 : ℝ)) - ((Real.log (if ((decide ((scale * blue) > (0 : ℝ))) && (decide ((scale * green) > (0 : ℝ)))) then (scale * green) else (1 : ℝ))) * (0.4342944819032518 : ℝ)))) + a0) * (2.302585092994046 : ℝ))) else Noether.nan) - (if ((decide (blue > (0 : ℝ))) && (decide (green > (0 : ℝ)))) then (Real.exp (((((a2 * (((Real.log (if ((decide (blue > (0 : ℝ))) && (decide (green > (0 : ℝ)))) then blue else (1 : ℝ))) * (0.4342944819032518 : ℝ)) - ((Real.log (if ((decide (blue > (0 : ℝ))) && (decide (green > (0 : ℝ)))) then green else (1 : ℝ))) * (0.4342944819032518 : ℝ)))) + a1) * (((Real.log (if ((decide (blue > (0 : ℝ))) && (decide (green > (0 : ℝ)))) then blue else (1 : ℝ))) * (0.4342944819032518 : ℝ)) - ((Real.log (if ((decide (blue > (0 : ℝ))) && (decide (green > (0 : ℝ)))) then green else (1 : ℝ))) * (0.4342944819032518 : ℝ)))) + a0) * (2.302585092994046 : ℝ))) else Noether.nan)) = (0 : ℝ) := by
  have hb : 0 < blue := hyp0
  have hg : 0 < green := hyp1
  have hs : 0 < scale := hyp2
  have hsb : 0 < scale * blue := mul_pos hs hb
  have hsg : 0 < scale * green := mul_pos hs hg
  simp only [hb, hg, hsb, hsg, gt_iff_lt, decide_true, Bool.and_self, if_true]
  have key : Real.log (scale * blue) * 0.4342944819032518 - Real.log (scale * green) * 0.4342944819032518
      = Real.log blue * 0.4342944819032518 - Real.log green * 0.4342944819032518 := by
    rw [Real.log_mul hs.ne' hb.ne', Real.log_mul hs.ne' hg.ne']
    ring
  rw [key, sub_self]

end Noether.Generated
