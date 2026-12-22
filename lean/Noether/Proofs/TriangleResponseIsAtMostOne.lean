import Noether
import Noether.Generated.TriangleResponseIsAtMostOne

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: triangle_response_is_at_most_one_never_positive stmt-hash=508650611cf1
theorem triangle_response_is_at_most_one_never_positive (wavelength : ℝ) (centre : ℝ) (width : ℝ) (hyp0 : width > (0 : ℝ)) (hdom0 : (width) ≠ 0) :
    ((if (decide (((1 : ℝ) - (((2 : ℝ) * (abs (wavelength - centre))) / width)) > (0 : ℝ))) then ((1 : ℝ) - (((2 : ℝ) * (abs (wavelength - centre))) / width)) else (0 : ℝ)) - (1 : ℝ)) ≤ (0 : ℝ) := by
  have hw : 0 < width := hyp0
  have h : 0 ≤ 2 * |wavelength - centre| / width := by positivity
  split_ifs <;> linarith

end Noether.Generated
