import Noether
import Noether.Generated.DryCorrectionShortensTheRange

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: dry_correction_shortens_the_range_never_positive stmt-hash=9b1c52dcfe34
theorem dry_correction_shortens_the_range_never_positive (pressure : ℝ) (lat : ℝ) (hyp0 : pressure ≥ (0 : ℝ)) :
    ((((-2.277e-05) : ℝ) * pressure) * ((1 : ℝ) + ((0.0026 : ℝ) * (Real.cos ((2 : ℝ) * (lat * (0.017453292519943295 : ℝ))))))) ≤ (0 : ℝ) := by
  have hc := Real.neg_one_le_cos (2 * (lat * 0.017453292519943295))
  have h : 0 ≤ pressure * (1 + 0.0026 * Real.cos (2 * (lat * 0.017453292519943295))) :=
    mul_nonneg hyp0 (by linarith)
  nlinarith [h]

end Noether.Generated
