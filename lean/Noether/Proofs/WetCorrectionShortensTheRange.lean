import Noether
import Noether.Generated.WetCorrectionShortensTheRange

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: wet_correction_shortens_the_range_never_positive stmt-hash=30ec2942c330
theorem wet_correction_shortens_the_range_never_positive (column : ℝ) (temperature : ℝ) (hyp0 : temperature > (0 : ℝ)) (hyp1 : column ≥ (0 : ℝ)) (hdom0 : ((if (decide (temperature > (0 : ℝ))) then temperature else (1 : ℝ))) ≠ 0) :
    (if (decide (temperature > (0 : ℝ))) then ((((-0.00046152280831345606) : ℝ) * ((0.17 : ℝ) + ((3776 : ℝ) / (if (decide (temperature > (0 : ℝ))) then temperature else (1 : ℝ))))) * column) else Noether.nan) ≤ (0 : ℝ) := by
  have hc : 0 ≤ column := hyp1
  have ht : 0 < temperature := hyp0
  simp only [ht, gt_iff_lt, decide_true, if_true]
  have h : 0 ≤ (0.17 + 3776 / temperature) * column := by positivity
  nlinarith [h]

end Noether.Generated
