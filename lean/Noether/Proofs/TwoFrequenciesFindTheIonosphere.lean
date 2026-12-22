import Noether
import Noether.Generated.TwoFrequenciesFindTheIonosphere

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: two_frequencies_find_the_ionosphere_is_zero stmt-hash=d782540aac74
theorem two_frequencies_find_the_ionosphere_is_zero (true_range : ℝ) (content : ℝ) (f1 : ℝ) (f2 : ℝ) (hyp0 : f1 > (0 : ℝ)) (hyp1 : f2 > (0 : ℝ)) (hyp2 : f1 ≠ f2) (hdom0 : (((((if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f1 else (2 : ℝ)) - (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))) / (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))) * (((if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f1 else (2 : ℝ)) + (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))) / (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))))) ≠ 0) (hdom1 : ((if (decide (f1 > (0 : ℝ))) then f1 else (1 : ℝ))) ≠ 0) (hdom2 : ((if (decide (f2 > (0 : ℝ))) then f2 else (1 : ℝ))) ≠ 0) (hdom3 : ((if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))) ≠ 0) :
    ((if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then (((true_range - (if (decide (f1 > (0 : ℝ))) then ((((-40.308) : ℝ) * (content / (if (decide (f1 > (0 : ℝ))) then f1 else (1 : ℝ)))) / (if (decide (f1 > (0 : ℝ))) then f1 else (1 : ℝ))) else Noether.nan)) - (true_range - (if (decide (f2 > (0 : ℝ))) then ((((-40.308) : ℝ) * (content / (if (decide (f2 > (0 : ℝ))) then f2 else (1 : ℝ)))) / (if (decide (f2 > (0 : ℝ))) then f2 else (1 : ℝ))) else Noether.nan))) / ((((if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f1 else (2 : ℝ)) - (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))) / (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))) * (((if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f1 else (2 : ℝ)) + (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))) / (if (((decide (f1 > (0 : ℝ))) && (decide (f2 > (0 : ℝ)))) && (decide (f1 ≠ f2))) then f2 else (1 : ℝ))))) else Noether.nan) - (if (decide (f1 > (0 : ℝ))) then ((((-40.308) : ℝ) * (content / (if (decide (f1 > (0 : ℝ))) then f1 else (1 : ℝ)))) / (if (decide (f1 > (0 : ℝ))) then f1 else (1 : ℝ))) else Noether.nan)) = (0 : ℝ) := by
  have h1 : 0 < f1 := hyp0
  have h2 : 0 < f2 := hyp1
  have hd : f1 - f2 ≠ 0 := sub_ne_zero.mpr hyp2
  have hs : f1 + f2 ≠ 0 := by positivity
  simp only [h1, h2, hyp2, gt_iff_lt, ne_eq, not_false_eq_true, decide_true, Bool.and_self, if_true]
  field_simp
  ring

end Noether.Generated
