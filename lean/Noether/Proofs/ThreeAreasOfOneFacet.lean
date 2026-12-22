import Noether
import Noether.Generated.ThreeAreasOfOneFacet

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: three_areas_of_one_facet_is_zero stmt-hash=8b26e19fd807
theorem three_areas_of_one_facet_is_zero (sigma0 : ℝ) (incidence : ℝ) (hyp0 : sigma0 > (0 : ℝ)) (hyp1 : incidence > (0 : ℝ)) (hyp2 : incidence < (90 : ℝ)) (hdom0 : ((sigma0 / (if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then (Real.sin ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then incidence else (45 : ℝ)) * (0.017453292519943295 : ℝ))) else Noether.nan))) ≠ 0) (hdom1 : ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then (Real.sin ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then incidence else (45 : ℝ)) * (0.017453292519943295 : ℝ))) else Noether.nan)) ≠ 0) (hdom2 : ((sigma0 / (if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then (Real.cos ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then incidence else (45 : ℝ)) * (0.017453292519943295 : ℝ))) else Noether.nan))) ≠ 0) (hdom3 : ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then (Real.cos ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then incidence else (45 : ℝ)) * (0.017453292519943295 : ℝ))) else Noether.nan)) ≠ 0) :
    ((((sigma0 / (sigma0 / (if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then (Real.sin ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then incidence else (45 : ℝ)) * (0.017453292519943295 : ℝ))) else Noether.nan))) ^ (2 : ℕ)) + ((sigma0 / (sigma0 / (if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then (Real.cos ((if ((decide (incidence > (0 : ℝ))) && (decide (incidence < (90 : ℝ)))) then incidence else (45 : ℝ)) * (0.017453292519943295 : ℝ))) else Noether.nan))) ^ (2 : ℕ))) - (1 : ℝ)) = (0 : ℝ) := by
  have h0 : sigma0 ≠ 0 := ne_of_gt hyp0
  have h1 : 0 < incidence := hyp1
  simp only [h1, hyp2, gt_iff_lt, decide_true, Bool.and_self, if_true] at *
  have key := Real.sin_sq_add_cos_sq (incidence * 0.017453292519943295)
  generalize Real.sin (incidence * 0.017453292519943295) = s at *
  generalize Real.cos (incidence * 0.017453292519943295) = c at *
  have hs : s ≠ 0 := by intro h; simp_all
  have hc : c ≠ 0 := by intro h; simp_all
  field_simp
  linarith

end Noether.Generated
