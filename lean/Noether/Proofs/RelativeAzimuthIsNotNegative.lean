import Noether
import Noether.Generated.RelativeAzimuthIsNotNegative

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- `fmod` leaves less than one turn. -/
private theorem abs_fmod_lt (x : ℝ) : |Noether.fmod x 360| < 360 := by
  unfold Noether.fmod Noether.trunc
  have e : x = 360 * (x / 360) := by ring
  generalize x / 360 = q at e
  subst e
  rw [abs_lt]
  split_ifs with h
  · constructor <;> nlinarith [Int.floor_le q, Int.lt_floor_add_one q]
  · constructor <;> nlinarith [Int.le_ceil q, Int.ceil_lt_add_one q]

-- noether: relative_azimuth_is_not_negative_never_positive stmt-hash=4eac5e2ebd83
theorem relative_azimuth_is_not_negative_never_positive (view : ℝ) (sun : ℝ) (hdom0 : ((360 : ℝ)) ≠ 0) :
    ((fun x => -x) ((180 : ℝ) - (abs ((if ((decide ((decide ((Noether.fmod (view - sun) (360 : ℝ)) < (0 : ℝ))) ≠ false)) && (decide ((Noether.fmod (view - sun) (360 : ℝ)) ≠ (0 : ℝ)))) then ((Noether.fmod (view - sun) (360 : ℝ)) + (360 : ℝ)) else (Noether.fmod (view - sun) (360 : ℝ))) - (180 : ℝ))))) ≤ (0 : ℝ) := by
  have h := abs_lt.mp (abs_fmod_lt (view - sun))
  generalize Noether.fmod (view - sun) 360 = r at *
  rcases lt_trichotomy r 0 with hr | hr | hr
  · simp only [hr, ne_of_lt hr, ne_eq, not_false_eq_true, decide_true, reduceCtorEq, Bool.and_self, if_true]
    have : |r + 360 - 180| ≤ 180 := abs_le.mpr ⟨by linarith [h.1], by linarith⟩
    linarith
  · subst hr; norm_num [abs_of_nonneg]
  · have : |r - 180| ≤ 180 := abs_le.mpr ⟨by linarith, by linarith [h.2]⟩
    simp [not_lt.mpr hr.le]
    linarith

end Noether.Generated
