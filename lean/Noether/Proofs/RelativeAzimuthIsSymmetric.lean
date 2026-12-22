import Noether
import Noether.Generated.RelativeAzimuthIsSymmetric

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

/-- Exchanging the two azimuths turns the remainder around. -/
private theorem fmod_swap (x y : ℝ) : Noether.fmod (y - x) 360 = -Noether.fmod (x - y) 360 := by
  have e : (y - x) / 360 = -((x - y) / 360) := by ring
  have ht : Noether.trunc (-((x - y) / 360)) = -Noether.trunc ((x - y) / 360) := by
    generalize (x - y) / 360 = q
    unfold Noether.trunc
    rcases lt_trichotomy q 0 with h | h | h
    · rw [if_pos (by linarith), if_neg (by linarith), Int.floor_neg]; push_cast; ring
    · subst h; simp
    · rw [if_neg (by linarith), if_pos h.le, Int.ceil_neg]; push_cast; ring
  unfold Noether.fmod
  rw [e, ht]
  ring

-- noether: relative_azimuth_is_symmetric_is_zero stmt-hash=95571e122980
theorem relative_azimuth_is_symmetric_is_zero (view : ℝ) (sun : ℝ) (hdom0 : ((360 : ℝ)) ≠ 0) :
    (((180 : ℝ) - (abs ((if ((decide ((decide ((Noether.fmod (view - sun) (360 : ℝ)) < (0 : ℝ))) ≠ false)) && (decide ((Noether.fmod (view - sun) (360 : ℝ)) ≠ (0 : ℝ)))) then ((Noether.fmod (view - sun) (360 : ℝ)) + (360 : ℝ)) else (Noether.fmod (view - sun) (360 : ℝ))) - (180 : ℝ)))) - ((180 : ℝ) - (abs ((if ((decide ((decide ((Noether.fmod (sun - view) (360 : ℝ)) < (0 : ℝ))) ≠ false)) && (decide ((Noether.fmod (sun - view) (360 : ℝ)) ≠ (0 : ℝ)))) then ((Noether.fmod (sun - view) (360 : ℝ)) + (360 : ℝ)) else (Noether.fmod (sun - view) (360 : ℝ))) - (180 : ℝ))))) = (0 : ℝ) := by
  rw [fmod_swap view sun]
  generalize Noether.fmod (view - sun) 360 = r
  rcases lt_trichotomy r 0 with hr | hr | hr
  · have h1 : ¬ -r < 0 := by linarith
    simp only [hr, ne_of_lt hr, h1, ne_eq, not_false_eq_true, decide_true, decide_false, reduceCtorEq, not_true_eq_false, Bool.and_self, Bool.false_and, if_true, if_false, Bool.false_eq_true]
    rw [show r + 360 - 180 = -(-r - 180) by ring, abs_neg]
    ring
  · subst hr; simp
  · have h1 : ¬ r < 0 := by linarith
    have h2 : -r < 0 := by linarith
    simp only [h1, h2, ne_of_lt h2, ne_eq, not_false_eq_true, decide_true, decide_false, reduceCtorEq, not_true_eq_false, Bool.and_self, Bool.false_and, if_true, if_false, Bool.false_eq_true]
    rw [show -r + 360 - 180 = -(r - 180) by ring, abs_neg]
    ring

end Noether.Generated
