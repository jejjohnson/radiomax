"""Layover and shadow: where a SAR image mixes the terrain, or sees none of it."""

from __future__ import annotations

from typing import Any

from pipekit_array.arrays import (
    cumulative_max,
    floating_inputs,
    like,
    namespace_of,
    stop_gradient,
)
from pipekit_array.kernels import elementwise

from radiomax._src.numerics import to_radians
from radiomax.exceptions import ValidationError


__all__ = [
    "active_layover",
    "layover_shadow_mask",
    "profile_masks",
]


@elementwise()
def active_layover(
    slope_towards_sensor: Any, incidence_angle: Any, *, degrees: bool = True
) -> Any:
    """Whether a facet is in active layover, by the slope rule.

    active layover ⇔ β ≥ θ

    with β the terrain's slope towards the sensor in the range direction (the
    angle by which it rises away from the sensor, arctan ∂z/∂x, x the ground
    range and z the height above the ellipsoid) and θ the ellipsoid incidence
    at the facet: the angle between the line of sight and the ellipsoid's
    normal there. A step along the facet changes the slant range by
    sin(θ − β) per metre, so where β ≥ θ the slant range does not grow with the
    ground range, ∂r/∂x ≤ 0, and the facet's top is imaged before its foot.
    On a curved Earth θ is larger than the look angle α at the sensor, by the
    angle between the sensor's nadir and the facet seen from the Earth's
    centre (about 4° at 35° of incidence from 693 km), so α in place of θ
    flags slopes between the two that are not in layover. The rule needs no
    neighbours; passive layover and shadow do (`profile_masks`).

    Args:
        slope_towards_sensor: β, degrees (radians with ``degrees=False``);
            negative on a slope facing away.
        incidence_angle: θ, the ellipsoid incidence at the facet, degrees
            (radians with ``degrees=False``); not the look angle at the
            sensor.
        degrees: Whether the angles are in degrees.

    Returns:
        A boolean array; False where an input is NaN.

    Examples:
        >>> from radiomax.sar import active_layover
        >>> active_layover([10.0, 35.0, 50.0, -60.0], 35.0).tolist()
        [False, True, True, False]
    """
    xp, (slope_towards_sensor, incidence_angle) = floating_inputs(
        slope_towards_sensor, incidence_angle
    )
    slope = to_radians(slope_towards_sensor, xp, degrees=degrees)
    incidence = to_radians(incidence_angle, xp, degrees=degrees)
    return slope >= incidence


def profile_masks(look_angle_profile: Any, range_profile: Any) -> tuple[Any, Any]:
    """Layover and shadow along range lines, from their look angles and ranges.

    layover at j ⇔ r_j ≤ max_{k<j} r_k or r_j ≥ min_{k>j} r_k

    shadow at j ⇔ α_j < max_{k<j} α_k

    along each line, its samples ordered from near range to far range, with r
    the slant range and α the look angle from the sensor's vertical, the
    angle that orders what the sensor sees, so shadow is right on a curved
    Earth as well. A sample
    is in layover when another sample of its line is imaged at the same slant
    range: active layover, where the range falls as the ground range grows,
    and passive layover, where a sample nearer or farther away shares a range
    with an active one. It is in shadow when a sample nearer the sensor is
    seen at a larger look angle and hides it. Each line is the DEM resampled
    along a range line at the azimuth time of the image line, as ISCE3 does on
    a grid twice as fine as the image; its spacing is the caller's.

    Args:
        look_angle_profile: α along each line, in any one angle unit, shape
            (..., samples).
        range_profile: r along each line, m, of the same shape.

    Returns:
        The layover mask and the shadow mask, booleans of shape
        (..., samples). A NaN spreads along its line through the running
        maxima and turns the comparisons it reaches to False, so fill or cut
        a line's invalid samples first.

    Raises:
        ValidationError: If the shapes differ or have no samples axis.

    References:
        Shiroma, Lavalle and Buckley (2022), An area-based projection algorithm
        for SAR radiometric terrain correction and geocoding, *IEEE TGRS* 60,
        doi:10.1109/TGRS.2022.3147472.

    Examples:
        >>> import numpy as np
        >>> from radiomax.sar import profile_masks
        >>> # a peak at the third sample: its top is imaged before its foot,
        >>> # and it hides the fourth sample
        >>> look = np.asarray([30.0, 31.0, 33.0, 32.0, 34.0])
        >>> slant = np.asarray([800.0, 810.0, 805.0, 820.0, 830.0])
        >>> layover, shadow = profile_masks(look, slant)
        >>> layover.tolist(), shadow.tolist()
        ([False, True, True, False, False], [False, False, False, True, False])
    """
    _, (look_angle_profile, range_profile) = floating_inputs(
        look_angle_profile, range_profile
    )
    if look_angle_profile.ndim == 0 or look_angle_profile.shape != range_profile.shape:
        msg = (
            "look_angle_profile and range_profile must have one shape "
            f"(..., samples), got {look_angle_profile.shape} and {range_profile.shape}"
        )
        raise ValidationError(msg)
    # the masks are steps, so no derivative goes through them; holding the
    # inputs constant also keeps torch from detaching the caller's tensors
    look_angle_profile = stop_gradient(look_angle_profile)
    range_profile = stop_gradient(range_profile)
    # max_{k<j} r_k: the farthest range before each sample
    farthest_before = _exclusive_max(range_profile, reverse=False)
    # min_{k>j} r_k = −max_{k>j} (−r_k): the nearest range after it
    nearest_after = -_exclusive_max(-range_profile, reverse=True)
    layover = (range_profile <= farthest_before) | (range_profile >= nearest_after)
    # max_{k<j} α_k: the steepest look before each sample
    steepest_before = _exclusive_max(look_angle_profile, reverse=False)
    shadow = look_angle_profile < steepest_before
    return layover, shadow


def layover_shadow_mask(layover: Any, shadow: Any) -> Any:
    """One band of layover and shadow in ISCE3's convention, as OPERA gives it.

    m = 1 shadow + 2 layover: 0 neither, 1 shadow, 2 layover, 3 both

    Args:
        layover: Whether each pixel is in layover, booleans.
        shadow: Whether it is in shadow, booleans of a shape that broadcasts
            with ``layover``.

    Returns:
        m, uint8, of the broadcast shape.

    Examples:
        >>> from radiomax.sar import layover_shadow_mask
        >>> layover_shadow_mask(
        ...     [False, False, True, True], [False, True, False, True]
        ... ).tolist()
        [0, 1, 2, 3]
    """
    xp, (layover, shadow) = floating_inputs(layover, shadow)
    layover, shadow = xp.broadcast_arrays(layover, shadow)
    shadow_bit = xp.astype(shadow != 0, xp.uint8)
    layover_bit = xp.astype(layover != 0, xp.uint8)
    return shadow_bit + layover_bit * 2


def _exclusive_max(x: Any, *, reverse: bool) -> Any:
    """max_{k<j} x_k along the last axis (max_{k>j} with ``reverse``), −∞ first."""
    xp = namespace_of(x)
    running = cumulative_max(x, axis=-1, reverse=reverse)
    # no sample comes before the first one: −∞
    edge = xp.zeros_like(x[..., :1]) - like(xp.inf, x, xp)
    if reverse:
        return xp.concat([running[..., 1:], edge], axis=-1)
    return xp.concat([edge, running[..., :-1]], axis=-1)
