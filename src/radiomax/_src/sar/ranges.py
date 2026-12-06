"""Slant and ground ranges, and where a point on the ground is in a radar image."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from geophysix.constants import STANDARD, Constants
from pipekit_array.arrays import floating_inputs, like, safe_sqrt

from radiomax._src.sar.doppler import zero_doppler_time
from radiomax._src.sar.orbit import read_orbit
from radiomax.exceptions import ValidationError


__all__ = [
    "ground_range",
    "radar_coordinates",
    "slant_range",
]

PRODUCTS = ("grd", "slc")


def slant_range(target: Any, position: Any) -> Any:
    """The distance from a sensor to a target.

    r = ‖S − P‖

    Args:
        target: P, the target's position, m, Earth-centred and Earth-fixed,
            shape (..., 3).
        position: S, the sensor's position, m, in the same frame, shape (..., 3);
            at the zero-Doppler time, it gives the slant range of the image.

    Returns:
        r, m, shape (...).

    Raises:
        ValidationError: If an input does not end in an axis of 3.

    Examples:
        >>> from radiomax.sar import slant_range
        >>> float(slant_range([0.0, 0.0, 0.0], [3.0, 4.0, 12.0]))
        13.0
    """
    xp, (target, position) = floating_inputs(target, position)
    for name, value in (("target", target), ("position", position)):
        if value.ndim == 0 or value.shape[-1] != 3:
            msg = f"{name} must have shape (..., 3), got {value.shape}"
            raise ValidationError(msg)
    offset = position - target
    # r = √((S − P) · (S − P))
    return safe_sqrt(xp.sum(offset * offset, axis=-1), xp)


def ground_range(
    slant: Any,
    azimuth_time: Any,
    srgr_time: Any,
    srgr_origin: Any,
    srgr_coefficients: Any,
) -> Any:
    """The ground range of a slant range, by an annotation's polynomial.

    g(r) = ∑ᵢ cᵢ (r − r₀)ⁱ, i = 0, …, K

    with the coefficients cᵢ and the origin r₀ of the set nearest in azimuth
    time, as a Sentinel-1 GRD annotation gives them (``srgrCoefficients`` and
    ``sr0`` of its coordinate conversion list). g is measured on the ellipsoid
    from the image's first column. Sentinel-1's high-order coefficients reach
    10⁻³⁸ m m⁻⁸, below float32's normal range, so the sets need float64.

    Args:
        slant: r, the slant range, m, shape (...).
        azimuth_time: t, the azimuth time of each range, s, broadcast with
            ``slant``.
        srgr_time: The times of the coefficient sets, s, on the same clock,
            increasing, shape (N_c,).
        srgr_origin: r₀ of each set, m, shape (N_c,).
        srgr_coefficients: cᵢ of each set, m m⁻ⁱ, shape (N_c, K + 1).

    Returns:
        g, m, of the broadcast shape.

    Raises:
        ValidationError: If the shapes of the sets do not match.

    Examples:
        >>> import numpy as np
        >>> from radiomax.sar import ground_range
        >>> # two sets: g = 2 (r − 800 km), then g = 10 + 2 (r − 800 km)
        >>> times = np.asarray([0.0, 10.0])
        >>> origin = np.asarray([8e5, 8e5])
        >>> coefficients = np.asarray([[0.0, 2.0], [10.0, 2.0]])
        >>> ground_range(
        ...     [8e5 + 5.0] * 2, [4.0, 6.0], times, origin, coefficients
        ... ).tolist()
        [10.0, 20.0]
    """
    xp, (slant, azimuth_time, srgr_time, srgr_origin, srgr_coefficients) = (
        floating_inputs(slant, azimuth_time, srgr_time, srgr_origin, srgr_coefficients)
    )
    _check_sets(srgr_time, srgr_origin, srgr_coefficients)
    slant, azimuth_time = xp.broadcast_arrays(slant, azimuth_time)
    shape = slant.shape
    flat_slant = xp.reshape(slant, (-1,))
    flat_time = xp.reshape(azimuth_time, (-1,))
    nearest = _nearest(flat_time, srgr_time, xp)
    origin = xp.take(srgr_origin, nearest)
    coefficients = xp.take(srgr_coefficients, nearest, axis=0)
    # x = r − r₀
    offset = flat_slant - origin
    # Horner: g = c₀ + x (c₁ + x (c₂ + …))
    degree = srgr_coefficients.shape[1] - 1
    ground = coefficients[:, degree]
    for i in range(degree - 1, -1, -1):
        ground = coefficients[:, i] + offset * ground
    return xp.reshape(ground, shape)


def radar_coordinates(
    target: Any,
    annotation: Any,
    *,
    product: str = "grd",
    initial: Any = None,
    iterations: int = 6,
    method: str = "hermite",
    constants: Constants = STANDARD,
) -> tuple[Any, Any]:
    """The line and column at which a SAR image shows a point on the ground.

    ℓ = (t − t₀)/Δt

    j = g(r)/Δg for a GRD image, j = (2r/c − τ₀)/Δτ for an SLC image

    with t the zero-Doppler time (`zero_doppler_time`), r the slant range at it
    (`slant_range`), g its ground range (`ground_range`) and c the speed of
    light. The sub-pixel corrections of Sentinel-1 (the bistatic delay, the
    Doppler shift of the range, the solid Earth tides) are left out.

    The target's height must be ellipsoidal: a Copernicus DEM's heights are
    above the EGM2008 geoid, and a 47 m undulation moves a target by about
    7 GRD pixels at 32.5° of incidence.

    ``annotation`` is any object with these attributes, on one clock for the
    times (the reader's ``S1Annotation`` is one):

    - ``orbit_time``, ``orbit_position``, ``orbit_velocity``: the state vectors
      tₖ (s), Sₖ (m) and Vₖ (m s⁻¹), Earth-fixed, shapes (N_v,), (N_v, 3),
      (N_v, 3);
    - ``first_line_time``, ``azimuth_interval``: t₀ and Δt, s;
    - for GRD, ``ground_spacing``: Δg, m, and ``srgr_time``, ``srgr_origin``,
      ``srgr_coefficients``: the slant-to-ground sets of `ground_range`;
    - for SLC, ``slant_range_time``, ``range_sampling_interval``: τ₀ and Δτ,
      the two-way delay of the first column and the sampling interval, s.

    Args:
        target: P, the target's position, m, Earth-centred and Earth-fixed,
            shape (..., 3).
        annotation: The product's geometry, as above.
        product: ``"grd"`` or ``"slc"``.
        initial: The first iterate of the zero-Doppler time, s, shape (...);
            the middle of the orbit table if not given.
        iterations: The number of Newton steps.
        method: The orbit read-out, ``"hermite"`` or ``"lagrange"``.
        constants: The physical constants; c is ``speed_of_light``.

    Returns:
        ℓ and j, fractional pixels counted from 0 at the first line and the
        first column, each of shape (...).

    Raises:
        ValidationError: If the product is unknown, or as `zero_doppler_time`
            and `ground_range`.

    References:
        Small and Schubert (2022), *Guide to Sentinel-1 Geocoding*,
        UZH-S1-GC-AD, issue 1.11, sections 3 and 4.

    Examples:
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from radiomax.sar import radar_coordinates
        >>> # a sensor flying along x at 7 km/s, 700 km above the plane z = 0
        >>> nodes = np.arange(5) * 10.0
        >>> slc = SimpleNamespace(
        ...     orbit_time=nodes,
        ...     orbit_position=np.stack(
        ...         [7e3 * nodes, 0 * nodes, 7e5 + 0 * nodes], -1
        ...     ),
        ...     orbit_velocity=np.asarray([[7e3, 0.0, 0.0]] * 5),
        ...     first_line_time=10.0,
        ...     azimuth_interval=0.002,
        ...     slant_range_time=2 * 7e5 / 299792458.0,
        ...     range_sampling_interval=1e-7,
        ... )
        >>> line, column = radar_coordinates([1.4e5, 0.0, 0.0], slc, product="slc")
        >>> round(float(line), 6), round(float(column), 6)
        (5000.0, 0.0)
    """
    if product not in PRODUCTS:
        msg = f"product must be one of {list(PRODUCTS)}, got {product!r}"
        raise ValidationError(msg)
    if product == "grd":
        timing = (annotation.ground_spacing,)
    else:
        timing = (annotation.slant_range_time, annotation.range_sampling_interval)
    xp, arrays = floating_inputs(
        target,
        annotation.orbit_time,
        annotation.orbit_position,
        annotation.orbit_velocity,
        annotation.first_line_time,
        annotation.azimuth_interval,
        *timing,
    )
    target, orbit_time, orbit_position, orbit_velocity = arrays[:4]
    first_line_time, azimuth_interval = arrays[4:6]
    time = zero_doppler_time(
        target,
        orbit_time,
        orbit_position,
        orbit_velocity,
        initial=initial,
        iterations=iterations,
        method=method,
    )
    position = _position(time, orbit_time, orbit_position, orbit_velocity, method, xp)
    slant = slant_range(target, position)
    # ℓ = (t − t₀)/Δt
    line = (time - first_line_time) / azimuth_interval
    if product == "grd":
        (ground_spacing,) = arrays[6:]
        ground = ground_range(
            slant,
            time,
            annotation.srgr_time,
            annotation.srgr_origin,
            annotation.srgr_coefficients,
        )
        # j = g(r)/Δg
        return line, ground / ground_spacing
    slant_range_time, range_sampling_interval = arrays[6:]
    light = like(constants.speed_of_light, slant, xp)
    # τ = 2r/c
    delay = 2.0 * slant / light
    # j = (τ − τ₀)/Δτ
    return line, (delay - slant_range_time) / range_sampling_interval


def _position(
    time: Any,
    orbit_time: Any,
    orbit_position: Any,
    orbit_velocity: Any,
    method: str,
    xp: ModuleType,
) -> Any:
    """S(t) of shape (..., 3) at times of shape (...)."""
    flat = xp.reshape(time, (-1,))
    position, _, _ = read_orbit(
        flat, orbit_time, orbit_position, orbit_velocity, method, xp
    )
    return xp.reshape(position, (*time.shape, 3))


def _check_sets(srgr_time: Any, srgr_origin: Any, srgr_coefficients: Any) -> None:
    """Refuse slant-to-ground sets whose shapes do not match."""
    if srgr_time.ndim != 1 or srgr_time.shape[0] < 1:
        msg = f"srgr_time must have shape (N_c,), got {srgr_time.shape}"
        raise ValidationError(msg)
    count = srgr_time.shape[0]
    if srgr_origin.shape != (count,):
        msg = f"srgr_origin must have shape ({count},), got {srgr_origin.shape}"
        raise ValidationError(msg)
    if srgr_coefficients.ndim != 2 or srgr_coefficients.shape[0] != count:
        msg = (
            f"srgr_coefficients must have shape ({count}, K + 1), "
            f"got {srgr_coefficients.shape}"
        )
        raise ValidationError(msg)


def _nearest(time: Any, table: Any, xp: ModuleType) -> Any:
    """The index of the entry of an increasing table nearest each time."""
    count = table.shape[0]
    above = xp.searchsorted(table, time)
    upper = xp.clip(above, 0, count - 1)
    lower = xp.clip(above - 1, 0, count - 1)
    to_lower = xp.abs(time - xp.take(table, lower))
    to_upper = xp.abs(xp.take(table, upper) - time)
    return xp.where(to_lower <= to_upper, lower, upper)
