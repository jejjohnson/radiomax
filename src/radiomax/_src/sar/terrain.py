"""The terrain's angles to a SAR and its areas, for terrain-flattened backscatter."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from pipekit_array.arrays import floating_inputs, safe_atan2, safe_sqrt
from pipekit_array.kernels import elementwise

from radiomax._src.numerics import full_turn, to_radians
from radiomax.exceptions import ValidationError


__all__ = [
    "facet_area",
    "gamma_area",
    "local_angles",
]


def local_angles(
    target: Any,
    position: Any,
    velocity: Any,
    terrain_normal: Any,
    *,
    right_looking: bool = True,
    degrees: bool = True,
) -> tuple[Any, Any]:
    """The local incidence and projection angles of the terrain under a SAR.

    cos θ_loc = n̂_T · ℓ̂, cos ψ = ±n̂_T · (v̂ × ℓ̂)/‖v̂ × ℓ̂‖

    with ℓ̂ = (S − P)/‖S − P‖ the line of sight from the target to the sensor,
    v̂ = V/‖V‖ the along-track direction and n̂_T the terrain's unit normal; the
    sign is + for a right-looking sensor. θ_loc is the angle between the
    normal and the line of sight, and ψ the angle between the normal and the
    normal of the slant-range image plane. On flat ground θ_loc is the
    ellipsoid incidence θ and ψ = 90° − θ. Both angles come from ``atan2``, so
    they keep their precision near 0° and 90°.

    Ulander's slope correction is σ⁰_T = β⁰ cos ψ and γ⁰_T = β⁰ cos ψ / cos θ_loc,
    for scenes without layover; `gamma_area` gives Small's area projection.

    Args:
        target: P, the terrain's position, m, Earth-centred and Earth-fixed,
            shape (..., 3).
        position: S, the sensor's position at the target's zero-Doppler time,
            m, shape (..., 3).
        velocity: V, the sensor's velocity then, m s⁻¹, shape (..., 3).
        terrain_normal: n_T, the terrain's normal pointing up, of any length,
            shape (..., 3), such as `facet_area`'s.
        right_looking: Whether the sensor looks to the right of its track, as
            Sentinel-1 does.
        degrees: Whether to return degrees rather than radians.

    Returns:
        θ_loc and ψ, degrees (radians with ``degrees=False``), each in
        [0°, 180°] and of shape (...). θ_loc > 90° is a facet facing away from
        the sensor.

    Raises:
        ValidationError: If an input does not end in an axis of 3.

    References:
        Ulander (1996), Radiometric slope correction of synthetic-aperture radar
        images, *IEEE TGRS* 34(5), 1115–1122, doi:10.1109/36.536527.

    Examples:
        >>> import numpy as np
        >>> from radiomax.sar import local_angles
        >>> # flat ground; the sensor 700 km up and 700 km to the left of the track
        >>> theta, psi = local_angles(
        ...     [0.0, 0.0, 0.0], [0.0, 7e5, 7e5], [7e3, 0.0, 0.0], [0.0, 0.0, 1.0]
        ... )
        >>> round(float(theta), 9), round(float(psi), 9)
        (45.0, 45.0)
    """
    xp, (target, position, velocity, terrain_normal) = floating_inputs(
        target, position, velocity, terrain_normal
    )
    named = {
        "target": target,
        "position": position,
        "velocity": velocity,
        "terrain_normal": terrain_normal,
    }
    _check_vectors(named)
    sight = _unit(position - target, xp)
    along = _unit(velocity, xp)
    normal = _unit(terrain_normal, xp)
    # m̂ = ±(v̂ × ℓ̂)/‖v̂ × ℓ̂‖, the normal of the slant-range image plane
    plane = _unit(_cross(along, sight, xp), xp)
    if not right_looking:
        plane = -plane
    # θ_loc = atan2(‖n̂ × ℓ̂‖, n̂ · ℓ̂)
    incidence = _angle(normal, sight, xp)
    # ψ = atan2(‖n̂ × m̂‖, n̂ · m̂)
    projection = _angle(normal, plane, xp)
    if degrees:
        scale = full_turn(degrees=True) / full_turn(degrees=False)
        return incidence * scale, projection * scale
    return incidence, projection


def facet_area(dem_ecef: Any) -> tuple[Any, Any]:
    """The area and the normal of each cell of a DEM given by its vertices.

    a = ½ ∑ₖ ‖(Vₖ − C) × (Vₖ₊₁ − C)‖, n_T = ∑ₖ (Vₖ − C) × (Vₖ₊₁ − C)

    over the four triangles that join the cell's centre C, the mean of its
    four corners, to each side (V₀ … V₃ the corners in order), as ISCE3's area
    projection splits a cell. The normal is area-weighted and turned to point
    away from the Earth's centre, whichever way the rows and columns run.

    Args:
        dem_ecef: The DEM's vertices, m, Earth-centred and Earth-fixed, shape
            (rows, cols, 3); a cell lies between four neighbouring vertices.
            Their heights must be ellipsoidal.

    Returns:
        a, m², of shape (rows − 1, cols − 1), and n̂_T, the unit normals, of
        shape (rows − 1, cols − 1, 3).

    Raises:
        ValidationError: If the vertices are not a grid of at least 2 × 2 points
            in three dimensions.

    References:
        Shiroma, Lavalle and Buckley (2022), An area-based projection algorithm
        for SAR radiometric terrain correction and geocoding, *IEEE TGRS* 60,
        doi:10.1109/TGRS.2022.3147472.

    Examples:
        >>> import numpy as np
        >>> from radiomax.sar import facet_area
        >>> # a 3 × 3 grid, 30 m apart, on a plane tilted 60° about the x axis
        >>> x, y = np.meshgrid(
        ...     np.arange(3) * 30.0, np.arange(3) * 30.0, indexing="ij"
        ... )
        >>> tilt = np.deg2rad(60.0)
        >>> z = 7e6 + y * np.tan(tilt)
        >>> area, normal = facet_area(np.stack([x, y, z], axis=-1))
        >>> area.round(6).tolist()
        [[1800.0, 1800.0], [1800.0, 1800.0]]
    """
    xp, (dem_ecef,) = floating_inputs(dem_ecef)
    if dem_ecef.ndim != 3 or dem_ecef.shape[-1] != 3 or min(dem_ecef.shape[:2]) < 2:
        msg = f"dem_ecef must have shape (rows ≥ 2, cols ≥ 2, 3), got {dem_ecef.shape}"
        raise ValidationError(msg)
    # the corners of each cell, in order around it
    corners = [
        dem_ecef[:-1, :-1, :],
        dem_ecef[:-1, 1:, :],
        dem_ecef[1:, 1:, :],
        dem_ecef[1:, :-1, :],
    ]
    # C = (V₀ + V₁ + V₂ + V₃)/4
    centre = (corners[0] + corners[1] + corners[2] + corners[3]) / 4.0
    area = xp.zeros_like(centre[..., 0])
    normal = xp.zeros_like(centre)
    for k in range(4):
        # (Vₖ − C) × (Vₖ₊₁ − C): twice a triangle's area along its normal
        edge = _cross(corners[k] - centre, corners[(k + 1) % 4] - centre, xp)
        area = area + _norm(edge, xp) / 2.0
        normal = normal + edge
    # turn n_T away from the Earth's centre: n_T · C > 0
    outward = _dot(normal, centre, xp) >= 0.0
    sign = xp.where(outward, xp.ones_like(area), -xp.ones_like(area))
    normal = normal * xp.expand_dims(sign, axis=-1)
    return area, _unit(normal, xp)


@elementwise()
def gamma_area(facet_area: Any, local_incidence: Any, *, degrees: bool = True) -> Any:
    """A facet's area projected onto the plane normal to the line of sight.

    a_γ = a cos θ_loc, and 0 where cos θ_loc ≤ 0

    Facets facing away from the sensor contribute nothing; a facet in shadow
    must be dropped by the caller's mask. Spread into radar geometry by the
    adjoint of the geocoding plan, A_γ = Hᵀ a_γ, it is the area by which
    Small's terrain flattening divides: γ⁰_T = β⁰ A_β / A_γ.

    Args:
        facet_area: a, the facet's area, m², such as `facet_area`'s.
        local_incidence: θ_loc, the local incidence angle, degrees (radians
            with ``degrees=False``), such as `local_angles`'.
        degrees: Whether the angle is in degrees.

    Returns:
        a_γ, m².

    References:
        Small (2011), Flattening gamma: radiometric terrain correction for SAR
        imagery, *IEEE TGRS* 49(8), 3081–3093, doi:10.1109/TGRS.2011.2120616.

    Examples:
        >>> from radiomax.sar import gamma_area
        >>> gamma_area(900.0, [0.0, 60.0, 90.0, 120.0]).round(9).tolist()
        [900.0, 450.0, 0.0, 0.0]
    """
    xp, (facet_area, local_incidence) = floating_inputs(facet_area, local_incidence)
    cosine = xp.cos(to_radians(local_incidence, xp, degrees=degrees))
    # facing away, cos θ_loc ≤ 0, sees nothing
    facing = cosine > 0.0
    return xp.where(facing, facet_area * cosine, xp.zeros_like(cosine))


def _check_vectors(named: dict[str, Any]) -> None:
    """Refuse an array that does not end in an axis of 3."""
    for name, value in named.items():
        if value.ndim == 0 or value.shape[-1] != 3:
            msg = f"{name} must have shape (..., 3), got {value.shape}"
            raise ValidationError(msg)


def _dot(a: Any, b: Any, xp: ModuleType) -> Any:
    """a · b over the last axis."""
    return xp.sum(a * b, axis=-1)


def _norm(a: Any, xp: ModuleType) -> Any:
    """‖a‖ over the last axis."""
    return safe_sqrt(_dot(a, a, xp), xp)


def _unit(a: Any, xp: ModuleType) -> Any:
    """a/‖a‖ over the last axis."""
    return a / xp.expand_dims(_norm(a, xp), axis=-1)


def _cross(a: Any, b: Any, xp: ModuleType) -> Any:
    """a × b over the last axis."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return xp.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def _angle(a: Any, b: Any, xp: ModuleType) -> Any:
    """The angle between two unit vectors, atan2(‖a × b‖, a · b), radians."""
    return safe_atan2(_norm(_cross(a, b, xp), xp), _dot(a, b, xp), xp)
