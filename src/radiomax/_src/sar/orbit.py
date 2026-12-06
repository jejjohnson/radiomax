"""A satellite's position, velocity and acceleration between its state vectors."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from pipekit_array.arrays import floating_inputs

from radiomax.exceptions import ValidationError


__all__ = [
    "orbit_state",
]

#: The read-outs, and the state vectors each needs around a time.
METHODS = {"hermite": 2, "lagrange": 8}


def orbit_state(
    time: Any,
    orbit_time: Any,
    orbit_position: Any,
    orbit_velocity: Any,
    *,
    method: str = "hermite",
) -> tuple[Any, Any, Any]:
    """A satellite's position, velocity and acceleration at any time.

    With ``method="hermite"`` (the default), the cubic Hermite polynomial on the
    interval [tₖ, tₖ₊₁] of width h through both end positions and both end
    velocities, at s = (t − tₖ)/h:

    S(t) = h₀₀(s) Sₖ + h₁₀(s) h Vₖ + h₀₁(s) Sₖ₊₁ + h₁₁(s) h Vₖ₊₁

    with h₀₀ = 2s³ − 3s² + 1, h₁₀ = s³ − 2s² + s, h₀₁ = −2s³ + 3s² and
    h₁₁ = s³ − s². V(t) and A(t) are its first and second derivatives in t, so
    the velocities are the slopes and nothing is estimated from the positions.

    With ``method="lagrange"``, the Lagrange polynomials through the eight
    state vectors around t, one for the positions and one for the velocities,
    as SNAP reads an orbit; A(t) is the derivative of the velocity polynomial.

    A time outside the table extrapolates the first or last polynomial. Times
    are seconds after any epoch; one near the orbit (such as the first state
    vector's time) keeps the rounding of float64 small.

    Args:
        time: t, the times of the read-out, s, shape (...).
        orbit_time: tₖ, the state vectors' times, s, increasing, shape (N_v,).
        orbit_position: Sₖ, their positions, m, Earth-centred and Earth-fixed,
            shape (N_v, 3).
        orbit_velocity: Vₖ, their velocities, m s⁻¹, in the same frame,
            shape (N_v, 3).
        method: ``"hermite"`` or ``"lagrange"``.

    Returns:
        S(t), m; V(t), m s⁻¹; and A(t), m s⁻², each of shape (..., 3).

    Raises:
        ValidationError: If the method is unknown, the shapes do not match, or
            the table has fewer state vectors than the method needs.

    References:
        Small and Schubert (2022), *Guide to Sentinel-1 Geocoding*,
        UZH-S1-GC-AD, issue 1.11, section 2.

    Examples:
        >>> import numpy as np
        >>> from radiomax.sar import orbit_state
        >>> nodes = np.asarray([0.0, 10.0, 20.0])
        >>> position = np.asarray(
        ...     [[0.0, 0.0, 0.0], [70.0, 0.0, 0.0], [140.0, 0.0, 0.0]]
        ... )
        >>> velocity = np.asarray([[7.0, 0.0, 0.0]] * 3)
        >>> s, v, a = orbit_state(
        ...     np.asarray([5.0, 15.0]), nodes, position, velocity
        ... )
        >>> s[:, 0].tolist(), v[:, 0].tolist(), a[:, 0].tolist()
        ([35.0, 105.0], [7.0, 7.0], [0.0, 0.0])
    """
    xp, (time, orbit_time, orbit_position, orbit_velocity) = floating_inputs(
        time, orbit_time, orbit_position, orbit_velocity
    )
    check_orbit(orbit_time, orbit_position, orbit_velocity, method)
    shape = time.shape
    flat = xp.reshape(time, (-1,))
    state = read_orbit(flat, orbit_time, orbit_position, orbit_velocity, method, xp)
    return tuple(xp.reshape(part, (*shape, 3)) for part in state)


def check_orbit(
    orbit_time: Any, orbit_position: Any, orbit_velocity: Any, method: str
) -> None:
    """Refuse an unknown method, or a table whose shapes do not fit it."""
    if method not in METHODS:
        msg = f"method must be one of {sorted(METHODS)}, got {method!r}"
        raise ValidationError(msg)
    if orbit_time.ndim != 1:
        msg = f"orbit_time must have shape (N_v,), got {orbit_time.shape}"
        raise ValidationError(msg)
    count = orbit_time.shape[0]
    for name, table in (
        ("orbit_position", orbit_position),
        ("orbit_velocity", orbit_velocity),
    ):
        if table.shape != (count, 3):
            msg = f"{name} must have shape ({count}, 3), got {table.shape}"
            raise ValidationError(msg)
    if count < METHODS[method]:
        msg = f"{method} needs {METHODS[method]} state vectors, got {count}"
        raise ValidationError(msg)


def read_orbit(
    time: Any,
    orbit_time: Any,
    orbit_position: Any,
    orbit_velocity: Any,
    method: str,
    xp: ModuleType,
) -> tuple[Any, Any, Any]:
    """S(t), V(t) and A(t) of shape (N, 3) at times of shape (N,), unchecked."""
    if method == "hermite":
        return _hermite(time, orbit_time, orbit_position, orbit_velocity, xp)
    return _lagrange(time, orbit_time, orbit_position, orbit_velocity, xp)


def _hermite(
    time: Any, nodes: Any, position: Any, velocity: Any, xp: ModuleType
) -> tuple[Any, Any, Any]:
    """The cubic Hermite read-out on the interval that holds each time."""
    count = nodes.shape[0]
    # k with tₖ < t ≤ tₖ₊₁, the end intervals extended outwards
    above = xp.searchsorted(nodes, time)
    lower = xp.clip(above - 1, 0, count - 2)
    upper = lower + 1
    start = xp.take(nodes, lower)
    width = xp.take(nodes, upper) - start
    # s = (t − tₖ)/h
    s = xp.expand_dims((time - start) / width, axis=-1)
    h = xp.expand_dims(width, axis=-1)
    p0 = xp.take(position, lower, axis=0)
    p1 = xp.take(position, upper, axis=0)
    # h Vₖ and h Vₖ₊₁: the slopes per unit of s
    m0 = h * xp.take(velocity, lower, axis=0)
    m1 = h * xp.take(velocity, upper, axis=0)
    s2 = s * s
    s3 = s2 * s
    # S = h₀₀ Sₖ + h₁₀ h Vₖ + h₀₁ Sₖ₊₁ + h₁₁ h Vₖ₊₁
    out_position = (
        (2.0 * s3 - 3.0 * s2 + 1.0) * p0
        + (s3 - 2.0 * s2 + s) * m0
        + (-2.0 * s3 + 3.0 * s2) * p1
        + (s3 - s2) * m1
    )
    # V = dS/dt = (dS/ds)/h
    slope = (
        (6.0 * s2 - 6.0 * s) * p0
        + (3.0 * s2 - 4.0 * s + 1.0) * m0
        + (-6.0 * s2 + 6.0 * s) * p1
        + (3.0 * s2 - 2.0 * s) * m1
    )
    out_velocity = slope / h
    # A = d²S/dt² = (d²S/ds²)/h²
    curvature = (
        (12.0 * s - 6.0) * p0
        + (6.0 * s - 4.0) * m0
        + (-12.0 * s + 6.0) * p1
        + (6.0 * s - 2.0) * m1
    )
    out_acceleration = curvature / (h * h)
    return out_position, out_velocity, out_acceleration


def _lagrange(
    time: Any, nodes: Any, position: Any, velocity: Any, xp: ModuleType
) -> tuple[Any, Any, Any]:
    """The 8-point Lagrange read-out on the state vectors around each time."""
    order = METHODS["lagrange"]
    count = nodes.shape[0]
    # the window [k₀, k₀ + 8) centred on t, moved inside the table at its ends
    above = xp.searchsorted(nodes, time)
    first = xp.clip(above - order // 2, 0, count - order)
    window = xp.expand_dims(first, axis=-1) + xp.arange(order, dtype=first.dtype)
    flat = xp.reshape(window, (-1,))
    n = time.shape[0]
    window_time = xp.reshape(xp.take(nodes, flat), (n, order))
    window_position = xp.reshape(xp.take(position, flat, axis=0), (n, order, 3))
    window_velocity = xp.reshape(xp.take(velocity, flat, axis=0), (n, order, 3))
    node = [window_time[:, j] for j in range(order)]
    # t − tₘ for each node m of the window
    gap = [time - node[m] for m in range(order)]
    weights = []
    slopes = []
    for j in range(order):
        others = [m for m in range(order) if m != j]
        # dⱼ = ∏ₘ≠ⱼ (tⱼ − tₘ)
        denominator = node[j] - node[others[0]]
        for m in others[1:]:
            denominator = denominator * (node[j] - node[m])
        # Lⱼ(t) = ∏ₘ≠ⱼ (t − tₘ) / dⱼ
        product = gap[others[0]]
        for m in others[1:]:
            product = product * gap[m]
        weights.append(product / denominator)
        # Lⱼ′(t) = ∑ₘ≠ⱼ ∏ₖ≠ⱼ,ₘ (t − tₖ) / dⱼ
        derivative = xp.zeros_like(time)
        for m in others:
            term = xp.ones_like(time)
            for k in others:
                if k != m:
                    term = term * gap[k]
            derivative = derivative + term
        slopes.append(derivative / denominator)
    weight = xp.expand_dims(xp.stack(weights, axis=-1), axis=-1)
    slope = xp.expand_dims(xp.stack(slopes, axis=-1), axis=-1)
    # S(t) = ∑ⱼ Lⱼ(t) Sⱼ, V(t) = ∑ⱼ Lⱼ(t) Vⱼ, A(t) = ∑ⱼ Lⱼ′(t) Vⱼ
    out_position = xp.sum(weight * window_position, axis=-2)
    out_velocity = xp.sum(weight * window_velocity, axis=-2)
    out_acceleration = xp.sum(slope * window_velocity, axis=-2)
    return out_position, out_velocity, out_acceleration
