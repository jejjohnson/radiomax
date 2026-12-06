"""The azimuth time at which a SAR sees a point on the ground: zero Doppler."""

from __future__ import annotations

import functools
from collections.abc import Callable
from types import ModuleType
from typing import Any

import array_api_compat
from pipekit_array.arrays import floating_inputs

from radiomax._src.sar.orbit import check_orbit, read_orbit
from radiomax.exceptions import ValidationError


__all__ = [
    "zero_doppler_time",
]


def zero_doppler_time(
    target: Any,
    orbit_time: Any,
    orbit_position: Any,
    orbit_velocity: Any,
    *,
    initial: Any = None,
    iterations: int = 6,
    method: str = "hermite",
) -> Any:
    """The azimuth time at which a target is at zero Doppler.

    D(t) = (S(t) − P) · V(t) = 0

    solved by Newton's method with the exact derivative

    D′(t) = ‖V(t)‖² + (S(t) − P) · A(t)

    as t ← t − D(t)/D′(t), a fixed number of times and with no test of
    convergence, so the function traces under ``jit`` and ``vmap``. Every
    iterate is kept inside the orbit table. S, V and A are `orbit_state`'s.

    On JAX arrays the derivatives come from the implicit function theorem
    rather than from the loop: ∂t/∂P = Vᵀ/D′(t), and in general
    ∂t = −∂D/D′(t) with t held at the solution. A target whose zero Doppler is
    outside the table returns the table's end, and its derivative is 0 there.

    The target's height must be ellipsoidal: a height above the geoid, as a
    Copernicus DEM gives, misplaces it by several pixels.

    Args:
        target: P, the target's position, m, Earth-centred and Earth-fixed,
            shape (..., 3).
        orbit_time: tₖ, the state vectors' times, s, increasing, shape (N_v,).
        orbit_position: Sₖ, their positions, m, in the same frame, shape (N_v, 3).
        orbit_velocity: Vₖ, their velocities, m s⁻¹, shape (N_v, 3).
        initial: The first iterate, s, shape (...) or a scalar, such as the
            geolocation grid's azimuth time at the target; the middle of the
            orbit table if not given. It must broadcast to the target's
            shape without its last axis.
        iterations: The number of Newton steps. Six reach 10⁻⁹ s from the
            middle of a Sentinel-1 orbit table, where four suffice.
        method: The orbit read-out, ``"hermite"`` or ``"lagrange"``.

    Returns:
        t, the zero-Doppler time, s, shape (...).

    Raises:
        ValidationError: If ``target`` does not end in an axis of 3, ``initial``
            does not broadcast to its shape, the number of iterations is not
            positive, or the orbit is invalid (as `orbit_state`).

    References:
        Small and Schubert (2022), *Guide to Sentinel-1 Geocoding*,
        UZH-S1-GC-AD, issue 1.11, section 3.

    Examples:
        >>> import numpy as np
        >>> from radiomax.sar import zero_doppler_time
        >>> # a sensor flying along x at 7 km/s, 700 km above the plane z = 0
        >>> nodes = np.arange(5) * 10.0
        >>> position = np.stack([7e3 * nodes, 0.0 * nodes, 7e5 + 0.0 * nodes], -1)
        >>> velocity = np.asarray([[7e3, 0.0, 0.0]] * 5)
        >>> target = np.asarray([[1.4e5, 3e5, 0.0], [2.1e5, -1e5, 0.0]])
        >>> zero_doppler_time(target, nodes, position, velocity).round(9).tolist()
        [20.0, 30.0]
    """
    if iterations < 1:
        msg = f"iterations must be positive, got {iterations}"
        raise ValidationError(msg)
    given = () if initial is None else (initial,)
    xp, arrays = floating_inputs(
        target, orbit_time, orbit_position, orbit_velocity, *given
    )
    target, orbit_time, orbit_position, orbit_velocity = arrays[:4]
    check_orbit(orbit_time, orbit_position, orbit_velocity, method)
    if target.ndim == 0 or target.shape[-1] != 3:
        msg = f"target must have shape (..., 3), got {target.shape}"
        raise ValidationError(msg)
    shape = target.shape[:-1]
    points = xp.reshape(target, (-1, 3))
    if initial is None:
        # (t₀ + t_last)/2
        middle = (orbit_time[0] + orbit_time[-1]) / 2.0
        start = xp.zeros_like(points[:, 0]) + middle
    else:
        if not _broadcasts(arrays[4].shape, shape):
            msg = f"initial must broadcast to {shape}, got {arrays[4].shape}"
            raise ValidationError(msg)
        start = xp.reshape(xp.broadcast_to(arrays[4], shape), (-1,))
    if array_api_compat.is_jax_namespace(xp):
        solve = _jax_solver(iterations, method)
    else:
        solve = functools.partial(_newton, iterations=iterations, method=method, xp=xp)
    time = solve(points, orbit_time, orbit_position, orbit_velocity, start)
    return xp.reshape(time, shape)


def doppler(
    time: Any,
    target: Any,
    orbit_time: Any,
    orbit_position: Any,
    orbit_velocity: Any,
    method: str,
    xp: ModuleType,
) -> tuple[Any, Any]:
    """D(t) and D′(t) for times (N,) and targets (N, 3)."""
    position, velocity, acceleration = read_orbit(
        time, orbit_time, orbit_position, orbit_velocity, method, xp
    )
    offset = position - target
    # D = (S − P) · V
    value = xp.sum(offset * velocity, axis=-1)
    # D′ = ‖V‖² + (S − P) · A
    slope = xp.sum(velocity * velocity, axis=-1) + xp.sum(
        offset * acceleration, axis=-1
    )
    return value, slope


def _newton(
    target: Any,
    orbit_time: Any,
    orbit_position: Any,
    orbit_velocity: Any,
    start: Any,
    *,
    iterations: int,
    method: str,
    xp: ModuleType,
) -> Any:
    """A fixed number of Newton steps on D(t) = 0, each kept inside the table."""
    first = orbit_time[0]
    last = orbit_time[-1]
    time = start
    for _ in range(iterations):
        value, slope = doppler(
            time, target, orbit_time, orbit_position, orbit_velocity, method, xp
        )
        # t ← t − D/D′
        step = time - value / slope
        time = xp.minimum(xp.maximum(step, first), last)
    return time


def _broadcasts(shape: tuple[int, ...], target: tuple[int, ...]) -> bool:
    """Whether an array of ``shape`` broadcasts to ``target``."""
    if len(shape) > len(target):
        return False
    pairs = zip(reversed(shape), reversed(target), strict=False)
    return all(size in (1, wanted) for size, wanted in pairs)


@functools.cache
def _jax_solver(iterations: int, method: str) -> Callable[..., Any]:
    """The Newton solve with derivatives from the implicit function theorem.

    Built on the first JAX call, so JAX is imported only when its arrays are
    given.
    """
    import jax
    import jax.numpy as jnp

    @jax.custom_jvp
    def solve(
        target: Any,
        orbit_time: Any,
        orbit_position: Any,
        orbit_velocity: Any,
        start: Any,
    ) -> Any:
        return _newton(
            target,
            orbit_time,
            orbit_position,
            orbit_velocity,
            start,
            iterations=iterations,
            method=method,
            xp=jnp,
        )

    @solve.defjvp
    def solve_jvp(
        primals: tuple[Any, ...], tangents: tuple[Any, ...]
    ) -> tuple[Any, Any]:
        time = solve(*primals)
        target, orbit_time, orbit_position, orbit_velocity, _ = primals

        def residual(
            target: Any, orbit_time: Any, orbit_position: Any, orbit_velocity: Any
        ) -> Any:
            # D at the solution's time, held fixed
            value, _ = doppler(
                time, target, orbit_time, orbit_position, orbit_velocity, method, jnp
            )
            return value

        # the start does not move the solution, so its tangent is left out
        _, change = jax.jvp(
            residual, (target, orbit_time, orbit_position, orbit_velocity), tangents[:4]
        )
        _, slope = doppler(
            time, target, orbit_time, orbit_position, orbit_velocity, method, jnp
        )
        # D(t(θ); θ) = 0 ⇒ ∂t = −∂D / D′(t)
        tangent = -change / slope
        # a time held at the table's end is not a zero of D, and does not move
        clamped = (time <= orbit_time[0]) | (time >= orbit_time[-1])
        return time, jnp.where(clamped, jnp.zeros_like(tangent), tangent)

    return solve
