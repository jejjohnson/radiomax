"""Proofs about band averages and responses, on grids of 3 or 4 wavelengths.

Each claim holds at the sizes that its decorator gives, for any numbers there.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from radiomax import radiometry

from ._scalars import claim


NODES = 4
SPECTRUM = (NODES,)


@claim("level", "slope", shapes={"grid": SPECTRUM})
def trapezoid_rule_of_a_line(level: Any, slope: Any, grid: Any) -> Any:
    """∑ₙ wₙ (a + b λₙ) is the integral of the line, however uneven the grid."""
    total = jnp.sum(radiometry.trapezoid_weights(grid) * (level + slope * grid))
    first, last = grid[0], grid[-1]
    return total - level * (last - first) - 0.5 * slope * (last**2 - first**2)


@claim("step", false=True)
def trapezoid_rule_of_a_parabola(step: Any) -> Any:
    """The rule is only exact up to a line."""
    grid = step * jnp.arange(NODES)
    total = jnp.sum(radiometry.trapezoid_weights(grid) * grid**2)
    return total - grid[-1] ** 3 / 3.0


@claim(
    "level",
    shapes={"response": (3,), "weights": (3,)},
    positive=("response0", "response1", "response2"),
)
def band_average_of_a_constant(level: Any, response: Any, weights: Any) -> Any:
    """A flat spectrum averages to its level, for any weights that do not cancel."""
    average = radiometry.band_average(
        level * jnp.ones(3), response, jnp.arange(3.0), weights=weights
    )
    weight = jnp.sum(response * weights)
    return jnp.where(weight != 0, average - level, 0.0)


@claim("scale", shapes={"matrix": (2, 3), "one": (3,), "other": (3,)})
def apply_response_is_linear(scale: Any, matrix: Any, one: Any, other: Any) -> Any:
    """R (f + s g) = R f + s R g, on the first of 2 bands."""

    def bands(spectrum: Any) -> Any:
        return radiometry.apply_response(matrix, spectrum)

    residual = bands(one + scale * other) - bands(one) - scale * bands(other)
    return residual[0]


@claim(shapes={"matrix": (2, 3), "spectrum": (3,), "bands": (2,)})
def apply_response_adjoint_identity(matrix: Any, spectrum: Any, bands: Any) -> Any:
    """⟨R f, y⟩ = ⟨f, Rᵀ y⟩, which a variational retrieval relies on."""
    forward = jnp.sum(radiometry.apply_response(matrix, spectrum) * bands)
    backward = jnp.sum(spectrum * radiometry.apply_response_adjoint(matrix, bands))
    return forward - backward


@claim("centre", "offset", "width", positive=("width",))
def triangle_response_is_even(centre: Any, offset: Any, width: Any) -> Any:
    """The triangle is the same on both sides of its centre."""
    right = radiometry.triangle_response((centre + offset)[None], centre, width)
    left = radiometry.triangle_response((centre - offset)[None], centre, width)
    return right[0] - left[0]


@claim(
    "wavelength",
    "centre",
    "width",
    positive=("width",),
    never_positive=True,
)
def triangle_response_is_at_most_one(wavelength: Any, centre: Any, width: Any) -> Any:
    """The triangle's peak is 1."""
    return radiometry.triangle_response(wavelength[None], centre, width)[0] - 1.0
