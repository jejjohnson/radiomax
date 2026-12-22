"""Proofs about the angles, the air masses and the ray that meets the Earth.

They hold for every valid pixel, so for an array of any shape.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether
from geophysix.earth import Ellipsoid

from radiomax import geometry

from ._scalars import claim


ABOVE_THE_HORIZON = {"sun": (-90.0, 90.0), "view": (-90.0, 90.0)}
SHELL = (
    lambda bottom: noether.ge(bottom, 0.0),
    lambda bottom, top: noether.lt(bottom, top),
)


@claim("view", "sun")
def relative_azimuth_is_symmetric(view: Any, sun: Any) -> Any:
    """Exchanging the Sun and the sensor keeps the angle between them."""
    return geometry.relative_azimuth(view, sun) - geometry.relative_azimuth(sun, view)


@claim("view", "sun", never_positive=True)
def relative_azimuth_is_at_most_180(view: Any, sun: Any) -> Any:
    """The fold ends at the far side."""
    return geometry.relative_azimuth(view, sun) - 180.0


@claim("view", "sun", never_positive=True)
def relative_azimuth_is_not_negative(view: Any, sun: Any) -> Any:
    """The fold starts at the hotspot's side."""
    return -geometry.relative_azimuth(view, sun)


@claim("view", false=True)
def relative_azimuth_is_a_difference(view: Any) -> Any:
    """The fold matters: beyond 180° the angle shrinks again."""
    return geometry.relative_azimuth(view, 0.0) - jnp.abs(view)


@claim("sun", "view", within=ABOVE_THE_HORIZON)
def air_mass_is_reciprocal(sun: Any, view: Any) -> Any:
    """Exchanging the Sun and the sensor keeps the two-way air mass."""
    return geometry.air_mass_factor(sun, view) - geometry.air_mass_factor(view, sun)


@claim(
    "sun",
    "view",
    within={"sun": (-80.0, 80.0), "view": (-80.0, 80.0)},
    never_positive=True,
)
def air_mass_is_at_least_two(sun: Any, view: Any) -> Any:
    """No slant path is shorter than the vertical one, down and up.

    Up to 80°, where a short series is enough to show that cos θ is positive.
    """
    return 2.0 - geometry.air_mass_factor(sun, view)


@claim("bottom", "top", "radius", positive=("radius",), given=SHELL)
def shell_air_mass_of_a_vertical_ray(bottom: Any, top: Any, radius: Any) -> Any:
    """Straight up, the path through a shell is its thickness."""
    one = jnp.ones_like(top)
    return geometry.shell_air_mass(one, bottom, top, radius=radius) - 1.0


@claim(
    "cosine",
    "bottom",
    "top",
    "radius",
    positive=("radius",),
    given=(
        lambda cosine: noether.ge(cosine, 0.0),
        lambda cosine: noether.le(cosine, 1.0),
        *SHELL,
    ),
    never_positive=True,
)
def shell_air_mass_is_below_the_flat_one(
    cosine: Any, bottom: Any, top: Any, radius: Any
) -> Any:
    """m cos θ ≤ 1: a round Earth's shell is crossed more steeply than a flat one."""
    mass = geometry.shell_air_mass(cosine, bottom, top, radius=radius)
    return mass * cosine - 1.0


@claim(
    "x",
    "y",
    "z",
    "u",
    "v",
    "w",
    "axis",
    "flattening",
    positive=("axis",),
    given=(lambda flattening: noether.lt(flattening, 1.0),),
)
def ray_ends_on_the_ellipsoid(
    x: Any, y: Any, z: Any, u: Any, v: Any, w: Any, axis: Any, flattening: Any
) -> Any:
    """(x² + y²)/a² + z²/b² = 1 at every point that `earth_intersection` finds."""
    earth = Ellipsoid(semi_major=axis, flattening=flattening)
    px, py, pz, visible = geometry.earth_intersection(x, y, z, u, v, w, earth=earth)
    level = (px**2 + py**2) / axis**2 + pz**2 / earth.semi_minor**2
    return jnp.where(visible, level - 1.0, 0.0)
