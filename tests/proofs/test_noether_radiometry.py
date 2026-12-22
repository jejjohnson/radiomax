"""Proofs that radiance, reflectance, counts and densities invert each other.

They hold for every valid pixel, so for an array of any shape.
"""

from __future__ import annotations

from typing import Any

import noether

from radiomax import radiometry

from ._scalars import claim


DAYLIGHT = {"zenith": (-85.0, 85.0)}
NEITHER_IS_ZERO = (
    lambda irradiance: noether.ne(irradiance, 0.0),
    lambda distance: noether.ne(distance, 0.0),
)


@claim("radiance", "gain", "offset", given=(lambda gain: noether.ne(gain, 0.0),))
def radiance_through_counts(radiance: Any, gain: Any, offset: Any) -> Any:
    """L → DN → L gives L back, whatever the sign of the gain."""
    counts = radiometry.radiance_to_counts(radiance, gain, offset)
    return radiometry.counts_to_radiance(counts, gain, offset) - radiance


@claim("radiance", "gain", "offset", false=True)
def radiance_through_counts_without_an_offset(
    radiance: Any, gain: Any, offset: Any
) -> Any:
    """Forgetting the offset on the way back loses it."""
    counts = radiometry.radiance_to_counts(radiance, gain, offset)
    return radiometry.counts_to_radiance(counts, gain) - radiance


@claim(
    "radiance",
    "irradiance",
    "zenith",
    "distance",
    within=DAYLIGHT,
    given=NEITHER_IS_ZERO,
)
def radiance_through_reflectance(
    radiance: Any, irradiance: Any, zenith: Any, distance: Any
) -> Any:
    """L → ρ → L gives L back at every zenith up to the 85° limit."""
    rho = radiometry.reflectance(radiance, irradiance, zenith, distance)
    back = radiometry.radiance_from_reflectance(rho, irradiance, zenith, distance)
    return back - radiance


@claim(
    "rho", "irradiance", "zenith", "distance", within=DAYLIGHT, given=NEITHER_IS_ZERO
)
def reflectance_through_radiance(
    rho: Any, irradiance: Any, zenith: Any, distance: Any
) -> Any:
    """ρ → L → ρ gives ρ back."""
    radiance = radiometry.radiance_from_reflectance(rho, irradiance, zenith, distance)
    return radiometry.reflectance(radiance, irradiance, zenith, distance) - rho


@claim(
    "radiance",
    "distance",
    given=(lambda distance: noether.ne(distance, 0.0),),
    false=True,
)
def radiance_through_reflectance_at_one_au(radiance: Any, distance: Any) -> Any:
    """Forgetting the Earth–Sun distance on the way back is off by d²."""
    rho = radiometry.reflectance(radiance, 1.0, 0.0, distance)
    return radiometry.radiance_from_reflectance(rho, 1.0, 0.0) - radiance


@claim(
    "one",
    "other",
    "scale",
    "irradiance",
    "zenith",
    "distance",
    within=DAYLIGHT,
    given=NEITHER_IS_ZERO,
)
def reflectance_is_linear(
    one: Any, other: Any, scale: Any, irradiance: Any, zenith: Any, distance: Any
) -> Any:
    """ρ(L₁ + s L₂) = ρ(L₁) + s ρ(L₂), so an error in L maps to one in ρ."""

    def rho(radiance: Any) -> Any:
        return radiometry.reflectance(radiance, irradiance, zenith, distance)

    return rho(one + scale * other) - rho(one) - scale * rho(other)


@claim("density", "wavelength", positive=("wavelength",))
def density_through_wavenumber(density: Any, wavelength: Any) -> Any:
    """Per nm → per cm⁻¹ → per nm, with ν = 10⁷ / λ, gives the density back."""
    per_cm = radiometry.per_nm_to_per_cm(density, wavelength)
    return radiometry.per_cm_to_per_nm(per_cm, 1e7 / wavelength) - density


@claim("wavelength", positive=("wavelength",), false=True)
def density_through_the_same_axis(wavelength: Any) -> Any:
    """The way back takes the wavenumber, not the wavelength again."""
    per_cm = radiometry.per_nm_to_per_cm(1.0, wavelength)
    return radiometry.per_cm_to_per_nm(per_cm, wavelength) - 1.0
