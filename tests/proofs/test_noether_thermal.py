"""Proofs that brightness temperature inverts Planck's law.

They hold for every valid pixel and for any positive h, c and k: with the numbers of
the SI, the rounding of c₁ and of its logarithm would make them false in exact
arithmetic.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether
from geophysix.constants import Constants

from radiomax import thermal

from ._scalars import claim, real_logaddexp


CONSTANTS = ("h", "c", "k")


def _constants(h: Any, c: Any, k: Any) -> Constants:
    return Constants(planck=h, speed_of_light=c, boltzmann=k)


@claim(
    "nu",
    "t",
    *CONSTANTS,
    positive=("nu", "t", *CONSTANTS),
)
def temperature_through_radiance(nu: Any, t: Any, h: Any, c: Any, k: Any) -> Any:
    """T → B(ν̃, T) → T gives T back."""
    constants = _constants(h, c, k)
    radiance = thermal.planck_radiance(nu, t, constants=constants)
    with real_logaddexp():
        return thermal.brightness_temperature(nu, radiance, constants=constants) - t


@claim(
    "nu",
    "radiance",
    *CONSTANTS,
    positive=("nu", "radiance", *CONSTANTS),
)
def radiance_through_temperature(nu: Any, radiance: Any, h: Any, c: Any, k: Any) -> Any:
    """L → T_B → B(ν̃, T_B) gives L back."""
    constants = _constants(h, c, k)
    with real_logaddexp():
        t = thermal.brightness_temperature(nu, radiance, constants=constants)
    return thermal.planck_radiance(nu, t, constants=constants) - radiance


@claim(
    "nu",
    "t",
    *CONSTANTS,
    positive=("nu", "t", *CONSTANTS),
)
def log_planck_is_the_logarithm(nu: Any, t: Any, h: Any, c: Any, k: Any) -> Any:
    """`log_planck_radiance` is the logarithm of `planck_radiance`."""
    constants = _constants(h, c, k)
    radiance = thermal.planck_radiance(nu, t, constants=constants)
    return thermal.log_planck_radiance(nu, t, constants=constants) - jnp.log(radiance)


@claim(
    "wavelength_um",
    "t",
    *CONSTANTS,
    positive=("wavelength_um", "t", *CONSTANTS),
)
def planck_per_wavelength(wavelength_um: Any, t: Any, h: Any, c: Any, k: Any) -> Any:
    """Per µm, `planck_radiance` is Planck's law of the wavelength.

    B_λ = 2hc² / λ⁵ / (exp(hc / λkT) − 1), per m, with λ in m.
    """
    constants = _constants(h, c, k)
    nu = 1e4 / wavelength_um
    radiance = thermal.planck_radiance(nu, t, constants=constants)
    metres = 1e-6 * wavelength_um
    per_metre = 2.0 * h * c**2 / metres**5 / (jnp.exp(h * c / (metres * k * t)) - 1.0)
    return thermal.to_per_um(radiance, nu) - 1e-6 * per_metre


@claim(
    "nu",
    "cold",
    "warm",
    *CONSTANTS,
    positive=("nu", "cold", *CONSTANTS),
    given=(lambda cold, warm: noether.le(cold, warm),),
    never_positive=True,
)
def planck_grows_with_temperature(
    nu: Any, cold: Any, warm: Any, h: Any, c: Any, k: Any
) -> Any:
    """B(ν̃, T₁) ≤ B(ν̃, T₂) for T₁ ≤ T₂: a warmer body never emits less."""
    constants = _constants(h, c, k)
    return thermal.planck_radiance(nu, cold, constants=constants) - (
        thermal.planck_radiance(nu, warm, constants=constants)
    )


@claim("radiance", "nu", positive=("nu",))
def radiance_through_micrometres(radiance: Any, nu: Any) -> Any:
    """Per cm⁻¹ → per µm → per cm⁻¹ gives the radiance back."""
    return thermal.from_per_um(thermal.to_per_um(radiance, nu), nu) - radiance


@claim("radiance", "c", positive=("c",))
def radiance_through_gigahertz(radiance: Any, c: Any) -> Any:
    """Per cm⁻¹ → per GHz → per cm⁻¹ gives the radiance back."""
    constants = Constants(speed_of_light=c)
    per_ghz = thermal.to_per_ghz(radiance, constants=constants)
    return thermal.from_per_ghz(per_ghz, constants=constants) - radiance


@claim("t", positive=("t",), false=True)
def rayleigh_jeans_is_not_planck(t: Any) -> Any:
    """B = c₁ν̃²T/c₂ is only the limit of a long wavelength."""
    constants = _constants(0.5e-4, 100.0, 0.5e-2)
    rayleigh_jeans = 1e4 * 1e4 * t / 100.0
    return thermal.planck_radiance(1.0, t, constants=constants) - rayleigh_jeans
