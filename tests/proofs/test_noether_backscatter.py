"""Proofs that the three normalisations of SAR backscatter agree with each other.

They hold for every valid pixel, so for an array of any shape.
"""

from __future__ import annotations

from typing import Any

from radiomax import sar

from ._scalars import claim


# between nadir and grazing, where neither sin θ nor cos θ is 0
OBLIQUE = {"incidence": (0.0, 90.0)}


@claim("sigma0", "incidence", within=OBLIQUE)
def sigma0_through_beta0(sigma0: Any, incidence: Any) -> Any:
    """σ⁰ → β⁰ → σ⁰ gives σ⁰ back between nadir and grazing."""
    beta0 = sar.sigma0_to_beta0(sigma0, incidence)
    return sar.beta0_to_sigma0(beta0, incidence) - sigma0


@claim("sigma0", "incidence", within=OBLIQUE)
def sigma0_through_gamma0(sigma0: Any, incidence: Any) -> Any:
    """σ⁰ → γ⁰ → σ⁰ gives σ⁰ back between nadir and grazing."""
    gamma0 = sar.sigma0_to_gamma0(sigma0, incidence)
    return sar.gamma0_to_sigma0(gamma0, incidence) - sigma0


@claim("sigma0", "incidence", within=OBLIQUE, false=True)
def sigma0_through_the_wrong_area(sigma0: Any, incidence: Any) -> Any:
    """γ⁰ is not β⁰: sin θ and cos θ agree at 45° only."""
    beta0 = sar.sigma0_to_beta0(sigma0, incidence)
    return sar.gamma0_to_sigma0(beta0, incidence) - sigma0


@claim("sigma0", "incidence", positive=("sigma0",), within=OBLIQUE)
def three_areas_of_one_facet(sigma0: Any, incidence: Any) -> Any:
    """1/β⁰² + 1/γ⁰² = 1/σ⁰²: the slant and normal areas are sides of the ground's."""
    beta0 = sar.sigma0_to_beta0(sigma0, incidence)
    gamma0 = sar.sigma0_to_gamma0(sigma0, incidence)
    return (sigma0 / beta0) ** 2 + (sigma0 / gamma0) ** 2 - 1.0


@claim(
    "dn",
    "calibration",
    "scale",
    positive=("calibration", "scale"),
)
def backscatter_ignores_the_unit_of_counts(
    dn: Any, calibration: Any, scale: Any
) -> Any:
    """Scaling DN and its calibration table together changes nothing."""
    return sar.dn_to_backscatter(scale * dn, scale * calibration) - (
        sar.dn_to_backscatter(dn, calibration)
    )
