"""Proofs about the empirical retrievals.

They hold for every valid pixel, so for an array of any shape.
"""

from __future__ import annotations

from typing import Any

from radiomax import retrievals

from ._scalars import claim


@claim("t", "split", "zenith", "a2", within={"zenith": (-90.0, 90.0)})
def split_window_of_a_dry_nadir(t: Any, split: Any, zenith: Any, a2: Any) -> Any:
    """With a₁ = 1 and no path term, the correction is a₂ (T₁₁ − T₁₂)."""
    sst = retrievals.split_window_sst(t, t - split, zenith, (0.0, 1.0, a2, 0.0))
    return sst - t - a2 * split


@claim(
    "t11",
    "t12",
    "emissivity",
    "difference",
    shapes={"b": (7,)},
    positive=("emissivity",),
)
def split_window_is_its_features(
    t11: Any, t12: Any, emissivity: Any, difference: Any, b: Any
) -> Any:
    """The generalised land temperature is its 7 features times the coefficients.

    So coefficients fitted on `split_window_features` belong to `split_window_lst`.
    """
    scene = (t11, t12, emissivity, difference, 0.0)
    features = retrievals.split_window_features(*scene, form="generalised")
    fitted = sum(b[i] * features[i] for i in range(7))
    return (
        retrievals.split_window_lst(
            *scene, tuple(b[i] for i in range(7)), form="generalised"
        )
        - fitted
    )


@claim("t11", "t12", "emissivity", "difference", "vapour", shapes={"b": (8,)})
def quadratic_split_window_is_its_features(
    t11: Any, t12: Any, emissivity: Any, difference: Any, vapour: Any, b: Any
) -> Any:
    """So is the quadratic one, whose 8 features also hold the water vapour."""
    scene = (t11, t12, emissivity, difference, vapour)
    features = retrievals.split_window_features(*scene, form="quadratic")
    fitted = sum(b[i] * features[i] for i in range(8))
    lst = retrievals.split_window_lst(
        *scene, tuple(b[i] for i in range(8)), form="quadratic"
    )
    return lst - fitted


@claim("blue", "green", "scale", "a0", "a1", "a2", positive=("blue", "green", "scale"))
def chlorophyll_ignores_brightness(
    blue: Any, green: Any, scale: Any, a0: Any, a1: Any, a2: Any
) -> Any:
    """A gain common to both bands leaves the chlorophyll alone, for any parabola."""
    coefficients = (a0, a1, a2)
    scaled = retrievals.band_ratio_chlorophyll(
        [scale * blue], scale * green, coefficients
    )
    return scaled - retrievals.band_ratio_chlorophyll([blue], green, coefficients)


@claim("scale", positive=("scale",), false=True)
def chlorophyll_ignores_a_gain_of_one_band(scale: Any) -> Any:
    """A gain on the blue band alone changes it."""
    line = (0.0, 1.0)
    return retrievals.band_ratio_chlorophyll([scale], 1.0, line) - 1.0
