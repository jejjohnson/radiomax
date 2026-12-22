"""Proofs about the signs and the sums of the altimeter's range corrections.

They hold for every valid pixel, so for an array of any shape.
"""

from __future__ import annotations

from typing import Any

import noether

from radiomax import altimetry

from ._scalars import claim


def _delayed(range_: Any, content: Any, frequency: Any) -> Any:
    """The range that an altimeter measures: longer by the correction's size."""
    return range_ - altimetry.ionosphere_correction(content, frequency)


@claim(
    "true_range",
    "content",
    "f1",
    "f2",
    positive=("f1", "f2"),
    given=(lambda f1, f2: noether.ne(f1, f2),),
)
def two_frequencies_find_the_ionosphere(
    true_range: Any, content: Any, f1: Any, f2: Any
) -> Any:
    """Two ranges give the correction that the electron content gives.

    So the two functions agree on the 1/f² law and on the sign.
    """
    found = altimetry.dual_frequency_ionosphere_correction(
        _delayed(true_range, content, f1), _delayed(true_range, content, f2), f1, f2
    )
    return found - altimetry.ionosphere_correction(content, f1)


@claim("content", positive=("content",), false=True)
def two_frequencies_swapped(content: Any) -> Any:
    """The correction is for the first range: at Ku and C it is not C's."""
    ku, c = 13.0, 5.0
    found = altimetry.dual_frequency_ionosphere_correction(
        _delayed(0.0, content, ku), _delayed(0.0, content, c), ku, c
    )
    return found - altimetry.ionosphere_correction(content, c)


@claim(
    "altitude",
    "true_range",
    "dry",
    "wet",
    "content",
    "f1",
    "f2",
    positive=("f1", "f2"),
    given=(lambda f1, f2: noether.ne(f1, f2),),
)
def corrections_give_the_height_back(
    altitude: Any,
    true_range: Any,
    dry: Any,
    wet: Any,
    content: Any,
    f1: Any,
    f2: Any,
) -> Any:
    """A range with three delays and its corrections give altitude − true range."""
    delayed = [_delayed(true_range, content, f) - dry - wet for f in (f1, f2)]
    ionosphere = altimetry.dual_frequency_ionosphere_correction(*delayed, f1, f2)
    height = altimetry.sea_surface_height(altitude, delayed[0], dry, wet, ionosphere)
    return height - (altitude - true_range)


@claim(
    "column",
    "temperature",
    positive=("temperature",),
    given=(lambda column: noether.ge(column, 0.0),),
    never_positive=True,
)
def wet_correction_shortens_the_range(column: Any, temperature: Any) -> Any:
    """Water vapour only delays the pulse."""
    return altimetry.wet_troposphere_correction(column, temperature)


@claim(
    "pressure",
    "lat",
    given=(lambda pressure: noether.ge(pressure, 0.0),),
    never_positive=True,
)
def dry_correction_shortens_the_range(pressure: Any, lat: Any) -> Any:
    """The dry gases only delay the pulse, at every latitude."""
    return altimetry.dry_troposphere_correction(pressure, lat)


@claim("pressure", "mean", "shift")
def inverse_barometer_sees_an_anomaly(pressure: Any, mean: Any, shift: Any) -> Any:
    """Adding the same pressure to both changes nothing."""
    return altimetry.inverse_barometer(pressure + shift, mean + shift) - (
        altimetry.inverse_barometer(pressure, mean)
    )
