"""Layover and shadow masks against the GeoStack design prototype's hills.

The hills are the prototype's (geostack ``docs/design/prototypes/sar_geocoding.py``,
``configs/sar_geocoding.yaml``, group ``hill``): one range line in the
zero-Doppler plane on locally flat ground, the sensor 693 km up, a Gaussian hill
sampled every 5 m over ±15 km, and the fractions counted over the hill's cells
(where it is more than 1 m high).
"""

from __future__ import annotations

import numpy as np
import pytest
from _backends import assert_backends_agree
from hypothesis import given, strategies as st
from pipekit_array import testing
from pipekit_array.testing import assert_traces

from radiomax.exceptions import ValidationError
from radiomax.sar import active_layover, layover_shadow_mask, profile_masks


HEIGHT = 693_000.0
STEP = 5.0
X = np.arange(-15_000.0, 15_000.0, STEP)

#: height (m), width σ (m), incidence (°), and the prototype's active layover,
#: passive layover and shadow, in % of the hill's cells (design page, §5)
HILLS = [
    (1500.0, 1000.0, 35.0, 13.2, 14.8, 0.0),
    (1500.0, 1000.0, 41.0, 5.6, 5.6, 0.0),
    (800.0, 1500.0, 35.0, 0.0, 0.0, 0.0),
    (2500.0, 1000.0, 41.0, 18.3, 24.3, 21.8),
]


def hill_line(height: float, width: float, incidence: float) -> dict[str, np.ndarray]:
    """The prototype's ``hill_line``: ground range, terrain, slant range, look."""
    x0 = HEIGHT * np.tan(np.deg2rad(incidence))
    z = height * np.exp(-0.5 * (X / width) ** 2)
    ground = x0 + X
    return {
        "z": z,
        "slant": np.hypot(ground, HEIGHT - z),
        "look": np.arctan2(ground, HEIGHT - z),
        "hill": z > 1.0,
    }


def percent(mask: np.ndarray, hill: np.ndarray) -> float:
    return 100.0 * float(np.mean(mask[hill]))


@pytest.mark.parametrize(
    ("height", "width", "incidence", "active", "passive", "shadow"), HILLS
)
class TestTheHills:
    def test_the_slope_rule_is_the_range_rule(
        self, height, width, incidence, active, passive, shadow
    ) -> None:
        line = hill_line(height, width, incidence)
        slope = np.rad2deg(np.arctan(np.gradient(line["z"], STEP)))
        # on flat ground the incidence at a cell is its look angle
        rule = active_layover(slope, np.rad2deg(line["look"]))
        # ∂r/∂x ≤ 0, as the prototype differentiates it
        falling = np.gradient(line["slant"], STEP) <= 0
        assert (rule == falling).all()
        assert percent(rule, line["hill"]) == pytest.approx(active, abs=0.05)

    def test_the_prototypes_fractions(
        self, height, width, incidence, active, passive, shadow
    ) -> None:
        line = hill_line(height, width, incidence)
        layover, hidden = profile_masks(line["look"], line["slant"])
        slope = np.rad2deg(np.arctan(np.gradient(line["z"], STEP)))
        rule = active_layover(slope, np.rad2deg(line["look"]))
        assert percent(hidden, line["hill"]) == pytest.approx(shadow, abs=0.05)
        # every active sample is in layover
        assert not (rule & ~layover).any()
        # passive: the table rounds to 0.1 %; on the two 1500 m hills this is
        # 0.065 and 0.131 % above the prototype's unrounded 14.846 and 5.625 %
        # (1 and 2 of 1529 cells), 0.16 % above the rounded 5.6 %, and equal on
        # the others; see the next test
        got = percent(layover & ~rule, line["hill"])
        assert got == pytest.approx(passive, abs=0.2)

    def test_the_cells_that_differ_sit_at_the_runs_ends(
        self, height, width, incidence, active, passive, shadow
    ) -> None:
        # The prototype calls a sample active by a central difference and
        # passive inside [min r, max r] of the active ones. profile_masks marks
        # every sample whose range another sample of the line shares, so at
        # the ends of a run it also marks a sample a few millimetres outside
        # that interval, whose neighbour is imaged farther away than itself.
        line = hill_line(height, width, incidence)
        slant = line["slant"]
        falling = np.gradient(slant, STEP) <= 0
        prototype = falling.copy()
        if falling.any():
            low, high = slant[falling].min(), slant[falling].max()
            prototype |= (slant >= low) & (slant <= high)
        layover, _ = profile_masks(line["look"], slant)
        differ = np.flatnonzero(layover != prototype)
        assert not (prototype & ~layover).any()
        if falling.any():
            to_edge = np.minimum(
                np.abs(slant[differ] - low), np.abs(slant[differ] - high)
            )
            assert (to_edge < 0.02).all()


class TestProfileMasks:
    @given(st.floats(20.0, 46.0))
    def test_flat_terrain_gives_no_mask(self, incidence) -> None:
        x0 = HEIGHT * np.tan(np.deg2rad(incidence))
        ground = x0 + X
        layover, shadow = profile_masks(
            np.arctan2(ground, HEIGHT), np.hypot(ground, HEIGHT)
        )
        assert not layover.any()
        assert not shadow.any()
        assert not active_layover(0.0, incidence)

    def test_lines_are_independent(self) -> None:
        lines = [hill_line(*hill[:3]) for hill in HILLS]
        look = np.stack([line["look"] for line in lines])
        slant = np.stack([line["slant"] for line in lines])
        layover, shadow = profile_masks(look, slant)
        for k, line in enumerate(lines):
            one = profile_masks(line["look"], line["slant"])
            assert (layover[k] == one[0]).all()
            assert (shadow[k] == one[1]).all()

    def test_invalid_shapes(self) -> None:
        with pytest.raises(ValidationError, match="must have one shape"):
            profile_masks(np.zeros((2, 5)), np.zeros((2, 4)))
        with pytest.raises(ValidationError, match="must have one shape"):
            profile_masks(0.0, 0.0)

    def test_backends(self) -> None:
        # two short lines with layover and shadow, whose ranges and angles are
        # far apart in float32 too (a real line's ties are millimetres apart)
        look = np.asarray(
            [
                [30.0, 31.0, 33.0, 32.0, 34.0, 35.0, 34.5, 36.0],
                [30.0, 30.5, 31.0, 31.5, 32.0, 32.5, 33.0, 33.5],
            ]
        )
        slant = np.asarray(
            [
                [800.0, 810.0, 805.0, 820.0, 830.0, 840.0, 850.0, 860.0],
                [800.0, 810.0, 820.0, 815.0, 812.0, 830.0, 840.0, 850.0],
            ]
        )
        layover, shadow = profile_masks(look, slant)
        assert layover.any() and shadow.any()
        testing.assert_backends_agree(profile_masks, look, slant)
        assert_traces(profile_masks, look, slant)


class TestBitmask:
    def test_isce3s_convention(self) -> None:
        got = layover_shadow_mask(
            np.asarray([False, False, True, True]),
            np.asarray([False, True, False, True]),
        )
        assert got.dtype == np.uint8
        assert got.tolist() == [0, 1, 2, 3]

    def test_broadcasts(self) -> None:
        got = layover_shadow_mask(
            np.asarray([[True], [False]]), np.asarray([True, False])
        )
        assert got.tolist() == [[3, 2], [1, 0]]

    def test_backends(self) -> None:
        layover = np.asarray([[False, True, True], [False, False, True]])
        shadow = np.asarray([[True, False, True], [False, True, False]])
        testing.assert_backends_agree(layover_shadow_mask, layover, shadow)


class TestActiveLayover:
    def test_curved_earth_compares_with_the_incidence(self) -> None:
        # a sphere of radius R with the sensor H above it, at 35° of incidence
        radius, height = 6_371_000.0, 693_000.0
        incidence = np.deg2rad(35.0)
        # sine rule: sin α / R = sin θ / (R + H); α = 31.15°
        look = np.arcsin(radius * np.sin(incidence) / (radius + height))
        # the angle at the Earth's centre between the sensor and the target
        centre = incidence - look
        sensor = np.asarray([0.0, radius + height])
        # a Gaussian hill (1500 m, σ = 1000 m) along the great circle, every 5 m
        along = np.arange(-15_000.0, 15_000.0, 5.0)
        angle = centre + along / radius
        z = 1500.0 * np.exp(-0.5 * (along / 1000.0) ** 2)
        dz = -along / 1000.0**2 * z * radius
        up = np.stack([np.sin(angle), np.cos(angle)], axis=-1)
        east = np.stack([np.cos(angle), -np.sin(angle)], axis=-1)
        point = (radius + z)[:, None] * up
        tangent = dz[:, None] * up + (radius + z)[:, None] * east
        sight = sensor - point
        slant = np.linalg.norm(sight, axis=-1)
        # ∂r/∂x, exactly, and the slope above the local horizontal
        falling = -(sight * tangent).sum(axis=-1) / slant <= 0
        slope = np.rad2deg(np.arctan(dz / (radius + z)))
        at_target = np.rad2deg(np.arccos((up * sight).sum(axis=-1) / slant))
        at_sensor = np.rad2deg(np.arccos(-(point - sensor)[:, 1] / slant))
        assert falling.any()
        assert (active_layover(slope, at_target) == falling).all()
        # the look angle at the sensor flags cells whose range still grows
        assert (active_layover(slope, at_sensor) & ~falling).any()
        # one facet on the sphere at θ = 35°: β = 32° and 34° lie between α
        # and θ, and the slant range still grows along them
        foot_up = np.asarray([np.sin(centre), np.cos(centre)])
        foot_east = np.asarray([np.cos(centre), -np.sin(centre)])
        foot = radius * foot_up
        for beta in (32.0, 34.0):
            step = np.cos(np.deg2rad(beta)) * foot_east
            step = step + np.sin(np.deg2rad(beta)) * foot_up
            change = (foot - sensor) @ step / np.linalg.norm(foot - sensor)
            assert change > 0
            assert not active_layover(beta, np.rad2deg(incidence))
            assert active_layover(beta, np.rad2deg(look))

    def test_radians(self) -> None:
        got = active_layover(np.deg2rad([20.0, 40.0]), np.deg2rad(35.0), degrees=False)
        assert got.tolist() == [False, True]

    def test_nan_is_not_layover(self) -> None:
        assert active_layover([np.nan, 50.0], [35.0, np.nan]).tolist() == [False, False]

    def test_backends(self) -> None:
        slope = np.linspace(-30.0, 60.0, 6).reshape(2, 3)
        look = np.full((2, 3), 35.0)
        assert_backends_agree(active_layover, slope, look)
        assert_traces(active_layover, slope.ravel(), look.ravel())
