"""Terrain angles and areas: flat ground, tilted planes and the prototype's hill.

The hill is the GeoStack design prototype's (geostack
``docs/design/prototypes/sar_geocoding.py``, ``configs/sar_geocoding.yaml``,
group ``gamma``): one range line, 693 km up, a Gaussian hill 1500 m high and
1 km wide at 35° of incidence, facets 0.25 m long, slant bins of 10 m.
"""

from __future__ import annotations

import numpy as np
import pytest
from geophysix.earth import WGS84, geodetic_to_ecef
from hypothesis import given, strategies as st
from pipekit_array import testing
from pipekit_array.testing import (
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
)
from test_sar_geometry import ORBIT, TARGETS, s1_annotation

from radiomax.exceptions import ValidationError
from radiomax.sar import (
    beta0_to_sigma0,
    facet_area,
    gamma_area,
    local_angles,
    orbit_state,
    sigma0_to_gamma0,
    zero_doppler_time,
)


def ellipsoid_normals(points: np.ndarray) -> np.ndarray:
    """The geodetic normals of points on WGS84, P/(a², a², b²) normalised."""
    scale = np.asarray([WGS84.semi_major**2, WGS84.semi_major**2, WGS84.semi_minor**2])
    normal = points / scale
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def sensor_at_zero_doppler(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S and V of the prototype's orbit at each point's zero-Doppler time."""
    time = zero_doppler_time(points, *ORBIT)
    position, velocity, _ = orbit_state(time, *ORBIT)
    return position, velocity


#: The local frame of a range line: x across track, y along it, z up, with
#: the Earth's centre far below so that "up" is away from it
EARTH_BELOW = np.asarray([0.0, 0.0, 6.4e6])
HEIGHT = 693_000.0


def hill_line(
    height: float, width: float, incidence: float, step: float, half_width: float
) -> dict[str, np.ndarray]:
    """One range line over a Gaussian hill: the prototype's ``hill_line`` in 3-D.

    The sensor flies along y at the height H above x = 0, looking right (+x).
    The profile is two rows of vertices 1 m apart along track.
    """
    x0 = HEIGHT * np.tan(np.deg2rad(incidence))
    x = np.arange(-half_width, half_width, step)
    z = height * np.exp(-0.5 * (x / width) ** 2)
    across = x0 + x
    rows = [np.stack([across, np.full_like(x, y), z], axis=-1) for y in (0.0, 1.0)]
    vertices = np.stack(rows, axis=1) + EARTH_BELOW
    area, normal = facet_area(vertices)
    centre = (vertices[:-1, :-1] + vertices[1:, 1:]) / 2.0
    centre = centre[:, 0]
    sensor = np.asarray([0.0, 0.5, HEIGHT]) + EARTH_BELOW
    offset = sensor - centre
    slant = np.linalg.norm(offset, axis=-1)
    # α, the look angle from the sensor's vertical
    look = np.arctan2(centre[:, 0] - sensor[0], sensor[2] - centre[:, 2])
    theta, psi = local_angles(
        centre, np.broadcast_to(sensor, centre.shape), [0.0, 7.5e3, 0.0], normal[:, 0]
    )
    return {
        "area": area[:, 0],
        "slant": slant,
        "look": look,
        "theta": theta,
        "psi": psi,
        "hill": z[:-1] > 1.0,
        "across": across,
        "z": z,
    }


#: The prototype's ``target`` looks along ``along × down``, which is the left of
#: the track in a right-handed frame, so its targets are seen looking left
LEFT = {"right_looking": False}


class TestLocalAngles:
    def test_flat_ground_is_the_ellipsoid_incidence(self) -> None:
        position, velocity = sensor_at_zero_doppler(TARGETS)
        normal = ellipsoid_normals(TARGETS)
        theta, psi = local_angles(TARGETS, position, velocity, normal, **LEFT)
        sight = position - TARGETS
        sight /= np.linalg.norm(sight, axis=-1, keepdims=True)
        incidence = np.rad2deg(np.arccos(np.sum(normal * sight, axis=-1)))
        assert_matches_oracle(theta, incidence, rtol=1e-12)
        # ψ = 90° − θ on flat ground only up to the sensor's velocity not being
        # parallel to the ground: measured 3.7 × 10⁻⁴ degrees at worst here
        assert_matches_oracle(psi, 90.0 - incidence, rtol=0.0, atol=1e-3)

    def test_a_flat_facet_gives_beta0_tan_theta_both_ways(self) -> None:
        # Ulander: γ⁰_T = β⁰ cos ψ / cos θ_loc. Small, for a radar pixel that
        # holds one facet: A_β = a cos ψ, A_γ = a cos θ_loc, γ⁰_T = β⁰ A_β/A_γ
        position, velocity = sensor_at_zero_doppler(TARGETS)
        normal = ellipsoid_normals(TARGETS)
        theta, psi = local_angles(TARGETS, position, velocity, normal, **LEFT)
        beta0 = np.linspace(0.05, 0.5, TARGETS.shape[0])
        area = 400.0
        ulander = beta0 * np.cos(np.deg2rad(psi)) / np.cos(np.deg2rad(theta))
        small = beta0 * area * np.cos(np.deg2rad(psi)) / gamma_area(area, theta)
        ellipsoid = sigma0_to_gamma0(beta0_to_sigma0(beta0, theta), theta)
        assert_matches_oracle(small, ulander, rtol=1e-14)
        # cos ψ / cos θ is tan θ only as far as ψ = 90° − θ (the test above):
        # measured 1.0 × 10⁻⁵ apart at worst, 4.4 × 10⁻⁵ dB
        assert_matches_oracle(ulander, ellipsoid, rtol=2e-5)
        assert_matches_oracle(ellipsoid, beta0 * np.tan(np.deg2rad(theta)), rtol=1e-14)

    def test_sentinel_1_looks_right(self) -> None:
        # the fixture's grid points on the ellipsoid: θ + ψ = 90°, measured to
        # 2.4 × 10⁻⁴ degrees (the zero-Doppler plane is not quite normal to the
        # ground track on a rotating Earth)
        annotation = s1_annotation()
        x, y, z = geodetic_to_ecef(
            annotation.grid_longitude, annotation.grid_latitude, 0.0
        )
        points = np.stack([x, y, z], axis=-1)
        time = zero_doppler_time(
            points,
            annotation.orbit_time,
            annotation.orbit_position,
            annotation.orbit_velocity,
        )
        position, velocity, _ = orbit_state(
            time,
            annotation.orbit_time,
            annotation.orbit_position,
            annotation.orbit_velocity,
        )
        theta, psi = local_angles(points, position, velocity, ellipsoid_normals(points))
        assert np.abs(theta + psi - 90.0).max() < 1e-3

    def test_the_look_side_and_a_facet_facing_away(self) -> None:
        target = [0.0, 0.0, 0.0]
        sensor = [0.0, 7e5, 7e5]
        velocity = [7e3, 0.0, 0.0]
        _, right = local_angles(target, sensor, velocity, [0.0, 0.0, 1.0])
        _, left = local_angles(
            target, sensor, velocity, [0.0, 0.0, 1.0], right_looking=False
        )
        assert_matches_oracle(left, 180.0 - right, rtol=1e-14)
        # a slope of 60° facing away from the sensor
        away = [0.0, -np.sin(np.deg2rad(60.0)), np.cos(np.deg2rad(60.0))]
        theta, _ = local_angles(target, sensor, velocity, away)
        assert_matches_oracle(theta, 105.0, rtol=1e-14)
        radians, _ = local_angles(target, sensor, velocity, away, degrees=False)
        assert_matches_oracle(radians, np.deg2rad(105.0), rtol=1e-14)

    def test_invalid_vectors(self) -> None:
        with pytest.raises(ValidationError, match="terrain_normal must have shape"):
            local_angles(TARGETS, TARGETS, TARGETS, TARGETS[:, :2])

    @pytest.mark.slow
    def test_gradient_and_backends(self) -> None:
        position, velocity = sensor_at_zero_doppler(TARGETS)
        normal = ellipsoid_normals(TARGETS) + 0.1 * np.asarray([0.3, -0.2, 0.1])
        for part in range(2):
            testing.assert_backends_agree(
                lambda *a, k=part: local_angles(*a)[k],
                TARGETS,
                position,
                velocity,
                normal,
                rtol=1e-10,
                rtol32=1e-3,
            )
        assert_traces(local_angles, TARGETS, position, velocity, normal)
        assert_grad_matches_fd(
            lambda n: local_angles(TARGETS[0], position[0], velocity[0], n),
            normal[0],
        )


class TestFacetArea:
    def test_a_flat_grid(self) -> None:
        x, y = np.meshgrid(np.arange(4) * 30.0, np.arange(5) * 30.0, indexing="ij")
        vertices = np.stack([x, y, np.full_like(x, 6.4e6)], axis=-1)
        area, normal = facet_area(vertices)
        assert area.shape == (3, 4)
        assert normal.shape == (3, 4, 3)
        assert_matches_oracle(area, np.full((3, 4), 900.0), rtol=1e-12)
        assert_matches_oracle(
            normal, np.broadcast_to([0.0, 0.0, 1.0], (3, 4, 3)), rtol=0.0, atol=1e-15
        )

    @given(st.floats(0.0, 80.0), st.floats(1.0, 100.0))
    def test_a_tilted_plane(self, tilt, spacing) -> None:
        x, y = np.meshgrid(
            np.arange(3) * spacing, np.arange(3) * spacing, indexing="ij"
        )
        angle = np.deg2rad(tilt)
        z = 6.4e6 + x * np.tan(angle)
        area, normal = facet_area(np.stack([x, y, z], axis=-1))
        # a = spacing² / cos(tilt)
        assert_matches_oracle(
            area, np.full((2, 2), spacing**2 / np.cos(angle)), rtol=1e-8
        )
        expected = np.asarray([-np.sin(angle), 0.0, np.cos(angle)])
        assert_matches_oracle(
            normal, np.broadcast_to(expected, (2, 2, 3)), rtol=0.0, atol=1e-8
        )

    def test_the_normal_points_up_whichever_way_the_grid_runs(self) -> None:
        x, y = np.meshgrid(np.arange(3) * 30.0, np.arange(3) * 30.0, indexing="ij")
        vertices = np.stack([x, y, 6.4e6 + 0.3 * x], axis=-1)
        _, normal = facet_area(vertices)
        _, flipped = facet_area(vertices[::-1])
        assert_matches_oracle(flipped, normal[::-1], rtol=1e-12)
        assert (normal[..., 2] > 0).all()

    def test_invalid_vertices(self) -> None:
        with pytest.raises(ValidationError, match="dem_ecef must have shape"):
            facet_area(np.zeros((1, 4, 3)))
        with pytest.raises(ValidationError, match="dem_ecef must have shape"):
            facet_area(np.zeros((4, 4)))

    @pytest.mark.slow
    def test_gradient_and_backends(self) -> None:
        x, y = np.meshgrid(np.arange(3) * 30.0, np.arange(4) * 30.0, indexing="ij")
        # near the origin, so that float32 keeps the centimetres; the normal
        # still points away from the origin
        z = 1e3 + 5.0 * np.sin(x / 20.0) + 3.0 * np.cos(y / 15.0)
        vertices = np.stack([x, y, z], axis=-1)
        for part in range(2):
            testing.assert_backends_agree(
                lambda v, k=part: facet_area(v)[k],
                vertices,
                rtol=1e-10,
                rtol32=1e-3,
                atol32=1e-2,
            )
        assert_traces(facet_area, np.stack([vertices, vertices + 1.0]))
        assert_grad_matches_fd(lambda v: facet_area(v)[0], vertices, eps=1e-3)


class TestGammaArea:
    @given(st.floats(0.0, 1e6), st.floats(0.0, 180.0))
    def test_never_negative_and_at_most_the_area(self, area, incidence) -> None:
        got = float(gamma_area(area, incidence))
        assert 0.0 <= got <= area * (1.0 + 1e-15)

    def test_gradient_and_backends(self) -> None:
        area = np.linspace(100.0, 900.0, 6).reshape(2, 3)
        incidence = np.linspace(10.0, 85.0, 6).reshape(2, 3)
        assert_grad_matches_fd(
            lambda v: gamma_area(1e3 * v[0], 40.0 * v[1]), np.asarray([0.9, 1.1])
        )
        from _backends import assert_backends_agree

        assert_backends_agree(gamma_area, area, incidence)
        assert_traces(gamma_area, area.ravel(), incidence.ravel())


class TestTheHill:
    @pytest.mark.slow
    def test_ulander_and_small_outside_layover(self) -> None:
        # β⁰ is made with γ⁰ = 1 everywhere by an independent 2-D area model:
        # each segment of the profile, 1 m wide along track, returns its
        # length times the cosine between its normal and the line of sight.
        # Small's γ⁰_T divides it by radiomax's A_γ (facet_area, local_angles,
        # gamma_area), so it gives 1 only if those agree with the 2-D model;
        # Ulander's cos ψ / cos θ_loc is then compared with it bin by bin.
        line = hill_line(1500.0, 1000.0, 35.0, step=0.25, half_width=6000.0)
        visible = line["look"] >= np.maximum.accumulate(line["look"]) - 1e-12
        # --- β⁰ from the 2-D profile, with NumPy only ---
        run = np.diff(line["across"])
        rise = np.diff(line["z"])
        length = np.hypot(run, rise)
        # n̂ = (−Δz, Δx)/L, pointing up
        normal_x, normal_z = -rise / length, run / length
        middle_x = (line["across"][:-1] + line["across"][1:]) / 2.0
        middle_z = (line["z"][:-1] + line["z"][1:]) / 2.0
        to_x, to_z = -middle_x, HEIGHT - middle_z
        distance = np.hypot(to_x, to_z)
        cosine = (normal_x * to_x + normal_z * to_z) / distance
        returned = np.where(visible & (cosine > 0), length * 1.0 * cosine, 0.0)
        # slant bins of 10 m; A_β = 1 m along track × 10 m
        bins = np.floor((line["slant"] - line["slant"].min()) / 10.0).astype(int)
        a_beta = 10.0
        beta0 = np.bincount(bins, weights=returned) / a_beta
        # --- Small: A_γ = Hᵀ (a ⊙ cos θ_loc), H reading each bin into its facets ---
        a_gamma = np.where(visible, gamma_area(line["area"], line["theta"]), 0.0)
        power = np.bincount(bins, weights=a_gamma)
        small = beta0 * a_beta / np.where(power > 0, power, 1.0)
        # Ulander per bin, with the area-weighted cosines of its visible facets
        weight = np.where(visible, line["area"], 0.0)
        total = np.bincount(bins, weights=weight)
        cos_psi = np.bincount(bins, weights=weight * np.cos(np.deg2rad(line["psi"])))
        cos_theta = np.bincount(
            bins, weights=weight * np.cos(np.deg2rad(line["theta"]))
        )
        ulander = beta0 * cos_psi / np.where(cos_theta > 0, cos_theta, 1.0)
        # layover bins: the slant range decreases along x somewhere in them
        layover = np.bincount(bins, weights=np.gradient(line["slant"]) <= 0) > 0
        counts = np.bincount(bins)
        # whole bins only, and none that holds a facet facing away
        keep = (counts > 0) & (power > 0) & ~layover & (total > 0)
        keep[[0, -1]] = False
        # measured: the largest |γ⁰_T − 1| is 2.0e-10 (8.9e-10 dB)
        assert_matches_oracle(small[keep], np.ones(keep.sum()), rtol=1e-8)
        gap_db = np.abs(10.0 * np.log10(ulander[keep] / small[keep]))
        # measured: 0.127 dB at worst and 0.020 dB in the median over the 675
        # bins kept (see the PR)
        assert gap_db.max() < 0.15
