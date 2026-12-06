"""SAR range-Doppler geometry against a circular orbit and a Sentinel-1 annotation.

The circular orbit is the one of the GeoStack's design prototype
(geostack ``docs/design/prototypes/sar_geocoding.py`` with
``configs/sar_geocoding.yaml``): 693 km, 98.18°, seen from WGS84 rotating, 17
state vectors 10 s apart, and nine targets on the ellipsoid at 32.5° to 46.7°
of incidence. The annotation is a real Sentinel-1A GRD product's
(``tests/data/make_s1_annotation.py`` says where it comes from).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _backends import needs_jax
from geophysix.constants import STANDARD
from geophysix.earth import WGS84, geodetic_to_ecef
from hypothesis import given, strategies as st
from pipekit_array import testing
from pipekit_array.testing import (
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
)

from radiomax.exceptions import ValidationError
from radiomax.sar import (
    ground_range,
    orbit_state,
    radar_coordinates,
    slant_range,
    zero_doppler_time,
)


# --- the prototype's circular orbit -------------------------------------------

#: GM of the Earth, m³ s⁻²; it only sets the orbit's speed
GM = 3.986004418e14
RADIUS = WGS84.semi_major + 693_000.0
INCLINATION = np.deg2rad(98.18)
NODE = np.deg2rad(40.0)
MEAN_MOTION = np.sqrt(GM / RADIUS**3)
NODES = np.arange(17) * 10.0
AXES = np.asarray([WGS84.semi_major, WGS84.semi_major, WGS84.semi_minor])


def circular_orbit(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The true Earth-fixed position, velocity and acceleration at times t."""
    t = np.atleast_1d(t)
    omega = WGS84.rotation_rate
    u = 0.3 + MEAN_MOTION * t
    cu, su = np.cos(u), np.sin(u)
    ci, si = np.cos(INCLINATION), np.sin(INCLINATION)
    cn, sn = np.cos(NODE), np.sin(NODE)
    p_hat = np.stack([cu * cn - su * ci * sn, cu * sn + su * ci * cn, su * si], -1)
    q_hat = np.stack([-su * cn - cu * ci * sn, -su * sn + cu * ci * cn, cu * si], -1)
    r_inertial = RADIUS * p_hat
    v_inertial = RADIUS * MEAN_MOTION * q_hat
    a_inertial = -(MEAN_MOTION**2) * r_inertial
    c, s = np.cos(omega * t), np.sin(omega * t)

    def rotate(x: np.ndarray) -> np.ndarray:
        # R_z(−ω t) x: inertial to Earth-fixed
        return np.stack(
            [c * x[:, 0] + s * x[:, 1], -s * x[:, 0] + c * x[:, 1], x[:, 2]], -1
        )

    def cross(x: np.ndarray) -> np.ndarray:
        # ω × x with ω = ω_E ẑ
        return omega * np.stack([-x[:, 1], x[:, 0], np.zeros_like(x[:, 0])], -1)

    r = rotate(r_inertial)
    v = rotate(v_inertial) - cross(r)
    a = rotate(a_inertial) - 2.0 * cross(v) - cross(cross(r))
    return r, v, a


POSITION, VELOCITY, _ = circular_orbit(NODES)
ORBIT = (NODES, POSITION, VELOCITY)


def ellipsoid_target(time: float, look_deg: float) -> np.ndarray:
    """The point of the ellipsoid seen at zero Doppler at a time, looking right."""
    r, v, _ = circular_orbit(np.asarray([time]))
    r, v = r[0], v[0]
    along = v / np.linalg.norm(v)
    down = -r / np.linalg.norm(r)
    down = down - (down @ along) * along
    down /= np.linalg.norm(down)
    right = np.cross(along, down)
    look = np.deg2rad(look_deg)
    direction = np.cos(look) * down + np.sin(look) * right
    o, d = r / AXES, direction / AXES
    qa, qb, qc = d @ d, 2.0 * (o @ d), o @ o - 1.0
    distance = (-qb - np.sqrt(qb**2 - 4.0 * qa * qc)) / (2.0 * qa)
    return r + distance * direction


TIMES = np.asarray([35.0, 80.0, 125.0])
TARGETS = np.stack(
    [ellipsoid_target(t, look) for t in TIMES for look in (29.0, 35.0, 41.0)]
)
TRUE_TIMES = np.repeat(TIMES, 3)


def doppler(time: np.ndarray, target: np.ndarray, method: str = "hermite") -> Any:
    """D(t) = (S(t) − P) · V(t) through radiomax's read-out."""
    s, v, _ = orbit_state(time, *ORBIT, method=method)
    return np.sum((s - target) * v, axis=-1)


def bisection(target: np.ndarray, tolerance: float = 1e-11) -> float:
    """The zero of D over the table, by bisection: the reference solver."""
    low, high = NODES[0], NODES[-1]
    at_low = doppler(np.asarray([low]), target)[0]
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        at_middle = doppler(np.asarray([middle]), target)[0]
        if np.sign(at_middle) == np.sign(at_low):
            low, at_low = middle, at_middle
        else:
            high = middle
    return 0.5 * (low + high)


# --- the Sentinel-1 annotation --------------------------------------------------

FIXTURE = Path(__file__).parent / "data" / "s1a_grd_annotation_05DE01.json"


def s1_annotation() -> SimpleNamespace:
    """The fixture's fields as arrays, under the names `radar_coordinates` reads."""
    fields = json.loads(FIXTURE.read_text())
    del fields["source"]
    return SimpleNamespace(
        **{k: np.asarray(v) if isinstance(v, list) else v for k, v in fields.items()}
    )


class TestOrbitState:
    def test_the_prototypes_errors_over_the_inner_100_s(self) -> None:
        # design §5: Hermite 0.25 mm, Lagrange below 10 nm, over [30 s, 130 s]
        dense = np.linspace(NODES[0], NODES[-1], 4001)
        inner = (dense >= NODES[3]) & (dense <= NODES[-4])
        true_position, true_velocity, _ = circular_orbit(dense)
        for method, position_bound, velocity_bound in (
            ("hermite", 1e-3, 1e-4),
            ("lagrange", 1e-6, 1e-9),
        ):
            s, v, _ = orbit_state(dense, *ORBIT, method=method)
            position_error = np.linalg.norm(s - true_position, axis=-1)[inner]
            velocity_error = np.linalg.norm(v - true_velocity, axis=-1)[inner]
            assert position_error.max() < position_bound
            assert velocity_error.max() < velocity_bound

    def test_the_acceleration_is_the_orbits(self) -> None:
        dense = np.linspace(NODES[3], NODES[-4], 501)
        _, _, true_acceleration = circular_orbit(dense)
        for method in ("hermite", "lagrange"):
            _, _, a = orbit_state(dense, *ORBIT, method=method)
            # |A| ≈ 7.6 m s⁻²; Hermite's second derivative is the least accurate
            assert_matches_oracle(a, true_acceleration, rtol=0.0, atol=1e-3)

    def test_hermite_reproduces_a_cubic(self) -> None:
        nodes = np.asarray([0.0, 3.0, 4.5, 10.0])
        coefficients = np.asarray(
            [[1.0, -2.0, 0.5], [3.0, 0.1, -1.0], [-0.4, 0.3, 0.05], [0.2, 0.0, 2.0]]
        )

        def cubic(t):
            # S(t) = c₀ + c₁ t + c₂ t² + c₃ t³, per axis
            t = t[:, None]
            return (
                coefficients[0]
                + coefficients[1] * t
                + coefficients[2] * t**2
                + coefficients[3] * t**3
            )

        def slope(t):
            # V(t) = c₁ + 2 c₂ t + 3 c₃ t²
            t = t[:, None]
            return (
                coefficients[1]
                + 2.0 * coefficients[2] * t
                + 3.0 * coefficients[3] * t**2
            )

        def curvature(t):
            # A(t) = 2 c₂ + 6 c₃ t
            return 2.0 * coefficients[2] + 6.0 * coefficients[3] * t[:, None]

        t = np.linspace(-1.0, 11.0, 37)
        s, v, a = orbit_state(t, nodes, cubic(nodes), slope(nodes))
        assert_matches_oracle(s, cubic(t), rtol=1e-12, atol=1e-10)
        assert_matches_oracle(v, slope(t), rtol=1e-12, atol=1e-10)
        assert_matches_oracle(a, curvature(t), rtol=0.0, atol=1e-10)

    def test_lagrange_reproduces_a_degree_7_polynomial(self) -> None:
        nodes = np.arange(10) * 1.5
        power = np.arange(8)
        weights = np.asarray([[1.0, 0.5, -0.2], [0.3, 1.0, 0.0]] + [[0.01] * 3] * 6)

        def polynomial(t):
            return (t[:, None] ** power) @ weights

        def derivative(t):
            return (power[1:] * t[:, None] ** (power[1:] - 1)) @ weights[1:]

        t = np.linspace(0.0, 13.5, 28)
        s, v, a = orbit_state(
            t, nodes, polynomial(nodes), derivative(nodes), method="lagrange"
        )
        assert_matches_oracle(s, polynomial(t), rtol=1e-9)
        # the velocity polynomial is degree 6, so its 8-point read-out is exact
        assert_matches_oracle(v, derivative(t), rtol=1e-9)
        second = (
            power[2:] * (power[2:] - 1) * t[:, None] ** (power[2:] - 2)
        ) @ weights[2:]
        assert_matches_oracle(a, second, rtol=1e-8)

    @pytest.mark.parametrize("method", ["hermite", "lagrange"])
    def test_the_state_vectors_at_the_nodes(self, method) -> None:
        s, v, _ = orbit_state(NODES, *ORBIT, method=method)
        assert_matches_oracle(s, POSITION, rtol=1e-15)
        assert_matches_oracle(v, VELOCITY, rtol=1e-12)

    def test_the_shape_of_time_is_kept(self) -> None:
        t = np.full((2, 3), 42.0)
        s, v, a = orbit_state(t, *ORBIT)
        assert s.shape == v.shape == a.shape == (2, 3, 3)
        s0, _, _ = orbit_state(42.0, *ORBIT)
        assert s0.shape == (3,)
        assert_matches_oracle(s0, s[0, 0], rtol=0.0)

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"method": "spline"}, "method must be one of"),
            ({"orbit_time": NODES[:, None]}, "orbit_time must have shape"),
            ({"orbit_position": POSITION[:, :2]}, "orbit_position must have shape"),
            ({"orbit_velocity": VELOCITY[:-1]}, "orbit_velocity must have shape"),
        ],
    )
    def test_invalid_arguments(self, change, match) -> None:
        arguments = {
            "orbit_time": NODES,
            "orbit_position": POSITION,
            "orbit_velocity": VELOCITY,
        } | change
        with pytest.raises(ValidationError, match=match):
            orbit_state(np.asarray([1.0]), **arguments)

    def test_lagrange_needs_eight_vectors(self) -> None:
        with pytest.raises(ValidationError, match="lagrange needs 8"):
            orbit_state(5.0, NODES[:4], POSITION[:4], VELOCITY[:4], method="lagrange")

    @pytest.mark.parametrize("method", ["hermite", "lagrange"])
    @pytest.mark.slow
    def test_gradient_and_backends(self, method) -> None:
        # the velocity is the derivative of the position in time
        assert_grad_matches_fd(
            lambda t: orbit_state(t, *ORBIT, method=method)[0],
            np.asarray([37.0, 81.5]),
            eps=1e-4,
        )
        t = np.asarray([3.0, 47.5, 80.0, 159.0])
        for part in range(3):
            # float32 holds an ECEF coordinate to 0.5 m
            testing.assert_backends_agree(
                lambda *a, k=part: orbit_state(*a, method=method)[k],
                t,
                *ORBIT,
                rtol=1e-11,
                rtol32=1e-3,
                atol32=1.0,
            )
        # A cancels positions of 7 × 10⁶ m over h² = 100 s²: rounding near 10⁻¹¹
        assert_traces(lambda x: orbit_state(x, *ORBIT, method=method), t, rtol=1e-9)


class TestZeroDoppler:
    def test_agrees_with_bisection(self) -> None:
        # design §5: Newton and bisection 2.9 × 10⁻¹⁰ s apart, bisection to 10⁻⁹ s
        got = zero_doppler_time(TARGETS, *ORBIT)
        reference = np.asarray([bisection(p) for p in TARGETS])
        assert_matches_oracle(got, reference, rtol=0.0, atol=1e-9)
        # D is a sum of terms near 6 × 10⁹ m² s⁻¹ and S has a float64 spacing
        # of 10⁻⁹ m, so |D| has a floor near 10⁻⁵ m² s⁻¹ (measured 3.7 × 10⁻⁵,
        # a time residual of 7 × 10⁻¹³ s)
        assert np.abs(doppler(got, TARGETS)).max() < 1e-4
        # the targets were placed at these times on the true orbit
        assert_matches_oracle(got, TRUE_TIMES, rtol=0.0, atol=1e-6)

    def test_lagrange(self) -> None:
        got = zero_doppler_time(TARGETS, *ORBIT, method="lagrange")
        assert np.abs(doppler(got, TARGETS, method="lagrange")).max() < 1e-4
        assert_matches_oracle(got, TRUE_TIMES, rtol=0.0, atol=1e-9)

    def test_four_steps_suffice(self) -> None:
        # design §5: with D′ exact, 1 to 4 steps from the table's middle
        four = zero_doppler_time(TARGETS, *ORBIT, iterations=4)
        assert np.abs(doppler(four, TARGETS)).max() < 1e-4

    def test_initial(self) -> None:
        near = zero_doppler_time(
            TARGETS, *ORBIT, initial=TRUE_TIMES + 0.5, iterations=2
        )
        assert_matches_oracle(near, TRUE_TIMES, rtol=0.0, atol=1e-6)
        scalar = zero_doppler_time(TARGETS, *ORBIT, initial=0.0)
        assert_matches_oracle(scalar, TRUE_TIMES, rtol=0.0, atol=1e-6)

    def test_a_target_beyond_the_table_stops_at_its_end(self) -> None:
        late = ellipsoid_target(200.0, 35.0)
        assert float(zero_doppler_time(late, *ORBIT)) == NODES[-1]

    @needs_jax
    def test_a_time_held_at_the_tables_end_does_not_move(self) -> None:
        import jax

        late = ellipsoid_target(200.0, 35.0)
        gradient = jax.grad(lambda p: zero_doppler_time(p, *ORBIT))(late)
        assert np.asarray(gradient).tolist() == [0.0, 0.0, 0.0]
        orbit = jax.grad(lambda s: zero_doppler_time(late, NODES, s, VELOCITY))(
            POSITION
        )
        assert not np.asarray(orbit).any()

    def test_the_shape_of_the_target_is_kept(self) -> None:
        got = zero_doppler_time(TARGETS.reshape(3, 3, 3), *ORBIT)
        assert got.shape == (3, 3)
        assert zero_doppler_time(TARGETS[0], *ORBIT).shape == ()

    @pytest.mark.parametrize(
        ("target", "options", "match"),
        [
            (TARGETS[:, :2], {}, "target must have shape"),
            (TARGETS, {"iterations": 0}, "iterations must be positive"),
            (TARGETS, {"method": "linear"}, "method must be one of"),
            (TARGETS, {"initial": np.zeros(4)}, "initial must broadcast to"),
            (TARGETS[:2], {"initial": np.zeros((3, 2))}, "initial must broadcast to"),
        ],
    )
    def test_invalid_arguments(self, target, options, match) -> None:
        with pytest.raises(ValidationError, match=match):
            zero_doppler_time(target, *ORBIT, **options)

    @pytest.mark.slow
    def test_backends(self) -> None:
        # in float32 an ECEF coordinate is 0.5 m, and t near 35 s is 4 μs
        testing.assert_backends_agree(
            zero_doppler_time, TARGETS, *ORBIT, rtol=1e-12, rtol32=1e-4
        )
        assert_traces(lambda target: zero_doppler_time(target, *ORBIT), TARGETS)

    @needs_jax
    def test_the_jvp_is_the_implicit_derivative(self) -> None:
        import jax

        point = TARGETS[4]
        time = float(zero_doppler_time(point, *ORBIT))
        s, v, a = (x[0] for x in orbit_state(np.asarray([time]), *ORBIT))
        # ∂t/∂P = Vᵀ / D′(t), D′ = ‖V‖² + (S − P) · A
        slope = v @ v + (s - point) @ a
        gradient = jax.grad(lambda p: zero_doppler_time(p, *ORBIT))(point)
        assert_matches_oracle(gradient, v / slope, rtol=1e-9)
        # 40 steps: the gradient does not unroll the loop, so it is the same
        one = jax.grad(lambda p: zero_doppler_time(p, *ORBIT, iterations=40))(point)
        assert_matches_oracle(one, gradient, rtol=1e-12)

    @pytest.mark.slow
    def test_gradients_against_finite_differences(self) -> None:
        # in the target, and in the orbit's positions and velocities
        assert_grad_matches_fd(
            lambda p: zero_doppler_time(p, *ORBIT), TARGETS[:3], eps=1e-2
        )
        assert_grad_matches_fd(
            lambda s: zero_doppler_time(TARGETS[4], NODES, s, VELOCITY),
            POSITION,
            eps=1e-2,
            indices=range(18, 36),
        )
        assert_grad_matches_fd(
            lambda v: zero_doppler_time(TARGETS[4], NODES, POSITION, v),
            VELOCITY,
            eps=1e-4,
            indices=range(18, 36),
        )


class TestRanges:
    @given(
        st.lists(st.floats(-1e7, 1e7), min_size=6, max_size=6),
        st.lists(st.floats(-1e6, 1e6), min_size=3, max_size=3),
    )
    def test_the_slant_range_is_a_distance(self, points, shift) -> None:
        target, position = np.asarray(points[:3]), np.asarray(points[3:])
        got = slant_range(target, position)
        assert_matches_oracle(got, np.linalg.norm(position - target), rtol=1e-15)
        moved = slant_range(target + np.asarray(shift), position + np.asarray(shift))
        assert_matches_oracle(moved, got, rtol=1e-9, atol=1e-6)

    @pytest.mark.slow
    @needs_jax
    def test_the_slant_range_at_zero_doppler_is_an_envelope(self) -> None:
        import jax

        def range_at_zero_doppler(p):
            t = zero_doppler_time(p, *ORBIT)
            s, _, _ = orbit_state(t, *ORBIT)
            return slant_range(p, s)

        point = TARGETS[4]
        s, _, _ = orbit_state(zero_doppler_time(point, *ORBIT), *ORBIT)
        r = np.linalg.norm(s - point)
        # ∂r/∂P = −(S − P)ᵀ / r, since ∂r/∂t = 0 there
        gradient = jax.grad(range_at_zero_doppler)(point)
        assert_matches_oracle(gradient, -(s - point) / r, rtol=1e-9)
        assert_grad_matches_fd(range_at_zero_doppler, TARGETS[:3], eps=1e-2)

    def test_the_ground_range_is_the_nearest_sets_polynomial(self) -> None:
        times = np.asarray([0.0, 1.0, 2.0])
        origin = np.asarray([8e5, 8.1e5, 8.2e5])
        coefficients = np.asarray(
            [[0.0, 2.0, 1e-6], [5.0, 1.9, -1e-6], [-3.0, 2.1, 0.0]]
        )
        slant = np.asarray([8.3e5, 8.3e5, 8.3e5, 8.3e5, 8.3e5])
        azimuth = np.asarray([-5.0, 0.49, 0.51, 1.6, 9.0])
        got = ground_range(slant, azimuth, times, origin, coefficients)
        nearest = [0, 0, 1, 2, 2]
        expected = [
            np.polyval(coefficients[k][::-1], 8.3e5 - origin[k]) for k in nearest
        ]
        assert_matches_oracle(got, np.asarray(expected), rtol=1e-14)

    def test_the_ground_range_broadcasts(self) -> None:
        got = ground_range(np.full((2, 3), 8.1e5), 0.0, [0.0], [8e5], [[1.0, 2.0]])
        assert got.shape == (2, 3)
        assert_matches_oracle(got, np.full((2, 3), 1.0 + 2e4), rtol=1e-15)

    @pytest.mark.parametrize(
        ("sets", "match"),
        [
            (([[0.0]], [8e5], [[1.0]]), "srgr_time must have shape"),
            (([0.0, 1.0], [8e5], [[1.0], [1.0]]), "srgr_origin must have shape"),
            (([0.0, 1.0], [8e5, 8e5], [1.0, 1.0]), "srgr_coefficients must have"),
        ],
    )
    def test_invalid_sets(self, sets, match) -> None:
        with pytest.raises(ValidationError, match=match):
            ground_range(8e5, 0.0, *sets)

    def test_invalid_points(self) -> None:
        with pytest.raises(ValidationError, match="position must have shape"):
            slant_range(TARGETS, TARGETS[:, :2])

    @pytest.mark.slow
    def test_gradient_and_backends(self) -> None:
        assert_grad_matches_fd(
            lambda x: slant_range(x[:3], x[3:]),
            np.concatenate([TARGETS[0], POSITION[2]]),
            eps=1e-2,
        )
        testing.assert_backends_agree(slant_range, TARGETS, POSITION[:9])
        assert_traces(slant_range, TARGETS, POSITION[:9])
        sets = (np.asarray([0.0, 1.0]), np.asarray([8e5, 8e5]), np.ones((2, 4)))
        slant = np.linspace(8.0e5, 9.0e5, 5)
        azimuth = np.linspace(-1.0, 2.0, 5)

        assert_grad_matches_fd(
            lambda r: ground_range(r, azimuth, *sets), slant, eps=1e-2
        )
        testing.assert_backends_agree(ground_range, slant, azimuth, *sets)
        assert_traces(lambda r, t: ground_range(r, t, *sets), slant, azimuth)


class TestRadarCoordinates:
    def test_a_slc_columns_delay(self) -> None:
        # τ = 2r/c, and j Δτ = τ − τ₀
        interval = 1.0 / 64.345238125e6
        slc = SimpleNamespace(
            orbit_time=NODES,
            orbit_position=POSITION,
            orbit_velocity=VELOCITY,
            first_line_time=20.0,
            azimuth_interval=2e-3,
            slant_range_time=5.3e-3,
            range_sampling_interval=interval,
        )
        line, column = radar_coordinates(TARGETS, slc, product="slc")
        time = zero_doppler_time(TARGETS, *ORBIT)
        s, _, _ = orbit_state(time, *ORBIT)
        delay = 2.0 * slant_range(TARGETS, s) / STANDARD.speed_of_light
        assert_matches_oracle(column * interval, delay - 5.3e-3, rtol=1e-14)
        assert_matches_oracle(line, (time - 20.0) / 2e-3, rtol=1e-14)

    def test_an_unknown_product(self) -> None:
        with pytest.raises(ValidationError, match="product must be one of"):
            radar_coordinates(TARGETS, s1_annotation(), product="ocn")

    def test_the_geolocation_grid_of_a_sentinel_1_product(self) -> None:
        annotation = s1_annotation()
        x, y, z = geodetic_to_ecef(
            annotation.grid_longitude, annotation.grid_latitude, annotation.grid_height
        )
        points = np.stack([x, y, z], axis=-1)
        line, column = radar_coordinates(points, annotation)
        # measured: 0.018 pixel at worst over the 210 points
        assert np.abs(column - annotation.grid_pixel).max() < 0.1
        # the solve finds the grid's own azimuth time: measured 3.4 μs at worst
        time = zero_doppler_time(points, *_orbit_of(annotation))
        assert np.abs(time - annotation.grid_time).max() < 1e-5
        # the grid's line numbers sit 0.16 to 0.19 of a line before its own
        # azimuth times, (t − t₀)/Δt; against those times the line is exact
        grid_line = annotation.grid_time / annotation.azimuth_interval
        assert np.abs(line - grid_line).max() < 0.1
        offset = grid_line - annotation.grid_line
        assert_matches_oracle(line - annotation.grid_line, offset, rtol=0.0, atol=0.01)

    def test_initial_and_lagrange_on_the_product(self) -> None:
        annotation = s1_annotation()
        x, y, z = geodetic_to_ecef(
            annotation.grid_longitude, annotation.grid_latitude, annotation.grid_height
        )
        points = np.stack([x, y, z], axis=-1)
        reference = radar_coordinates(points, annotation)
        started = radar_coordinates(points, annotation, initial=annotation.grid_time)
        lagrange = radar_coordinates(points, annotation, method="lagrange")
        for got in (started, lagrange):
            for part, expected in zip(got, reference, strict=True):
                assert np.abs(part - expected).max() < 1e-2

    @pytest.mark.slow
    def test_backends(self) -> None:
        # a GRD on the circular orbit; a Sentinel-1 set's high-order coefficients
        # (down to 10⁻³⁸) are below float32's normal range, so the sets here are
        # of degree 2
        names = (
            *ORBIT_FIELDS,
            "first_line_time",
            "azimuth_interval",
            "ground_spacing",
            "srgr_time",
            "srgr_origin",
            "srgr_coefficients",
        )
        tables = (
            *ORBIT,
            np.asarray(20.0),
            np.asarray(2e-3),
            np.asarray(10.0),
            np.asarray([0.0, 80.0, 160.0]),
            np.full(3, 8e5),
            np.asarray([[0.0, 1.9, 1e-7], [1.0, 1.9, 1e-7], [2.0, 1.9, 1e-7]]),
        )

        def grd(target, *values):
            fields = dict(zip(names, values, strict=True))
            return radar_coordinates(target, SimpleNamespace(**fields))

        # in float32 an ECEF coordinate is 0.5 m and t near 125 s is 8 μs
        testing.assert_backends_agree(
            grd, TARGETS, *tables, rtol=1e-10, rtol32=1e-3, atol32=5.0
        )
        assert_traces(lambda target: grd(target, *tables), TARGETS, rtol=1e-10)


ORBIT_FIELDS = ("orbit_time", "orbit_position", "orbit_velocity")


def _orbit_of(annotation: SimpleNamespace) -> tuple[np.ndarray, ...]:
    return tuple(getattr(annotation, name) for name in ORBIT_FIELDS)
