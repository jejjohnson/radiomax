"""SAR calibration, and the range-Doppler geometry of a ground point in an image."""

from __future__ import annotations

from radiomax._src.sar.calibration import (
    beta0_to_sigma0,
    dn_to_backscatter,
    gamma0_to_sigma0,
    sigma0_to_beta0,
    sigma0_to_gamma0,
)
from radiomax._src.sar.doppler import zero_doppler_time
from radiomax._src.sar.orbit import orbit_state
from radiomax._src.sar.ranges import ground_range, radar_coordinates, slant_range
from radiomax._src.sar.terrain import facet_area, gamma_area, local_angles


__all__ = [
    "beta0_to_sigma0",
    "dn_to_backscatter",
    "facet_area",
    "gamma0_to_sigma0",
    "gamma_area",
    "ground_range",
    "local_angles",
    "orbit_state",
    "radar_coordinates",
    "sigma0_to_beta0",
    "sigma0_to_gamma0",
    "slant_range",
    "zero_doppler_time",
]
