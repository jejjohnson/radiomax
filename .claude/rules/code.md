---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your machine and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **NumPy ≥ 2.0** | The default namespace; host-side builders | NumPy in gives NumPy out; no function needs JAX or xarray installed. |
| **pipekit-array** (`pipekit_array.arrays`) | The namespace, the dtype and the device of a call, and DataArrays | A change to them is made there, so that geophysix and gridax get it too. Only functions of the array API standard are called on the namespace; `array_api_strict` in the tests refuses the rest. |
| **geophysix** | Constants, `Ellipsoid`, Earth-centred coordinates | No constant or Earth radius is written here. |
| **JAX** (extra `jax`) | The same functions under `jit`, `vmap` and `grad` | Never imported at module level. |
| **xarray** (extra `xarray`) | A DataArray in, a DataArray out | Imported only when a DataArray arrives. |
| **`dataclasses`** | Records such as a band's coefficients | `frozen=True`, `slots=True`, passed as keyword arguments with defaults. |
| **pvlib, georeader, pyproj, hypothesis, array-api-strict** (the `test` group) | Reference results and property tests | Never a runtime import; an oracle test skips when its package is missing. |
| **integrix, functax** (the `oracles-jax` group) | Reference results that need JAX | Only the job with every extra installs them. |
| **pytest + `--doctest-modules`** | The suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A hand-written Earth radius, flattening, h, c or k_B | `geophysix.earth.WGS84`, `SPHERE`, `geophysix.constants.STANDARD` |
| Geodetic to Earth-centred coordinates or back | `geophysix.earth.geodetic_to_ecef`, `ecef_to_geodetic` |
| A solar zenith angle, a declination, an Earth–Sun distance, a Julian date | `radiomax.geometry.solar_angles`, `solar_zenith`, `solar_declination`, `earth_sun_distance`, `utc_day_seconds` |
| A view zenith from a satellite's position, `arccos(cos(vaa - saa))`, a phase or scattering angle | `radiomax.geometry.view_angles`, `relative_azimuth`, `phase_angle`, `scattering_angle` |
| `1 / cos(sza) + 1 / cos(vza)`, a Chapman or spherical air mass | `radiomax.geometry.air_mass_factor`, `shell_air_mass` |
| Scan angles to longitude and latitude, an off-Earth mask of a geostationary disk | `radiomax.geometry.geostationary_lonlat`, `geostationary_scan_angles`, `geostationary_on_earth` |
| A whiskbroom's scan angles, pixel growth or bowtie | `radiomax.geometry.scan_angles`, `scan_pixel_growth`, `bowtie_detector_positions` |
| The quadratic of a line of sight and the Earth, a parallax shift | `radiomax.geometry.earth_intersection`, `apparent_position`; `near_root` from `radiomax._src.geometry.intersection` inside the package |
| `angle * pi / 180` behind a `degrees` argument, an angle modulo 360°, a root or an `atan2` whose gradient is NaN at 0 | `radiomax._src.numerics.to_radians`, `wrap_turn`; `pipekit_array.arrays.safe_sqrt`, `safe_atan2` |
| `gain * dn + offset`, `pi * L * d**2 / (E0 * cos(sza))` or its inverse | `radiomax.radiometry.counts_to_radiance`, `radiance_to_counts`, `counts_to_reflectance`, `reflectance`, `radiance_from_reflectance` |
| A trapezoid sum over a spectral response, a band irradiance, `E * wl**2 / 1e7` | `radiomax.radiometry.band_average`, `band_irradiance`, `trapezoid_weights`, `per_nm_to_per_cm`, `per_cm_to_per_nm` |
| A response on another grid than its table, an interpolated response times a spectrum | `radiomax.radiometry.response_matrix` (exact, host), `compact_response` (narrow bands, kept sparse), `apply_response`, `apply_response_adjoint`, `response_coverage` |
| A Gaussian, box or triangular response, rows normalised to 1, a band centre or width | `radiomax.radiometry.gaussian_response`, `box_response`, `triangle_response`, `sampled_response_matrix`, `band_centre`, `equivalent_width` |
| Planck's law, a radiance per cm⁻¹ as one per µm or per GHz | `radiomax.thermal.planck_radiance`, `log_planck_radiance`, `to_per_um`, `from_per_um`, `to_per_ghz`, `from_per_ghz` |
| A brightness temperature from a spectral radiance | `radiomax.thermal.brightness_temperature` |
| `K2 / log(K1 / L + 1)`, or a reader's `fk1`, `fk2`, `bc1`, `bc2` | `radiomax.thermal.brightness_temperature_band` with `PlanckLinear` or `PlanckQuadratic` |
| A RossThick or LiSparse kernel, a kernel BRDF, an NBAR factor | `radiomax.retrievals.ross_thick`, `li_sparse_reciprocal` (and both `_from_cosines`), `brdf_reflectance`, `nadir_adjustment` |
| A split-window temperature or its design matrix | `radiomax.retrievals.split_window_sst`, `split_window_lst`, `split_window_features` |
| An OCx band ratio, or its published coefficients | `radiomax.retrievals.band_ratio_chlorophyll`, `OCX_R2022` (a new table is a new `BandRatioTable` with its source, read there, and a test that pins every number) |
| `(dn / lut) ** 2`, `beta0 * sin(incidence)`, `sigma0 / cos(incidence)` | `radiomax.sar.dn_to_backscatter`, `beta0_to_sigma0`, `sigma0_to_gamma0` and their inverses |
| An orbit between state vectors, a zero-Doppler solve, a slant range, a slant-to-ground polynomial, a SAR pixel's line and column | `radiomax.sar.orbit_state`, `zero_doppler_time`, `slant_range`, `ground_range`, `radar_coordinates` |
| A local incidence or projection angle, a DEM cell's area or normal, `area * cos(local_incidence)` | `radiomax.sar.local_angles`, `facet_area`, `gamma_area` |
| A slope-versus-incidence layover test, a running maximum along a range line for shadow, ISCE3's 1/2/3 bitmask | `radiomax.sar.active_layover`, `profile_masks`, `layover_shadow_mask` |
| An altimeter's dry, wet or ionospheric correction, an inverse barometer, `altitude - (range + corrections)` | `radiomax.altimetry.dry_troposphere_correction`, `wet_troposphere_correction`, `ionosphere_correction`, `dual_frequency_ionosphere_correction`, `inverse_barometer`, `sea_surface_height` |
| A formula's coefficients as a sequence, an array or a DataArray | `unpack_coefficients` from `radiomax._src.retrievals.coefficients` |
| A frozen record that must be a JAX pytree | `@register_record` from `pipekit_array.arrays` |
| `xp = np if isinstance(x, np.ndarray) else jnp`, or `x.astype(float)` on an input | `namespace_of`, `floating_inputs` from `pipekit_array.arrays` |
| A constant as an array of the input's dtype, on its device | `pipekit_array.arrays.like` |
| `isinstance(x, xr.DataArray)`, or a call to `xr.apply_ufunc` | `@elementwise` from `pipekit_array.kernels` and `is_dataarray` from `pipekit_array.arrays`; `radiomax._src.labelled.apply_along` for a function that consumes a named dimension |
| A new exception for a bad argument | `ValidationError` |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### 1. Public functions

These are the decisions of [#15](https://github.com/jejjohnson/radiomax/issues/15), where the measurements behind them are.

- **Arrays.** One implementation in functions of the Python array API standard. The namespace comes from the input: NumPy in gives NumPy out, JAX in gives JAX out, and the same for CuPy and any array-API library. JAX and xarray are never imported at module level. `xp, (x, y) = floating_inputs(x, y)` opens every function; a NumPy array joins the other library, and two other libraries in one call raise `BackendError`. Host values go to the arrays' device, and an array that already belongs to the library is never passed to `asarray`, which detaches a torch tensor in some versions.
- **xarray.** A DataArray in gives a DataArray out, through `xr.apply_ufunc`, with dimensions aligned by name; `@elementwise` does it, and takes every other carrier with a pipekit adapter too (`DimArray`, `GeoArray`). An unlabelled array with dimensions next to a DataArray raises `ValueError`. The result has no name and no attributes, and its coordinates keep theirs.
- **dtype.** float32 stays float32; integer arrays become the namespace's default float; constants enter in the input's dtype.
- **Units.** SI, with two named exceptions: angles are degrees by default (`degrees=False` for radians), never guessed from the magnitude, and spectral code uses wavenumber in cm⁻¹, in arguments named `wavenumber_cm`.
- **Arguments.** Longitude before latitude; an `Ellipsoid` or `Constants` record as a keyword with a default; nothing reads a global.
- **Records.** Parameters that belong together are frozen `dataclasses`, registered as JAX pytrees only when JAX is importable.
- **Time.** Two arrays: `day`, UTC midnights since 2000-01-01, and `seconds`, the UTC second of the day, fraction included.
- **Sun.** The Astronomical Almanac formulas for the solar position and the Earth–Sun distance.
- **Invalid pixels.** NaN through a double `where`, so that the gradient of the valid pixels stays finite. Nadir, the terminator and the limb return their limit.
- **Spectral responses.** radiomax builds the response matrix; an instrument model elsewhere applies it.
- **Pure.** Return a new array and never mutate the input.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Args:` (meaning, symbol and unit, no type), `Returns:`, `Raises:` and an executable `Examples:` block.

### 2. Exceptions

- Every error derives from `RadiomaxError`, which is a `ValueError`: `ValidationError` is a bad argument (its shape, a dimension name, its value). The one exception is the array backend, which is shared: pipekit's `BackendError` (a `TypeError` and a `ValueError`) for an array of an unknown library or of several in one call, and a plain `ValueError` for an input that is not real or an unlabelled array next to a DataArray. A new error goes into `exceptions.py`, is exported, and joins the list in `tests/test_exceptions.py`.

### The public API

- Private code lives in `src/radiomax/_src/<module>/`; the public modules re-export it. Export a public name from its module's `__all__`; both stay in plain `sorted()` order, which `tests/test_public_api.py` checks (ruff's `RUF022` is off: its isort-style order differs). `src/radiomax/__init__.py` exports `__version__` and the exceptions only.
- A new module declares a sorted `__all__`, joins `SUBMODULES` in `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: radiomax.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the public name (``[`RadiomaxError`](xref:api#radiomax.RadiomaxError)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules hold in every package built from this template:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply when the package uses JAX: logic under `pkg/_src/` with public modules that only re-export, jaxtyping with the shared dim vocabulary, einx instead of `axis=` / `.T` / `reshape` / `[:, None]`, lineax for solves, arrays in `eqx.Module`s with `__check_init__` and `eqx.error_if`, `key` keyword-only and last, no silent dtype casts, `get_config()` / `from_config()`, and the four tests per public forward function (closed-form oracle, hypothesis properties, gradient check, transform invariance).

radiomax computes through plain functions and frozen `dataclasses` where `python-style` uses `eqx.Module`, jaxtyping and einx, because NumPy in must give NumPy out and JAX stays optional. Reductions use the array API's `axis=` and `xp.matmul`. Errors derive from `RadiomaxError`, which is itself a `ValueError`, so `except ValueError` keeps working. Doctests print exact floats only when the value is exactly representable; otherwise they round.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; radiomax has no CLI. `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
