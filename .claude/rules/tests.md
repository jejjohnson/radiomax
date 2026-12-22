---
paths:
  - "tests/**"
  - "lean/**"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` is exactly the set of modules; every submodule declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `--doctest-modules` on `src/radiomax` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_exceptions.py` | The hierarchy: every error is a `RadiomaxError`, which is a `ValueError`; `BackendError` is pipekit's |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `tests/conftest.py` | `jax_enable_x64` is on whenever JAX is importable |
| `tests/test_harness.py` | The checks of `pipekit_array.testing` pass on a toy function, each reference in `tests/_oracles.py` agrees with a closed form, and the stored radtrax values are what their names say |
| `tests/test_devices.py` | Every public function returns on its input's device, never rebuilds an array of the library, and keeps torch's gradients; a new function joins `CALLS` |
| `tests/proofs/` (tier `proof`) | Lean proofs, by [noether](https://github.com/pmocz/noether), for every valid pixel: counts, radiance, reflectance, spectral densities, brightness temperature and SAR backscatter invert each other; Planck's law in its three forms and its growth with temperature; the altimeter's corrections have the right sign and give the height back; split-window and chlorophyll identities; band averages and the response adjoint on a few wavelengths; the azimuth's fold, the air masses' bounds, and that a ray ends on the ellipsoid |
| CI job "with torch 2.10" | The suite on torch, in a version whose `asarray` detaches |
| CI job "without JAX and xarray" | The base install imports and passes the tests with neither installed |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/radiomax` in the unit tier on CI and in `uv run poe test-cov` |
| `strict_markers = true` | Only the registered tier markers (`docs`, `slow`, `integration`, `validation`, `proof`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo), format, types on `src/radiomax` and `scripts` |

Each function adds its own four tests as `add-sensor-function` lays out: an oracle (`tests/_oracles.py`, `assert_matches_oracle`), a property, a gradient check (`assert_grad_matches_fd`) and a backend-parity test (`assert_backends_agree`, `assert_traces`). radtrax imports radiomax, so its values are stored in `tests/data/`, with the commit in the file name, by `make_radtrax_values.py`; add an array there rather than a test dependency.

### Test tiers

The markers are registered in `pyproject.toml` (`strict_markers = true`):

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency or an external tool, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.
- **`proof`:** a claim in `tests/proofs/`, proved in Lean. The folder's `conftest.py` sets the marker. See "Proofs" below.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Pull request that changes the source, `tests/proofs/`, `lean/` or the dependencies | the proofs whose statement changed (see "Proofs") |
| Pull request with the `ci:proof` label | every proof |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python; the proofs on one |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here. The "Environments" workflow (`environments.yml`) runs the unit tests again without JAX and xarray, and on torch 2.10.

### Proofs

A proof holds for every value of its arguments, where a test holds for the ones it tries. It treats numbers as exact, so it says nothing about rounding or underflow: keep the numerical test of the same property.

- An elementwise function acts on each pixel alone, so `claim` in `tests/proofs/_scalars.py` proves it on one pixel's numbers and the claim holds for any array. A function of a spectrum is proved on a few wavelengths, at the sizes that the claim's `shapes` give.
- Pass h, c and k as arguments, with a `Constants` record. The library folds log(2hc²) into a rounded number, so with the SI's values the inverse of Planck's law is off by 1e-16 and Lean refuses it.
- noether knows no `atan2`, `log1p`, `tan` or `arcsin`. `real_logaddexp` replaces the one `log1p` by its definition. Phase angles, the BRDF kernels and the geostationary grid are not proved for lack of `atan2`.
- Beside each group of claims, put one that is false and must fail (`false=True`). It passes whenever Lean cannot prove it, so check with numbers that it is false.
- On a pull request, CI compares each claim's Lean statement before and after the change, which needs no Lean, and proves only the claims that differ. `uv run poe test-proofs --since origin/main` does the same locally.
- `uv run poe test-proofs` needs [elan](https://lean-lang.org/install/) and about 12 GB; the first run downloads Lean's library in about 3 minutes.
- When Lean cannot finish a proof alone, noether writes a stub to `lean/Noether/Proofs/`: finish it there and commit it. The NaN guards of an invalid pixel stay in the statement, so many proofs here start by using the assumptions to remove them. The `stmt-hash` ties a proof to its statement: when the function changes, the proof fails as stale, so run the proofs again, copy the new statement and hash over, and repair it. Delete the stub of a claim that turned out false.

### Tests that assert on random draws

radiomax draws no random numbers. Its property tests use `hypothesis`; a failing example is pinned with an explicit `@example` so it keeps being run.

- **Incidental randomness** (any draw would do): seed it (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.
