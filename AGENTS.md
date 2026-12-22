# AGENTS.md

Standing instructions for **every** coding agent working in this repository (Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth: `CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

radiomax is the GeoStack's library of observation geometry and radiometry: it converts and locates what a sensor saw. It is a GeoNumerics library, above geophysix, written once in the Python array API standard, so it runs on NumPy, JAX, CuPy and any other array-API library, and on xarray.

People build on a package like this, so **the package is a library of primitives**: new code composes what is here, and anything genuinely new lands where the next person will find and reuse it.

The public API is the set of public modules below; private code lives in `src/radiomax/_src/<module>/`. `src/radiomax/__init__.py` exports only `__version__` and the exceptions. [jejjohnson/geostack#300](https://github.com/jejjohnson/geostack/issues/300) is the backlog.

| Module | Owns | Status |
|---|---|---|
| `_typing.py` | The `ArrayLike` type alias | now |
| `exceptions.py` | `RadiomaxError` (a `ValueError`) and its subclass `ValidationError`; pipekit's `BackendError` | now |
| `geometry` | Sun and view angles, relative azimuth, phase and scattering angles, air masses, the Earth–Sun distance, the two time arrays, the ray–ellipsoid intersection, parallax, geostationary navigation, whiskbroom scan geometry | now |
| `radiometry` | Counts, radiance, reflectance, band averages, response matrices, spectral densities | now |
| `thermal` | Planck's law per wavenumber, its logarithm and its views per µm and per GHz, monochromatic brightness temperature, the band inverses sensors publish | now |
| `retrievals` | Empirical formulas with given coefficients: Ross–Li kernels, the kernel BRDF, split-window temperatures, ocean colour | now |
| `sar` | SAR calibration: backscatter from digital numbers, and σ⁰, β⁰ and γ⁰ from each other; range-Doppler geometry: the orbit between state vectors, the zero-Doppler time, slant and ground ranges, radar coordinates; the terrain's local angles and facet areas for terrain flattening; layover and shadow masks | now |
| `altimetry` | Altimeter range corrections with a closed form: dry and wet troposphere, ionosphere, inverse barometer, and the sea surface height | now |

### Boundaries

- **Layer rule.** radiomax imports geophysix and the array backend of `pipekit_array`, and nothing else from the GeoStack at runtime (pipekit is Core, below GeoNumerics; decided in jejjohnson/pipekit#244). It never imports the operators or carriers of pipekit, gridax, integrix, functax, geotoolz, georeader or any GeoModels library; radtrax, geoops, geoproducts and xrops import it. integrix and functax are reference libraries in the tests.
- **Three runtime dependencies**: `numpy>=2.0`, `geophysix` and `pipekit-array[numpy,compat]`, which brings pipekit-ops and `array-api-compat`. pipekit is pinned to one git tag until it is on PyPI (jejjohnson/pipekit#247). JAX and xarray are extras, and any other optional one goes behind an extra and an in-function import that names the extra when it is missing.
- **Ownership test.** Does it need a model of radiation moving through an atmospheric state? Then it is radtrax's. Is it geometry, a unit conversion, or an empirical formula with given coefficients, applied pixel by pixel? Then it belongs here. A constant or a fact about the Earth itself is geophysix's.
- **No files.** radiomax reads no files and downloads nothing: coefficients, spectra and responses arrive as arrays from the readers.

When other projects build on the package, list them here and keep their imports working through the change that moves them.

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | What it is built on, Reuse before you write, The contracts, House style: Python |
| `src/**`, `scripts/**`, `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/maths.md`](.claude/rules/maths.md) | Maths notation |
| `tests/**`, `lean/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Proofs, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Prose and diagrams, Documentation |

## Reuse before you write

Before writing a helper, a constant, a conversion or a formula, find out whether it exists:

1. **Search the capability index.** [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every public name once, at its public home, grouped by the module that defines it, with a one-line summary. It is generated (`uv run poe capabilities`) and checked by `tests/test_capabilities.py`, so it is current.
2. **Search the private helpers** in the table of `.claude/rules/code.md`: several invariants live in exactly one place each.
3. **If it is missing, add it to the module that owns the concept**, at the lowest layer every caller can reach, not inline in the one caller you have today; a helper two modules need goes into `utils.py`.
4. **One object, one name.** A name means one thing across the package and its submodules (`tests/test_capabilities.py`); a deliberate exception is listed with its reason in `ALLOWED_SHARED_NAMES` in `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`, `ls` and other non-Python commands need no `uv run`.

```bash
uv run poe                  # list every task (they live in [tool.poe.tasks] in pyproject.toml)
uv run poe install          # uv sync --all-groups + pre-commit hooks
uv run poe test             # the unit tier: unmarked tests and doctests, no coverage
uv run poe test-docs        # the tests that read a README, a page or a notebook
uv run poe test-extended    # the slow and integration tests (CI runs them after the merge)
uv run poe test-all         # every tier but the proofs
uv run poe test-proofs      # the Lean proofs in tests/proofs (needs elan)
uv run poe test-cov         # every test but the proofs, with coverage and the 90 % gate
uv run poe lint             # ruff check .   (entire repo)
uv run poe format           # ruff format . && ruff check --fix .
uv run poe typecheck        # ty check src/radiomax scripts (what CI runs)
uv run poe check            # lint + format-check + typecheck + test-cov (everything CI checks)
uv run poe capabilities     # regenerate docs/api/capabilities.md
uv run poe docs             # build both docs halves into public/ and check every link
uv run poe docs-check       # strict validation of both halves, no themed render
uv run poe docs-api         # Zensical API reference only (zensical build --strict)
uv run poe docs-serve       # build, then serve public/ at :8000
uv run poe precommit        # every pre-commit hook on every file
uv run poe build            # wheel + sdist into dist/
```

Extra arguments after a task name are passed to its command (`uv run poe test tests/test_exceptions.py -k base`).

`addopts` turns coverage on, and a partial run never reaches the 90 % gate, so pass `--no-cov` when running part of the suite:

```bash
uv run pytest --no-cov tests/test_exceptions.py -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures (doctests included).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`. Never lint a subdirectory: `ruff check src/radiomax/` misses errors CI catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/radiomax scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`: `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push to main", "merge to main"). Work on a feature branch and commit locally; never run `git push` unless asked. "Merge the branch" means push the feature branch, not merge into `main`. Confirm before any action that affects a shared branch.
- Commit messages and PR titles follow [Conventional Commits](https://www.conventionalcommits.org/) with a lowercase subject (`feat(geometry): add …`); CI validates PR titles (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- **No AI attribution.** No `Co-Authored-By:` trailer for an AI on any commit and no "Generated with …" line in a PR description, unless the maintainer asks for one; keep human co-authors' trailers. The one standing request is the PR template's short "Who did the work" section, which names the model and harness when an agent did the work and is deleted otherwise.
- **PR descriptions are for a human who did not watch the work:** why first, a small before/after table, what stays the same, one or two bullets on how it was tested. Label behaviour as "Today (bug): …" and "After this PR: …". Link review comments rather than naming reviewers.
- Write one `Closes #N` line per issue.
- Releases are cut by release-please (`release-please-config.json`): it bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent called for a small follow-up tends to write a fresh description scoped to its own work and silently discard the rest: read the existing description first and only append checklist items or update their status. Change the title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Fix it in code and push the fix first; do not post a reply. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed); track work in GitHub issues. Draft a whole wave of issues from `docs/templates/wave-backlog.md` (see `docs/contributing.md`).
