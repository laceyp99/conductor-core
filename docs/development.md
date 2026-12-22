# Development

## Set up the environment

Core requires Python 3.11 or newer.

Core uses [uv](https://docs.astral.sh/uv/) 0.11.16 or newer. 

From the repository
root, install Core, development tools, and all optional provider dependencies:

```powershell
uv sync --all-extras
```

You do not need to activate the environment. Use `uv sync` if you need only the
base package and development tools.

Documentation tools are opt-in through the `docs` dependency group. They are not
installed by the default sync or by `--all-extras`.

For a local runtime with only the Ollama Python integration, use:

```powershell
uv sync --locked --no-dev --extra ollama
```

This syncs the checkout's `.venv` to Core and the Ollama Python SDK, including
their dependencies. `--no-dev` excludes development tools; `--extra ollama`
selects the Ollama integration. Sync removes packages outside that selection.
Use the same flags with `uv run --locked` to keep this runtime-only environment,
or omit `--no-dev` to include development tools.

## Validate changes

Run the narrowest relevant test module while iterating. Before handing off a
change, run the complete project checks:

```powershell
uv run --locked --all-extras ruff format --check .
uv run --locked --all-extras ruff check .
uv run --locked --all-extras ty check
uv run --locked --all-extras pytest -q
uv build --clear
uv run --locked --all-extras python scripts/check_wheel_typing.py
```

The test suite is deterministic. It does not make live provider calls or
require FluidSynth or FFmpeg. Pytest treats warnings as errors and rejects
unknown markers and configuration keys.

The CI minimal-install job runs the whole suite without provider SDKs.
Use `pytest.importorskip(...)` at module scope when every case needs the same
SDK. For tests parameterized across providers, check the selected provider's
SDK in the case or its helper so installed providers and metadata-only tests run.

Ty is a development-only dependency, with its exact version resolved in `uv.lock`.
The [Ty configuration](https://docs.astral.sh/ty/reference/configuration/) targets
Python 3.11 and checks `src/`, `scripts/`, `.github/scripts/`, and `tests/`.
Errors and warnings both fail the command. Do not use blanket or file-wide
suppressions. An unavoidable suppression
must name its specific rule and include a comment explaining why it is safe.

The consumer command checks the wheel in `dist/` that matches the current project
version; pass a wheel path to check a different build. It creates a temporary
bare-wheel installation outside the checkout and checks `tests/typing/consumer.py` with the locked Ty executable.
It verifies existing and variation APIs, named routing results, progress callbacks,
artifact storage, and the packaged `py.typed` marker, and confirms that an invalid
request is rejected by the checker. It does not call a provider or render audio.
The CI quality/build job runs both the repository Ty check and the installed-wheel
typing check on pull requests and pushes to `main`.

When intentionally updating dependencies, run `uv lock --upgrade`, review the
lockfile diff, and rerun the checks. Never edit `uv.lock` by hand.

## Test coverage

The required Linux Python 3.12 quality job measures the installed
`conductor_core` package with all extras. To reproduce the check, run

```bash
uv run --locked --all-extras --python 3.12 pytest -q --cov=conductor_core --cov-branch --cov-report=term-missing --cov-precision=2 --cov-fail-under=91
```

The job summary shows line, branch, and combined coverage. Only the combined
percentage has a minimum. The 91% floor leaves about three percentage points
below the audited baseline and stays fixed until reviewed. Use the per-module
report to investigate missed paths. Keep direct tests for import failures,
failed writes, and unsafe deletion even when the overall check passes.

Exercise provider contracts offline with SDK objects where their shape matters.
Use lightweight fakes for unrelated behavior. When consolidating cases, check
which failures each case catches and review any coverage lost.

## Quality review checklist

Before merging, review the pull request diff, including `pyproject.toml`,
`.github/workflows/`, and any changed tests or check scripts. Get explicit
maintainer approval for changes that relax a quality requirement, even when
CI passes.

- **Thresholds**. Has a minimum requirement been lowered? Check the reason
  and the before-and-after measurements.
- **Exclusions**. Did any files or branches drop out of testing, type checking,
  or coverage measurement? Every new coverage exclusion needs a documented
  reason and explicit maintainer approval.
- **Suppressions**. Does each new ignore target a specific rule and explain
  why it is safe? Check for blanket skips and file-wide ignores.
- **Tests**. When an assertion was weakened or a test removed, verify that
  the remaining tests still catch the relevant failure. Pay particular
  attention to corruption or deletion of saved generations.
- **CI**. Can a required check now be skipped or fail without failing the
  job? Review changes to triggers, conditions, and commands.

## Release metadata

Every pull request must carry its own release metadata. The required
`release-check` CI job fails a pull request unless it:

- declares a valid Semantic Versioning version in `pyproject.toml`,
- sets that version higher than the version on the base branch,
- adds a non-empty `## [x.y.z] - YYYY-MM-DD` section to `CHANGELOG.md`
  matching the new version, and
- pins every `conductor-core.git@vX.Y.Z` install command in `README.md` and
  `docs/` to the new version. The check lists each stale pin by file and line.

The selected section must use a real calendar date in `YYYY-MM-DD` format.
Both the PR check and release publication reject missing or invalid dates.

The version bump is your choice: use `patch` for backward-compatible fixes,
`minor` for new backward-compatible features, and `major` for breaking changes.
Keep changelog entries user-facing; omit them for test-only, CI, or formatting
changes. A `refactor` pull request always cuts a release, because refactors
here often change public types; describe what consumers may notice, even when
that is only consistency between code paths.

Skip `release-check` when a pull request does not affect releases by adding the
`skip-release` label or by using a Conventional Commit title whose type is
`test`, `ci`, `docs`, `style`, or `chore`. The check only validates; it never
edits your branch.

## Publishing releases

Merging to `main` publishes the release. The `Release` workflow reads the
version from `pyproject.toml`; if no `vX.Y.Z` tag exists yet, it creates the
tag and a GitHub release whose notes are that version's changelog section.
Merges that keep the same version, such as skipped `docs` or `chore` changes,
publish nothing. Consumers can pin the new tag right after the workflow runs.

Release runs execute one at a time, with up to 100 pending runs queued so newer
pushes do not replace waiting releases. HTML comments and subheadings do not
count as user-facing changelog entries.

## Preview the documentation

Install the opt-in documentation group, then serve the site locally:

```powershell
uv sync --locked --group docs
uv run --locked --group docs mkdocs serve
```

Build the static documentation and fail on warnings with:

```powershell
uv run --locked --group docs mkdocs build --strict
```

## Examples

Run these examples from the repository root. Each makes real provider calls
and can incur charges.

- [`generate_midi.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/generate_midi.py)
  generates a single loop.
- [`generate_midi_efforts.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/generate_midi_efforts.py)
  runs one generation per advertised effort concurrently for the same prompt.
- [`generate_variations.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/generate_variations.py)
  requests 2–8 loop alternatives in a single provider call.

All three default to Google's `gemini-4-hydrogen`. To change providers, pass
the model ID and `--provider` together, for example
`uv run python scripts/generate_midi.py gpt-6-sol --provider OpenAI`.
The single-loop and variation scripts
default to `low` effort. Use `--render-audio true` to add MP3 output when
FluidSynth and FFmpeg are available on `PATH`.

Offline utilities:

- [`scripts/inspect_models.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/inspect_models.py): model and
  capability inspection without a provider call.
- [`scripts/midi_loop_roundtrip.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/midi_loop_roundtrip.py): offline
  MIDI conversion.

Release history, compatibility notes, and migration guidance live in the
[changelog](https://github.com/laceyp99/conductor-core/blob/main/CHANGELOG.md).
Maintainer release guidance lives in
[`RELEASE_TEMPLATE.md`](https://github.com/laceyp99/conductor-core/blob/main/.github/RELEASE_TEMPLATE.md).
