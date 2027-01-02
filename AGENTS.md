# Conductor Core Agent Guide

Treat these instructions as good defaults rather than hard rules. Explicit
developer instructions take precedence.

## Scope

This repository owns the reusable generation engine: public request/result
contracts, provider routing and adapters, model metadata, music models, MIDI
conversion, artifact storage, and optional playback helpers. Do not introduce
Gradio, Dash, or evaluation dependencies into Core.

Core converts provider-specific responses into provider-independent music
models and artifacts. Keep provider differences at the routing and adapter
boundary so the engine, storage, and consumers operate on stable shared
contracts.

## Consumers and severity

Core is consumed by other pre-release Conductor applications, scripts, and
notebooks with a small user base. Prefer sound architecture and correct logic
over preserving every early API shape. When practical, deprecate behavior for
one release before removing it in the next. Emit deprecations with
`FutureWarning`, not `DeprecationWarning`, so callers see them at runtime.

Import failures and corrupted or deleted generation history are severe.
Optional MP3 rendering failure is intentionally non-fatal when MIDI generation
succeeds.

## Glossary

| Term | Definition |
| --- | --- |
| **Core** | The reusable Python package, not a Conductor UI. |
| **Consumer** | An application, script, notebook, or service that imports Core. |
| **Provider** | An OpenAI, Anthropic, Google, Ollama, or OpenRouter integration. |
| **Loop** | Core's validated, provider-independent four-bar music representation. |
| **Generation workspace** | The persisted files belonging to one generation. |
| **Audio preview** | Optional MP3 output; MIDI remains the primary generated artifact. |

## Key paths

- `src/conductor_core/engine.py`: end-to-end synchronous generation.
- `src/conductor_core/config.py`: public configuration and result contracts.
- `src/conductor_core/paths.py`: default data and artifact directories.
- `src/conductor_core/provider_types.py`: `ProviderId` and provider message types.
- `src/conductor_core/routing.py`: provider selection and normalized results.
- `src/conductor_core/resources/model_list.json`: canonical provider metadata.
- `src/conductor_core/model_registry.py`: types, validation, and loading for
  that metadata.
- `src/conductor_core/providers/`: provider request and parsing behavior.
- `src/conductor_core/errors.py`: exceptions callers can catch.
- `src/conductor_core/models.py`: `Loop`, `Bar`, `Chord`, and `Note`. These are
  music models, not LLMs.
- `src/conductor_core/chords.py`: chord voicing, timing, and dynamics.
- `src/conductor_core/pitch.py`: note names and MIDI numbers. It imports nothing
  from Core, so any module can import it.
- `src/conductor_core/music.py`: scales, triads, durations, and prompt loading.
  It re-exports `pitch` and `model_registry` names for consumers.
- `src/conductor_core/midi.py`: loop/MIDI conversion.
- `src/conductor_core/storage.py`: filesystem artifacts and history.
- `src/conductor_core/variations.py`: variation batch results and usage.
- `src/conductor_core/playback.py`: optional MP3 rendering and SoundFonts.
- `tests/`: deterministic unit and package-boundary tests.
- `.agents/skills/add-model-support/`: model-support workflow.

## Working rules

Follow the setup and validation commands in
[`docs/development.md`](docs/development.md). While iterating, run the narrowest
relevant test module first. Before handing off a change, run the full documented
checks unless the task or environment prevents it; report anything skipped.

- Inspect existing provider and test patterns before editing.
- Keep provider services lazy and import-safe; never require a live service at import time.
- Prefer metadata-driven model capabilities over hard-coded model exceptions.
- When implementing support for a requested model with advertised reasoning
  efforts, run `scripts/generate_midi_efforts.py` once with audio enabled.
  This authorizes one paid generation per distinct effort for that model only.
  Present each playable render with its effort and estimated cost, plus the
  total. Follow the [model workflow](.agents/skills/add-model-support/SKILL.md)
  for limits and failures. Honor offline requests. All other live calls and
  broad evaluations require an explicit request.
- Treat FluidSynth and FFmpeg as optional external tools.
- Do not commit generated MIDI, audio, histories, build output, or credentials.
- Record user-visible changes in the changelog. For routine model additions
  and metadata updates, the registry and a short changelog entry are enough.
  Do not add per-model sections, lists, or examples to the README or guides.
  Edit an existing guide where a caller must do something differently or an
  existing statement or example would become inaccurate.

## Pull requests

- Never open a pull request unless the developer explicitly asks.
- Use a plain-language Conventional Commit title, such as
  `fix(validation): reject invalid loop timing`.
- State the problem in one or two sentences, then explain the fix.
- Rebase onto the latest `main` before opening a pull request.
- Carry release metadata in the pull request: bump `pyproject.toml` above the
  version on `main`, sync `uv.lock`, add a matching user-facing
  `## [x.y.z] - YYYY-MM-DD` section to `CHANGELOG.md`, and update Git install
  pins in `README.md` and `docs/`. Merging to `main` tags and publishes the release.
- Model support PRs (new models or metadata updates for an existing provider)
  are patch bumps, since they add no breaking changes.
- Skip release metadata only for `test`, `ci`, `docs`, `style`, or `chore`
  changes, or with the `skip-release` label. The `release-check` job validates
  these choices. See [`docs/development.md`](docs/development.md).
- List validation performed and anything skipped.
- Do not include generated artifacts, credentials, or unrelated cleanup.
