# Changelog

All notable changes to Conductor Core are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
while its public API is still in initial development.

## [Unreleased]

## [0.30.3] - 2027-01-01

### Changed

- Move pitch helpers and model metadata out of `conductor_core.music` into
  their own modules. Existing imports from `conductor_core.music` keep working.

## [0.30.2] - 2026-12-31

### Changed

- List Anthropic models by announcement date, newest first.

## [0.30.1] - 2026-12-30

### Fixed

- Preserve existing audio when replacing generation metadata fails. Reject empty
  or duplicate generation IDs in batch history and report malformed copied
  history entries without stopping the scan.
- Failed direct renders now leave the shared MP3 on disk without publishing it.
  When retrying a direct save, pass `audio_render_succeeded=True` to publish
  a replacement preview. Metadata edits preserve temporarily missing previews
  and stop if the existing record cannot be read. Direct saves and staged audio
  commits for the same generation now run one at a time within a process.
- Protect input MIDI files from MP3 output collisions, skip invalid SoundFont
  directories, and drop edited notes with invalid durations instead of leaving
  notes playing. Message exports now accept mappings and preserve existing files
  if JSON serialization fails.
- Return saved variations with warnings if audio workers cannot start, and
  report failed progress when loading the variation prompt fails. The updated
  prompt handles diminished degrees and bass-first chords consistently.
- Negative Google token counts no longer reduce costs.
- Reject duplicate effort levels before starting paid examples. The variation
  command now exits with status 1 after printing a fully failed batch.

## [0.30.0] - 2026-12-29

### Fixed

- Google requests now raise `ProviderConnectionError` when the server closes the
  connection early, a proxy fails, a compressed reply is corrupted, or redirects
  never end, instead of a raw `httpx2` error.
- Claude requests now raise `ProviderConnectionError` when the connection drops
  mid-reply or a compressed reply is corrupted, and `ProviderTimeoutError` when
  the reply stalls, instead of raw `httpx` or `httpx2` errors.
- Google, OpenAI, and OpenRouter requests now raise `ProviderResponseError` when
  a reply is not readable JSON, instead of a raw `JSONDecodeError` or
  `UnicodeDecodeError`. Claude requests do the same when an event in the streamed
  reply is not readable JSON or is not a JSON object.
- OpenAI and OpenRouter requests now raise `ProviderResponseError` when a
  successful reply is a web page, is not a JSON object, or has no output, instead
  of a raw `AttributeError` or `TypeError`.

### Changed

- The `anthropic` and `providers` extras now require `anthropic>=2.17.0`, the
  first version that reports mid-reply connection failures as SDK errors.
  Projects that pin an older version must upgrade it.
- The `openai` and `providers` extras now require `openai>=3.12.0`, the first
  version that accepts a reply with no output. OpenRouter hosts can send one when
  they fail.
- With `anthropic` 2.19.0 or newer and no `request_timeout`, a Claude reply that
  sends nothing for 5 minutes times out. It was 10 minutes before.

## [0.29.1] - 2026-12-25

### Fixed

- On Windows, reading history while Core saves audio for the same generation no
  longer drops the new audio preview or hides the generation from that read when
  the clash is brief. Core now tries a locked `metadata.json` or batch manifest up
  to five times, waiting about 15 ms in total, before it reports the original
  `PermissionError`.
- On Windows, deleting a generation while one of its files is open no longer
  removes only some of its files. `delete_generation()` returns `False` and leaves
  the generation complete. If Core removes a generation from history but cannot
  delete its files, it returns `True`, logs a warning with their location, and
  tries again on the next delete.
- With `max_generations` set, parallel saves to the same folder no longer report
  `save_failed` for a loop that was saved. This happened when two saves removed
  the same old generation at once. Core now logs a warning instead.

## [0.29.0] - 2026-12-25

### Added

- `VariationFailure.code` separates `midi_failed` (converting the loop) from
  `save_failed` (writing its files), matching `GenerationFailure`.

### Changed

- When a provider returns fewer variations than requested, Core saves all of them
  and returns a `partial` batch. When it returns more, Core saves the first
  `requested_count` and returns a `complete` batch. Both have a `wrong_count`
  diagnostic. Core previously discarded every loop. Compare `received_count` with
  `requested_count` if you need an exact count from the provider.
- `VariationBatchResult.diagnostics` replaces `diagnostic`. It is a tuple with one
  entry per kind of problem: `wrong_count`, `midi_failed`, or `save_failed`. A
  `complete` batch can now have a diagnostic, so check `status` for failure.
  Code that reads the old name with `getattr(result, "diagnostic", None)` will
  silently get `None`.
- `VariationFailure` requires `code`, and `VariationDiagnostic.code` accepts only
  the three codes above.

## [0.28.1] - 2026-12-25

### Fixed

- Claude Sonnet 4.6, Opus 4.6, Opus 4.5, and Haiku 4.5 no longer receive a
  `temperature`, which Anthropic's API rejects when called through SDK 2.x.

### Changed

- Core now ignores `temperature` for every Claude model. The four models above
  use Anthropic's default of `1.0`, so results that relied on a lower value,
  including Core's default of `0.0`, will vary more between runs. Their
  metadata reports `temperature_supported: false` and no longer sets
  `thinking_fixed_temperature`.

## [0.28.0] - 2026-12-25

### Removed

- The `harmonic minor` and `melodic minor` scales. Requests that use them now
  raise `ValueError`; use `major` or `minor` (natural minor) instead. The
  packaged prompts described every minor key as natural minor, so these two
  scales sent the model conflicting instructions. Saved generations that used
  them still load.

## [0.27.1] - 2026-12-25

### Fixed

- Printing or logging `ProviderCredentials` or `EngineConfig` no longer shows API
  keys. `ollama_host` stays visible. `dataclasses.asdict()` and direct attribute
  access still return the keys.

## [0.27.0] - 2026-12-25

### Added

- `GenerationFailure` keeps the validated loop, provider messages, cost, and
  original error when a single loop cannot be saved. Its `code` separates
  `midi_failed` (converting the loop) from `save_failed` (writing its files).

### Changed

- `generate()` returns a `GenerationFailure` when it cannot convert or save a
  loop after the provider responds. It previously raised the error and lost the
  paid response. Check `result.status` before using `midi_path`,
  `generation_id`, or `metadata`. Provider errors are still raised.
- `GenerationResult` has a `status`, which is always `complete`.

## [0.26.0] - 2026-12-23

### Added

- Variation history now reports each song's original save outcome separately
  from whether its files are still available. Older Core versions may reject
  manifests containing save outcomes.

## [0.25.0] - 2026-12-22

### Added

- `VariationBatchResult.failures` lists each variation that could not be saved as
  a `VariationFailure` with its index, validated loop, and error message.

### Changed

- When a variation cannot be saved, `generate_variations()` keeps the saved ones,
  tries the rest, and returns a `partial` batch, or a `failed` one if none were
  saved. It previously stopped and raised the storage error. Check
  `result.status` before treating a batch as complete.
- If batch history cannot be saved, Core writes nothing and returns a `failed`
  batch with every loop, the provider messages, usage, and cost. It previously
  saved the variations and raised the error.
- Core logs and ignores exceptions raised by a progress callback, for single
  loops and variation batches. They previously stopped the request and could lose
  a paid result. Raising an `Exception` from a callback no longer stops a
  generation. Configure logging to see these errors.

### Fixed

- A failed variation save no longer loses the batch's provider messages, token
  usage, cost, and links between variations. Core saves them to batch history
  before the first variation.
- On Windows, saving to an existing folder that denies writes now fails right
  away. It previously retried for hours, so a generation or audio update hung.

## [0.24.2] - 2026-12-22

### Changed

- Updated the default variations prompt to clarify seventh chords, rolled
  chords, and how to vary a fixed progression without adding unwanted notes.

## [0.24.1] - 2026-12-21

### Added

- Claude Opus 5.6 (`claude-opus-5-6`) and Claude Sonnet 5.6
  (`claude-sonnet-5-6`) model support with five effort levels, 128K output
  tokens, and published pricing and rate limits. Thinking is always on for
  both, so `use_thinking=False` sends the lowest effort
  (`thinking_off: "lowest_effort"`). This differs from Claude Sonnet 5.5, which
  can turn thinking off.

### Changed

- Loop and variation requests to every Claude model use Anthropic's strict tool
  mode, so the API enforces the output structure. This fixes Claude Haiku 4.5
  loops that came back with missing bars. On Claude 5.5 and earlier, the first
  request can take up to about 10 seconds longer while Anthropic prepares the
  schema. It stays cached for 24 hours after its last use.
- Variation requests that let Claude choose whether to call a tool now tell it to
  return the variations through the tool instead of as text.
- When Claude cannot match the output structure
  (`schema_enforcement_failed`), Core raises `ProviderResponseError` with that
  reason.

## [0.24.0] - 2026-12-20

### Added

- Render or replace a saved MIDI preview with `LoopGenerationEngine.render_audio()`.
  It returns updated metadata or raises `AudioRenderingError` while preserving
  the previous preview.

### Changed

- With `render_audio=True`, Core saves MIDI and history before rendering.
  Variation batches save all items before rendering previews in parallel.
  Read the timestamped MP3 filename from `audio_path` even on the first render.

## [0.23.1] - 2026-12-20

### Changed

- The loop generation prompt now asks for rolled chords (`roll_up`,
  `roll_down`) or `bass_first` when the request describes them, and uses
  `block` otherwise.
- Chord qualities follow how the user wrote each chord: a written 7 gives a
  seventh quality, otherwise the key's triad quality. Sevenths on diminished
  degrees, such as `vii7` in a major key, stay `dim`.
- Loops leave `notes` empty unless the request asks for a melody, bass line,
  or arpeggio.
- The longer prompt now qualifies for Anthropic prompt caching, so Anthropic
  loop requests include a cache marker.

## [0.23.0] - 2026-12-20

### Changed

- The `openai` and `providers` extras now require `openai>=3`. Core is tested
  against the OpenAI 3.x SDK, which is what a fresh install resolves to; pin
  an earlier Core release if you still need OpenAI 2.x.

## [0.22.0] - 2026-12-19

### Added

- `GenerationMetadata.audio_status` distinguishes a saved MP3 that is
  `present` or `missing` from a generation with no saved audio (`not_rendered`).

### Changed

- History keeps the saved SoundFont filename when the MP3 is missing, so
  callers can reuse it when re-rendering.

### Fixed

- A successful audio re-render now cleans up temporary directories left by
  interrupted renders or failed rollbacks for the same generation.

## [0.21.1] - 2026-12-18

### Added

- Google Gemini Helium (`gemini-helium`) supports five thinking levels from
  `minimal` through `xhigh` and up to 65,536 output tokens per synchronous
  request. Turning thinking off selects `minimal`. Core omits temperature
  and accounts for implicit cache discounts and thinking tokens. Rate limits
  use Core's Google Tier 1 defaults. Check your project's quotas in AI Studio.

## [0.21.0] - 2026-12-18

### Added

- OpenRouter as a provider, with 17 models from Alibaba, DeepSeek, Moonshot,
  Z.ai, MiniMax, xAI, and NVIDIA. Pass `provider="OpenRouter"` with the
  OpenRouter model ID, such as `deepseek/deepseek-v4.1-flash-1214`, and supply
  the key with `ProviderCredentials.openrouter_api_key` or `OPENROUTER_API_KEY`.
- `max` reasoning effort for `claude-sonnet-4-6`.

### Changed

- Model metadata `rate_limits.RPM` can be `null`, as it is for OpenRouter
  models, which have no documented request limit.

## [0.20.0] - 2026-12-18

### Changed

- **Breaking change.** Pass `provider=` to `GenerationRequest`, `VariationGenerationRequest`,
  `generate_midi`, and `generate_variations`. Choose `OpenAI`, `Google`, `Anthropic`,
  or `Ollama`. Hosted model IDs must be registered under the selected provider.
  Only explicit Ollama requests check the configured Ollama host. Removed the
  `storage.get_provider_for_model` inference helper.

## [0.19.0] - 2026-12-16

### Added

- Added `conductor_core.music.spell_triads()`, which returns the labelled triad on
  each scale degree, such as `ii = E minor` in D major.

### Changed

- The message sent to the model now lists the key's triads with their Roman
  numerals, for loops and variations. Local models follow requests such as
  `ii-V-I` more reliably. They may play plain triads more often when asked for
  seventh chords.

## [0.18.1] - 2026-12-13

### Removed

- Removed `gemini-3.1-pro-preview`, `gemini-3-flash-preview`, and
  `gemini-2.5-flash-lite`. Core calls Google's `v1` API, which no longer
  serves the two preview models and rejects the system instruction Core sends
  to `gemini-2.5-flash-lite`, so every request to them failed.
  Use a current Gemini model instead.

## [0.18.0] - 2026-12-13

### Added

- Loops and variations can now mix individual notes with chords, including
  rolled chords, drop voicings, and velocity profiles.
  Existing notes-only loops still load.

### Changed

- **Behavior change.** Chords in `bar.chords` no longer need individual
  entries in `bar.notes`.
  If you read `bar.notes` to count, display or analyze all notes, switch to
  `loop.expanded_notes()` to include chord tones.
- Expansion and MIDI export group warnings by adjustment category. Dropped
  notes still get individual warnings with the bar, step and reason.
- New variation batches use the chord-aware `variation_gen_v2` prompt.
  Existing batch histories retain their original prompt labels.

## [0.17.1] - 2026-12-13

### Changed

- Gemini 3.8 Flash and Gemini 3.6 Flash costs now use Google's prices from
  2027-01-01: $1.50 input, $0.15 cached input, $1.00 per cache storage hour,
  and $7.50 output per million tokens.

### Fixed

- Claude Sonnet 4.6 now allows up to 128,000 output tokens, up from 64,000.

### Removed

- Removed models that their providers have shut down or are rerouting:
  `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `o4-mini`, `o3`, `o3-mini`, `o1`,
  `gpt-4.1-nano`, `claude-sonnet-4-5`, and `gemini-4-argon`. Google now routes
  `gemini-4-argon` requests to Gemini 4 Carbon and bills them at Carbon rates.
  Use a current model from the same provider instead.

## [0.17.0] - 2026-12-12

### Added

- Added `ProviderResponseError`, a `ProviderRequestError` subclass for a
  provider answer that Core cannot use. Its `operation` is `"response"`.

### Changed

- Model output that Core cannot use now raises `ProviderResponseError` for every
  provider. This covers missing output and music that fails validation, such as
  an unknown note name, with the validation error as the cause. These
  previously raised `ValueError` or pydantic's `ValidationError`, so catch
  `ProviderError` or `ProviderResponseError` instead.

### Fixed

- Unexpected Ollama failures during client setup and generation now raise a
  `ProviderError` subclass with the original exception as the cause. They
  previously escaped as raw `httpx`, JSON, or `ValueError` exceptions, so code
  that caught those for Ollama should catch `ProviderError` instead.
- An Ollama server that disconnects before finishing its reply now raises
  `ProviderConnectionError`, including during model discovery. Unreadable
  responses and malformed hosts raise `ProviderRequestError`.
- An invalid or expired Google API key now raises `ProviderAuthenticationError`
  instead of `ProviderRequestError`. Google reports these keys with status 400
  rather than 401.

## [0.16.3] - 2026-12-12

### Fixed

- With `max_generations` set, a successfully saved generation no longer raises
  when Core cannot list the artifact root or check an older generation folder.
  Core logs a warning, skips what it cannot read, and returns the new result.
- On Python 3.11 and 3.12, a `gen_*` link that points to itself no longer breaks
  loading history or makes a successfully saved generation raise.

## [0.16.2] - 2026-12-11

### Added

- Added OpenAI GPT-6.3 Astra for loop and variation generation.

## [0.16.1] - 2026-12-05

### Changed

- `import conductor_core` is about 2 seconds faster because provider SDKs now
  load on the first request to that provider.

### Removed

- Removed the `openai_api`, `gemini_api`, `claude_api`, and `ollama_api` module
  aliases from `conductor_core.routing`. Patch or import
  `conductor_core.providers.<provider>` directly instead.

## [0.16.0] - 2026-12-04

### Added

- Loop and variation requests now list the selected key's scale notes in the
  model message, for example `Scale notes: D, E, F#, G, A, B, C#` for D major.
  Keys that would need double sharps or flats are listed with single
  accidentals. Saved history still records only your description as the prompt.
- Added `conductor_core.music.spell_scale()` for one readable note name per
  scale degree.

### Fixed

- The note pitch schema now shows accidentals in its examples, so models are
  less likely to write `E` where a flat key needs `Eb`.

## [0.15.4] - 2026-12-03

### Changed

- Listed Claude Fable 5.2 first, followed by Opus 5.5, Sonnet 5.5, Haiku 5.5,
  Fable 5.1, and Fable 5.

### Fixed

- Updated standard API cost estimates for GPT-5.6 Sol and for Gemini 4 Carbon
  and Argon after Google's November 30 introductory pricing cutoff.

### Removed

- Removed `gemini-2.5-pro` and `gemini-2.5-flash` from Core's model list after
  Google retired both models. Use Google's redirect targets, `gemini-3.8-flash`
  and `gemini-3.5-flash-lite`, respectively, in generation requests.

## [0.15.3] - 2026-11-29

### Fixed

- OpenAI and Google generation now close their SDK clients after each loop or
  variation request, including when generation fails.

## [0.15.2] - 2026-11-28

### Fixed

- Ollama discovery lists only models that support chat completion.
  `get_model_list()` and `get_ollama_status()` leave out embedding-only models,
  such as `nomic-embed-text`, and other models whose Ollama capabilities lack
  `completion`, and selecting one raises `ValueError` like a missing model.
  `get_model_list()` now sends one `/api/show` request per installed model to
  check this. A model whose check fails, or a server too old to report
  capabilities, keeps the model listed.

## [0.15.1] - 2026-11-22

### Changed

- `generate_variations(render_audio=True)` renders variation audio in
  parallel, using up to 4 workers and no more than the machine's CPU count. On
  a 4-core machine an 8-variation batch spends about 0.5 s on audio instead of
  1.5 s. Each FluidSynth process loads its own SoundFont, so peak memory rises
  while renders overlap. Progress events, finalization, and retention still run
  in provider order on the calling thread.
- A variation batch now writes every MIDI file before finalizing any
  variation, so a MIDI conversion error leaves no finalized variations behind.
  That error now emits only the batch `started` and `failed` events, with no
  per-variation `persisting` event.
- Audio rendering gives up sooner on a stuck process. FluidSynth now times out
  after 3 s instead of 5 s, and FFmpeg after 2 s instead of 5 s, so one render
  waits at most 5 s instead of 10 s. Renders measured about 0.2 s with the
  packaged SoundFont and up to about 1 s for FluidSynth with a 1 GB SoundFont
  already in the disk cache. As before, a timeout keeps the MIDI and adds an
  audio warning.

## [0.15.0] - 2026-11-20

### Changed

- **Behavior change:** generation retention is unlimited by default.
  `FilesystemArtifactStore`, `EngineConfig`, `EngineConfig.from_defaults()`,
  and the module-level save helpers no longer prune history to the newest 20
  generations unless you pass `max_generations`. Pass `max_generations=20` to
  keep the previous behavior. The module-level `finalize_generation()` takes no
  limit, so callers who want a cap should use
  `FilesystemArtifactStore(..., max_generations=20)` instead.
  `storage.MAX_GENERATIONS` is now `None`.
- Each `GenerationAudioStage.commit()` saves audio under a new UTC timestamp
  name, such as `loop-20261120_153012_123456.mp3`, so apps that serve
  generation folders directly get a new URL for every re-render. Older audio
  files, including leftovers from earlier commits, are deleted only after the
  metadata update succeeds; a file that cannot be deleted is logged and retried
  on the next commit. A failed metadata update no longer touches the saved
  audio, and the `previous.mp3` backup is gone. When `AudioCommitRecoveryError`
  is raised, `rollback_error.filename` names the unreferenced new MP3, and
  `recovery_directory` holds only the unpromoted metadata. First renders still
  save `loop.mp3`.
- Metadata now decides which audio file a generation has. `audio_path: null`
  means no audio, even if a stray `loop.mp3` is on disk; Core no longer serves
  partial audio that a failed render could not delete.

### Fixed

- Loading a generation now follows the audio file named in its metadata instead
  of always looking for `loop.mp3`. A name Core does not write is logged and
  ignored, so the generation loads without audio.
- The README and Getting Started install commands now pin `v0.15.0` instead of
  the stale `v0.13.2`. Release checks now fail when an install pin does not
  match the new version.

## [0.14.3] - 2026-11-18

### Added

- Gemini 4 Neon (`gemini-4-neon`) with four thinking effort levels (`low`,
  `medium`, `high`, `xhigh`), omitted temperature, a 65,536-token output
  limit, and $3.00 input, $0.15 cached input, and $15.00 output per million
  tokens. Rate limits are 1,000 RPM, 2,000,000 TPM, and 1,000 RPD.
- Gemini 4 Carbon (`gemini-4-carbon`) with three thinking effort levels
  (`low`, `medium`, `high`), omitted temperature, a 65,536-token output limit,
  and introductory pricing of $2.00 input, $0.10 cached input, and $10.00
  output per million tokens through November 30, 2026. Rate limits are
  1,000 RPM, 2,000,000 TPM, and 1,000 RPD.

## [0.14.2] - 2026-11-17

### Added

- Added OpenAI GPT-6.2 Sol and GPT-6.2 Astra for loop and variation generation.
  Both expose reasoning effort from `low` through `max` and omit temperature
  from requests.
- Added a MIDI example that runs one generation per advertised reasoning
  effort concurrently and reports each result and its estimated cost.
- The single-loop and variation examples accept model and effort arguments.
  The variation example also accepts `--count`. All three examples accept
  `--render-audio true` or `--render-audio false`, defaulting to `false`.

## [0.14.1] - 2026-11-15

### Changed

- `metadata.json` now stores `midi_path`, `audio_path`, and `messages_path` as
  file names relative to the generation directory (`loop.mid`, `loop.mp3`,
  `messages.json`) instead of absolute local paths. This applies to
  `finalize_generation()` and staged audio commits, so records no longer contain
  the user's home directory or artifact root. `GenerationMetadata` objects
  returned by Core still carry absolute paths, and older records load unchanged;
  they are rewritten in the new form the next time Core writes them. Code that
  reads `metadata.json` directly must join these names to the generation
  directory.
- `finalize_generation()` and `GenerationAudioStage.commit()` now record
  `soundfont` by file name. Passing a full SoundFont path stores and returns only
  its file name, so the directory stays out of `metadata.json`.

## [0.14.0] - 2026-11-14

### Added

- Store-bound and module-level `stage_generation_audio()` contexts let consumers
  render separately and commit MP3 bytes with their SoundFont metadata. Caught
  metadata promotion errors restore previous audio; `AudioCommitRecoveryError`
  retains recovery artifacts when rollback also fails. Audio updates to the same
  generation cannot overlap within one process and raise
  `AudioUpdateInProgressError` when busy. Empty staged audio is rejected before
  promotion.

### Removed

- **Breaking:** `update_generation_audio()` is removed from
  `conductor_core.storage` and `FilesystemArtifactStore`. Render into
  `stage_generation_audio(gen_id).path` and call `commit(soundfont=...)` instead.
  A missing generation now raises `FileNotFoundError` instead of returning `None`.

### Fixed

- Temporary-file cleanup errors no longer mask a successful metadata write.

## [0.13.3] - 2026-11-14

### Changed

- Storage error logs for failed history lookups and deletes now include the
  traceback. Log levels and message text are unchanged.
- Core no longer logs provider request failures or audio rendering failures
  before raising them. The raised `ProviderError` or `AudioRenderingError`
  carries the same detail; log it in your application if you relied on the
  `Anthropic request failed`, `Google request failed`, `Ollama request failed`,
  `OpenAI request failed`, `Failed to convert MIDI to MP3`,
  `Audio playback not available`, or `No SoundFont file available` log lines.
- `ModelConfig` now types `max_thinking_budget` and `min_thinking_budget` as
  `int` and `thinking_off_type` as `str`; none of them accept `None`. The
  packaged metadata never used `None` for these fields.

## [0.13.2] - 2026-11-13

### Changed

- Single generations and variation batches now resolve their provider, reasoning
  effort, and Ollama capabilities through one shared routing step, so model
  lookup, effort validation, and `ollama_num_ctx` warnings stay identical across
  both. Provider requests are unchanged.
- Routing now passes `request_timeout` to every provider adapter, and `num_ctx`
  to Ollama adapters, even when they are `None`. Code that replaces adapter
  functions in tests must accept these keyword arguments.

### Fixed

- The README and Getting Started install commands now pin `v0.13.2` instead of
  the outdated `v0.8.3` tag.

## [0.13.1] - 2026-11-13

### Changed

- Single generations and variation batches now share one optional audio-rendering
  path, so SoundFont selection and non-fatal render warnings stay identical
  across both. No behavior change is expected.

## [0.13.0] - 2026-11-12

### Changed

- Require Python 3.11 or newer. Python 3.10 consumers must upgrade Python before
  updating Core.
- Require Google GenAI SDK `>=3.3.0,<4` for the Google integration and lock 3.3.0.
  Hydrogen's `xhigh` reasoning level is recognized without an unknown-level warning.
- Default the MIDI generation example to Gemini 4 Hydrogen with `low` reasoning.

### Fixed

- Use the Google SDK's `httpx2` transport for timeout and connection errors.
  Google-only installations no longer depend on another provider installing `httpx`.

### Added

- Google Gemini 4 Hydrogen model support with `low` through `xhigh` reasoning,
  65,536 output tokens per synchronous request, and standard token and implicit
  cache pricing. Custom temperature is omitted; turning thinking off selects `low`.
  Quotas use maintainer-selected Tier 1 defaults of 1,000 RPM, 2,000,000 TPM,
  and 1,000 RPD; confirm actual limits in the Google project's AI Studio.

## [0.12.11] - 2026-11-12

### Fixed

- `note_name_to_pitch_class()` now accepts the same spellings as
  `calculate_midi_number()`, including `x`, `𝄪`, `𝄫`, and surrounding
  whitespace.
- `scale()` now matches modes case-insensitively, so a validated
  `GenerationRequest(scale="Major")` can be passed to it directly.

## [0.12.10] - 2026-11-09

### Added

- Claude Fable 5.2 model support with always-on adaptive thinking, `low`
  through `max` effort, 128K output tokens, standard token and cache pricing,
  and Start-tier rate limits. Turning thinking off selects `low` effort.

### Changed

- Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.1, and Fable 5 now allow
  4,000 requests per minute, matching Anthropic's current Start-tier limits.

## [0.12.9] - 2026-10-30

### Fixed

- Ollama model listing, status checks, and generation now close the HTTP
  client they create, including when a request or response parse fails, so
  repeated calls no longer hold open connections until garbage collection.

### Changed

- The `ollama` and `providers` extras now require `ollama>=0.6.2`, the first
  SDK release with public client cleanup.

## [0.12.8] - 2026-10-30

### Fixed

- Ollama loop and variation generation now accept an installed model selected
  without its default tag, such as `tiny` for `tiny:latest`, instead of raising
  `Invalid Model Selected`. Explicit tags and namespaces still match exactly.

## [0.12.7] - 2026-10-26

### Added

- GPT-6.1 Sol and GPT-6.1 Terra model support with 128K output tokens,
  standard token and cache pricing, and Build-tier rate limits. Terra accepts
  six effort levels including `none`; Sol accepts `low` through `max`, so
  turning thinking off selects `low`.

## [0.12.6] - 2026-10-25

### Fixed

- Anthropic loop and variation generation now raises `ProviderConnectionError`
  when a stream ends before `message_stop`, even if usable music has arrived,
  instead of returning a successful result with potentially understated cost.

## [0.12.5] - 2026-10-20

### Changed

- Audio previews now use FFmpeg directly for 192 kbps MP3 encoding instead of
  pydub. FluidSynth and FFmpeg with MP3 encoding support must be on `PATH`.
- FluidSynth synthesis and FFmpeg encoding each time out after 5 seconds.

### Removed

- Removed the `playback` install extra. Select only the provider extras you need.

## [0.12.4] - 2026-10-15

### Fixed

- Saving variation history now raises `FileExistsError` when a batch ID already
  exists, including identical retries, preserving the original manifest and
  timestamp even when saves race.
- Published variation manifests remain readable before temporary-file cleanup
  and after interrupted cleanup. Manifests accept arbitrary hard links; generation
  metadata, MIDI, audio, and messages retain their hard-link restrictions.
- Variation manifest temporary-file cleanup failures now log warnings without
  turning a successful save into an error or hiding the original publication error.

## [0.12.3] - 2026-10-14

### Fixed

- Anthropic loop and variation generation now closes its internally created
  HTTP client after each request, including request and stream failures.
  Streaming responses continue to close immediately after parsing or failure.

## [0.12.2] - 2026-10-14

### Fixed

- MIDI import and audio rendering now reject format 2 files, whose tracks are
  independent patterns, instead of silently treating them as simultaneous tracks.
  Extract a pattern into a format 0 or 1 file before importing or rendering it.

## [0.12.1] - 2026-10-13

### Fixed

- SoundFont discovery now ignores directories whose names end in `.sf2`.
  Previously such a directory could be listed, chosen as the default
  SoundFont, and make `is_playback_available()` report success before audio
  rendering failed.

## [0.12.0] - 2026-10-13

### Added

- Gemini 4 Argon (`gemini-4-argon`) with three thinking effort levels,
  omitted temperature, a 32,768-token non-streaming limit, and introductory
  token pricing through November 30, 2026. Rate limits are 1,000 RPM,
  2,000,000 TPM, and unlimited RPD (represented as `null`). Long decode is
  not enabled.

### Fixed

- Claude Sonnet 5.5 cache-read cost now uses $0.10 per million tokens,
  matching Anthropic's October 7, 2026 reduction from $0.20.

### Removed

- Gemini 3.5 Flash and 3.7 Flash from model selection after Google's
  October 8, 2026 deprecation and automatic redirection. Select Gemini 3.6
  Flash or 3.8 Flash directly. Existing generation history remains readable.

## [0.11.2] - 2026-10-13

### Fixed

- Single-loop generation no longer fails when an OpenAI or Google response
  omits usage metadata. The valid loop is saved and the result reports
  `cost=None`, matching variation generation. Anthropic single loops without
  reported usage now also return `cost=None` instead of `0.0`.

## [0.11.1] - 2026-10-13

### Fixed

- Anthropic variation usage now counts cache reads and cache writes in
  `input_tokens` and `total_tokens`, matching OpenAI and Google. Previously a
  cached request reported only uncached input, so usage and cost described
  different token totals. Cost calculation is unchanged.

## [0.11.0] - 2026-10-12

### Fixed

- Each generation now protects its own artifacts during finalization retention,
  alongside any protected variation batch. Ordinary generation no longer deletes
  its new MIDI when prior history has later timestamps, such as after clock
  rollback. Remaining capacity retains prior history in timestamp order; later
  requests can still prune earlier results. Future-dated timestamps are not repaired.

### Changed

- **Breaking timestamp contract:** Core now returns timezone-aware UTC timestamps
  for generation metadata, including legacy records. New metadata and
  timestamp-based generation IDs use UTC. Stored timestamps without timezone
  information are interpreted as local time on the reading machine, then converted
  to UTC in memory. Reading history does not rewrite existing metadata files.

### Migration

Old history remains readable without a migration command. Sorting timestamps from
old and new returned records works because both are now aware UTC values. Callers
must use aware datetimes when comparing timestamps or calculating elapsed time.
For example, this calculation now raises
`TypeError: can't subtract offset-naive and offset-aware datetimes`:

```python
datetime.now() - generation.timestamp
```

Use UTC for the current time instead:

```python
from datetime import datetime, timezone

elapsed = datetime.now(timezone.utc) - generation.timestamp
```

Comparing a returned timestamp with a naive datetime can also raise
`TypeError: can't compare offset-naive and offset-aware datetimes`. When history
files were moved between timezones, Core cannot recover the original timezone of
timestamps stored without an offset. There is no compatibility setting to return
naive timestamps.

## [0.10.3] - 2026-10-12

### Fixed

- Direct Google, OpenAI, and Anthropic single-loop and variation calls now
  require a supported reasoning effort when thinking is enabled for a
  discrete-effort model. Omitted, empty, or unsupported values raise an
  informative `ValueError` before client initialization. This fixes Gemini's
  missing-budget-key variation error and replaces Google/OpenAI provider-default
  fallbacks and Anthropic's implicit `"low"` effort with explicit validation.
  Disabled thinking controls and budget-based models retain their behavior.

## [0.10.2] - 2026-10-12

### Fixed

- Anthropic loop and variation generation disable parallel tool calls, including
  when thinking is enabled. Streaming responses with multiple calls now raise a
  clear `ValueError` naming the tools and block indexes, rather than concatenating
  separate JSON documents. Unexpected tool names and misplaced tool JSON
  fragments are also rejected. Streams are closed on success and failure,
  including early rejection.

## [0.10.1] - 2026-10-12

### Fixed

- MIDI export now treats overlapping notes of the same pitch as single-channel
  retriggers, shortening earlier notes at the next start rather than emitting
  ambiguous note endings. Simultaneous notes keep the highest velocity, then the
  longest duration, and exact duplicates become one MIDI note. One summary warning
  counts shortened and consolidated notes. The original Loop and generated message
  history retain their original timings; MIDI import reflects the cleaned output.

## [0.10.0] - 2026-10-11

### Changed

- Ollama status helpers now raise listing failures directly. Broad discovery
  returns an `OllamaStatus` with `.host` and `.models`, a tuple of
  `OllamaModelInspection` records. Each record keeps `.name`, `.capabilities`,
  and `.error` together, preserving partial successes without separate error
  dictionaries. Exactly one of capabilities or error is present.
- `get_model_status()` returns one inspection record for an installed model,
  or `None` after a successful listing that lacks the model. Generation raises
  the selected model's inspection error before sending a request. Consumers must
  migrate from dictionary fields to record attributes and catch listing errors.
- `get_model_list()` now raises typed provider errors on SDK failures and
  `ImportError` when the optional SDK is missing, instead of returning `[]`.
  Unnamed entries are omitted, so its return type is `list[str]`.

### Fixed

- Ollama model listing accepts `request_timeout`. Set a finite timeout to avoid
  waiting indefinitely on an unresponsive host; the default `None` preserves
  unbounded network waits.

### Migration

Replace status dictionary fields with inspection record attributes. The top-level
`available`, `installed`, `error`, and `exception` fields and the separate
capability and error dictionaries are removed. Check each inspection's `.error`
before offering reasoning controls. Failed inspection records contain Python
exceptions and require conversion before JSON serialization.

Callers that treated an empty model list as an offline host must catch discovery
exceptions separately from a successful empty catalog.

## [0.9.1] - 2026-10-11

### Fixed

- Ollama listing and capability inspection failures now reach loop and variation
  generation callers as typed provider errors with their original causes, rather
  than silently disabling thinking controls or reporting an invalid selection.
- Ollama status results retain listing and installation facts after inspection
  failures. Consumers must handle `None` capabilities and can read the new
  `exception` field or broad discovery's per-model `model_errors`. The existing
  `error` field remains a display string. Missing optional thinking metadata
  retains boolean controls; failed metadata requests are reported as errors.

## [0.9.0] - 2026-10-10

### Fixed

- Variation history is now isolated under `<artifact_root>/variations/`, so
  neighboring artifact stores cannot read, overwrite, or delete one another's
  batch manifests. Existing manifests in the former sibling `variations/`
  directory require manual migration to their owning root. There is no legacy
  fallback or automatic migration; manifest JSON contents are unchanged.

## [0.8.4] - 2026-10-10

### Fixed

- Direct Ollama loop and variation calls now ignore the requested reasoning
  effort when `use_thinking=False`, sending `think=False` where supported or
  the model's lowest supported effort when reasoning cannot be disabled.

## [0.8.3] - 2026-10-09

Versions 0.6.1 through 0.8.2 were set in `pyproject.toml` during development
but never tagged or released. This release contains all of their changes.

### Added

- Claude Haiku 5.5 (`claude-haiku-5-5`) with adaptive thinking, five effort
  levels, disabled temperature controls, and standard token and cache pricing.
  Thinking can be turned off with `use_thinking=False`.
- A development-only Ty source baseline targeting Python 3.10, plus an installed
  wheel typing smoke check for generation, variations, callbacks, and storage.
  Core's public storage finalization and music/MIDI helper signatures now expose
  their argument and result types to consumers.
- `ProgressCallback` is exported from `conductor_core` for annotating progress
  callbacks. Callbacks may now return any value; Core ignores it.
- Claude Sonnet 5.5 (`claude-sonnet-5-5`) model metadata. With
  `use_thinking=False`, Core turns its thinking off (`thinking_off: "disabled"`).

### Changed

- Packaged model metadata is validated before exposing its typed fields, and
  direct OpenAI, Anthropic, and Ollama adapter calls reject unknown reasoning
  effort values before sending a request.
- `conductor_core.routing.generate_midi()` returns a frozen
  `LoopProviderResult` instead of a `(loop, messages, cost, provider)` tuple.
  Callers that unpacked the tuple must read `.loop`, `.messages`, `.cost`, and
  `.provider` instead.
- Generated provider messages are typed as `role`/`content` records with a
  `system`, `user`, or `assistant` role. `VariationBatchMetadata` now rejects
  messages that do not match this shape. Messages loaded from saved history
  are unchanged.
- `typing-extensions` is now a declared runtime dependency.
- Variation history lookup and listing now return structured results with
  machine-readable diagnostics for malformed manifests and missing or invalid
  generation artifacts. `list_variation_history()` returns all valid batches and
  every diagnostic in one read-only call, through both the top-level helper and
  `FilesystemArtifactStore`, and orders timestamp ties by batch ID. The `limit`
  argument and result fields `limit` and `omitted_diagnostic_count` are removed;
  callers must remove them. Consumers of the previous direct record and list
  return values must read `.record` and `.records` instead. New manifests record UTC
  timestamps; listings use file time for older offset-free manifests.

### Fixed

- Variation requests exceeding the artifact store's finite retention limit now
  raise `ValueError` before a provider call, preventing successful batches from
  immediately referring to generations deleted by retention.
- Allowed variation batches now protect their current artifacts during
  retention, even when prior history has later or tied timestamps. Remaining
  history still follows timestamp order, and later requests can prune the batch.
- Concurrent first-use generation requests can now initialize the same artifact
  root without failing after a completed provider response. Generation workspace
  allocation remains exclusive, and invalid roots or permission errors still fail.
- Claude generation with Anthropic SDK 1.x now sends supported temperatures
  through `extra_body`, including for models with thinking enabled. This also
  works with supported 0.x SDK versions.

## [0.6.0] - 2026-09-25

### Added

- Model metadata now includes `thinking_fixed_temperature`, the temperature
  Core sends when extended thinking is enabled regardless of the requested
  value. It is `1.0` for Claude Opus 4.6, Sonnet 4.6, and the Claude 4.5
  models, absent for OpenAI and Google models, and `null` in each Ollama
  `model_capabilities` entry.
- `ProviderContextLengthError`, a public `ProviderRequestError` subclass, is
  raised when an Ollama response stops because it filled the context window
  (`done_reason="length"`), instead of a misleading empty-content or JSON
  parsing error. It reports the model and token counts when known.
- `GenerationRequest` and `VariationGenerationRequest` accept an optional
  positive-integer `ollama_num_ctx`, sent to Ollama as `num_ctx`. When omitted,
  Core sends no context size and Ollama's own default applies. Cloud models
  ignore it with a warning.

- Thinking-capable models report `thinking_off`: `"disabled"` when
  `use_thinking=False` sends the provider's official no-reasoning setting, or
  `"lowest_effort"` when reasoning cannot be turned off and Core sends the
  lowest effort instead. Ollama `model_capabilities` entries derive it from the
  think values Ollama reports, and thinking-off requests send `think=false`
  whenever the model accepts it.

### Changed

- OpenAI reasoning models and Claude Opus 4.7 and later, Sonnet 5, and Fable
  models now report `temperature_supported: false`, and Core no longer sends
  `temperature` to them. Claude Opus 4.7, Opus 4.8, Opus 5, and Sonnet 5
  previously received a fixed `temperature` of `1.0`, their API default.
- Anthropic adaptive-thinking models (Claude Opus 4.6 through Opus 5, and
  Sonnet 4.6 and 5) no longer think when `use_thinking=False`. Core now sends
  `thinking: {"type": "disabled"}` without an effort level, forces the loop
  tool, and uses the requested temperature where the model accepts one.
  Previously these requests still enabled adaptive thinking at the lowest
  effort and fixed temperature at `1.0`.
- Ollama generation now inspects only the requested model instead of every
  installed model, cutting the status requests made before each generation
  from two per installed model to two in total. The new
  `providers.ollama.get_model_status()` performs that single-model lookup, and
  `get_model_list()` no longer inspects any model.

### Fixed

- Single-loop OpenAI and Ollama generations now save the generated loop to
  `messages.json` as JSON, like the other providers, instead of Python's text
  representation. Existing history files are unchanged.

## [0.5.6] - 2026-09-23

### Added

- Ollama status now includes a per-model `model_capabilities` mapping with
  thinking, effort levels reported by Ollama, and temperature support, while
  retaining the existing model-name list. Ollama loop and variation generation
  accept `use_thinking` and `effort` parameters and pass supported thinking
  settings to Ollama.

## [0.5.5] - 2026-09-22

### Added

- GPT-6 Sol and Luna model support with six reasoning effort levels, 128K
  output tokens, standard token and cache pricing, and Tier 1 rate limits.

- Claude Opus 5.5 model support with always-on adaptive thinking, five effort
  levels, 128K output tokens, and published pricing and rate limits. The Claude
  registry now starts with Opus 5.5, Fable 5.1, Fable 5, Opus 5, and Sonnet 5.

## [0.5.3] - 2026-09-20

### Added

- `LoopGenerationEngine.generate_variations()` and
  `VariationGenerationRequest` generate 2–8 ordered loops in one structured
  OpenAI, Anthropic, Google, or Ollama request, with exact-count results,
  correlated progress, batch-level usage and cost, and ordinary MIDI and
  optional audio artifacts.
- Versioned variation-history manifests preserve ordered generation references,
  shared provider messages, and batch metadata, with explicit list, get, delete,
  and clear APIs and missing-generation reporting.
- An editable `scripts/generate_variations.py` example supports manual provider,
  MIDI, audio, progress, and artifact testing.

## [0.5.2] - 2026-09-15

### Added

- Public variation results, batch metadata, structured diagnostics, strict
  2–8 count validation, and optional progress correlation fields. These contracts
  prepare for batch generation without changing existing single-loop generation.
- Packaged, versioned initial variation prompt owned by Core.
- Per-item variation warnings preserve non-fatal MIDI and audio messages without
  changing item validity or batch status.

### Fixed

- Trim rendered audio to the MIDI endpoint before MP3 encoding, excluding
  SoundFont release tails from loop previews.

## [0.5.1] - 2026-09-03

### Added

- GPT-6 Astra and Gemini 3.8 Flash model metadata, including current pricing,
  reasoning controls, output limits, and rate limits.

## [0.5.0] - 2026-09-03

Version 0.5.0 strengthens public request and result contracts, standardizes
generated loop data, and makes audio, history, model discovery, and provider
cost behavior more reliable. It also adds current models and typed packaging
metadata while removing the legacy Gemini-specific music-model representation.

### Added

- A public `AudioRenderingError` for actionable SoundFont discovery, synthesis,
  timeout, invalid WAV output, and encoding failures from lower-level audio
  rendering.
- Gemini 3.7 Flash and Claude Fable 5.1 model metadata, including their
  supported reasoning controls, output limits, pricing, and rate limits.
- Complete package-index metadata, including project links, supported Python
  versions, licensing, maintainership, and discovery keywords.
- A packaged `py.typed` marker advertising inline type information to consumer
  type checkers.

### Changed

- `GenerationResult.loop` and `GenerationResult.metadata` now expose their
  concrete `Loop` and `GenerationMetadata` types, with `GenerationMetadata`
  available from the top-level public API.
- `GenerationRequest` now validates every public field at construction: wrong
  Python types raise `TypeError`, accepted types with invalid values raise
  `ValueError`, and boolean fields no longer coerce truthy strings or integers.
- Request effort now defaults to `None`. Disabled thinking resolves directly to
  the selected model's lowest supported effort, while enabled thinking still
  requires a supported effort for models with discrete options.
- Request SoundFont overrides accept `os.PathLike` objects and normalize them
  only when audio is requested. Byte-valued or invalid path protocol results
  preserve generated MIDI and return an audio warning.
- `midi_to_mp3()` now returns the generated MP3 path and invokes FluidSynth
  directly with a bounded timeout. Rendered WAV output is validated before
  encoding, and temporary or partial artifacts are removed on failure.
- Google generation now requests and parses the canonical numeric `Loop`
  schema. `loop_to_midi()` and `midi_to_loop()` now accept and return only
  canonical numeric timing.
- `routing.generate_midi()` now always returns
  `(loop, messages, total_cost, provider)`. The private `_return_provider`
  switch and its conditional three- or four-element return shape were removed.
- Model metadata lookups return isolated copies, and Ollama discovery observes
  the currently resolved host on every request instead of using cached status.
- Current provider pricing replaces outdated registry values, including
  cache-write pricing and promotional pricing where applicable.
- Development linting uses Ruff 0.16 with expanded rule coverage and
  cross-platform line-ending detection.

### Removed

- The Gemini-specific `_G` models, string-timing conversion helpers, and
  `times_as_string` MIDI conversion arguments were removed. Use `Loop`, `Bar`,
  `Note`, `TimeInformation`, and canonical numeric timing values.
- The no-op `force_refresh` arguments were removed from Ollama model discovery.
- The retired Claude Opus 4.1 model was removed from the packaged registry.

### Fixed

- Optional audio-rendering failures preserve successful MIDI generation,
  return `audio_path=None`, and expose the rendering diagnostic through
  `GenerationResult.warnings`.
- MIDI import pairs note-on and note-off events by both channel and pitch, so
  an event from another channel cannot truncate a note.
- History loading rejects finalized records that are missing their required
  MIDI artifact while preserving valid neighboring records. Such finalized
  records still count toward retention, while active metadata-less workspaces
  do not.
- Gemini cost estimates include thinking tokens as billable output tokens.
- Anthropic streaming usage snapshots no longer double-count cumulative input,
  output, or cache-token totals, and cache writes are priced by their reported
  or fallback TTL.
- OpenAI cost calculation handles reported cache writes and guards missing or
  invalid output-token counts after otherwise successful generation.

### Upgrade notes

- Parse form, command-line, and environment-variable strings before
  constructing `GenerationRequest` objects. Wrong Python types now raise
  `TypeError`, while accepted types with invalid values raise `ValueError`.
- Callers enabling thinking for models with discrete effort choices must supply
  a supported effort. When thinking is disabled, Core selects the model's
  lowest supported effort.
- Accept the fourth `provider` value when unpacking
  `routing.generate_midi()`, and remove the private `_return_provider` keyword.
- Replace legacy `_G` music models with canonical `Loop`, `Bar`, `Note`, and
  numeric timing values, and remove `times_as_string` from MIDI helper calls.
- Remove `force_refresh` from calls to `get_ollama_status()` and
  `get_model_list()`.
- Catch `AudioRenderingError` when invoking `midi_to_mp3()` directly. Engine
  callers can continue treating audio as optional and inspect result warnings.
- Existing generation histories require no data migration. Records missing
  their canonical MIDI artifact are no longer returned by history APIs.
- Update Git references in dependent repositories from `v0.4.0` to `v0.5.0`
  after the release tag is available.

## [0.4.0] - 2026-08-02

Version 0.4.0 makes generation inputs, provider failures, model capabilities,
and MIDI export behavior more explicit. It also adopts a locked uv workflow for
reproducible development, testing, and package builds.

### Added

- Validation for generation keys, scales, and finite temperatures from 0.0
  through 2.0.
- MIDI export warnings are now included in `GenerationResult.warnings` for
  notes that are changed or dropped.
- A normalized `rate_limits` object with `RPM`, `TPM`, and `RPD` fields for
  every packaged cloud model, plus validation of packaged model metadata.
- Weekly compatibility testing against the newest supported dependencies on
  Python 3.10 through 3.14.

### Changed

- Note octave and velocity inputs must be integers that can produce valid MIDI
  note-on events; valid low enharmonic spellings remain supported.
- `loop_to_midi()` returns its export warnings while continuing to modify the
  supplied MIDI file in place.
- Anthropic always-on adaptive thinking behavior is selected from model
  metadata instead of a provider-side model-name list.
- Unsupported non-default thinking and effort options emit warnings, while
  invalid effort values for configurable models still fail before a provider
  call.
- Development, CI, dependency locking, and package builds now use uv; the
  project lockfile replaces the former CI-only known-good constraints file.
- Application branding assets were refreshed.

### Fixed

- OpenAI, Anthropic, and Google fail before SDK client construction when their
  API key is missing or blank, consistently raising
  `ProviderAuthenticationError`.
- Invalid or out-of-range notes are dropped during MIDI export instead of being
  encoded as zero-velocity events, and excessive velocities are clamped with a
  warning.
- Message JSON helpers accept paths with or without an existing `.json` suffix
  without appending the extension twice.
- Cloud-model rate limits use consistent field names and conservative baseline
  values instead of mixing incompatible provider-specific representations.

### Upgrade notes

- Review any `GenerationRequest` construction that can receive unvalidated
  user input. Invalid keys, scales, and temperatures now raise `ValueError`
  during request construction.
- Consumers that construct `Note` or `Note_G` directly must provide integer
  octave and velocity values. Velocity must be from 1 through 127, and the
  pitch and octave together must map to MIDI note 0 through 127.
- Code that calls `loop_to_midi()` may inspect its returned warning list;
  callers that previously ignored its `None` return value can continue to
  ignore the result.
- Catch `ProviderAuthenticationError` for missing or blank hosted-provider API
  keys as well as credentials rejected by a provider.
- Update Git references in dependent repositories from `v0.3.0` to `v0.4.0`
  after the release tag is available.

## [0.3.0] - 2026-07-26

Version 0.3.0 improves provider failure handling, request configuration,
generation-history fidelity, dependency testing, and model metadata. It also
completes the removal of the deprecated caller-supplied provider field.

### Added

- A public provider-error hierarchy for authentication, rate-limit, timeout,
  connection, and request failures across OpenAI, Anthropic, Google, and Ollama.
- Configurable provider request timeouts through `EngineConfig.request_timeout`.
- Persisted `use_thinking` and `effort` generation metadata, with optional
  fields so histories written by earlier Core versions remain readable.
- Claude Opus 5 and the current Gemini 3.5/3.6 Flash model family in the
  packaged model registry.
- A known-good dependency constraint set and CI coverage for Python 3.10
  through 3.13, minimal installs, built-wheel consumers, and Windows storage
  security.
- Bundled SoundFont provenance documentation and Conductor Core logo assets.

### Changed

- Runtime dependencies now use compatible version ranges; CI separately tests
  both a pinned known-good set and the latest compatible versions.
- The bundled FM Piano SoundFont filename no longer contains spaces.
- Model metadata no longer advertises retired Anthropic and Gemini models.
- Generation workspaces pin their resolved artifact root for their full
  lifecycle, while module-level storage helpers resolve defaults at call time.
- Provider adapters consistently pass configured timeouts and translate SDK
  failures into Core's provider-independent exceptions.

### Removed

- The deprecated `GenerationRequest.provider` field. Provider identity is
  derived from the selected model and the route actually used.

### Fixed

- Provider client-initialization `TypeError` exceptions are no longer mistaken
  for legacy initializer signatures.
- Ollama connection and HTTP failures are normalized with the other provider
  adapters.
- Generation storage is no longer redirected when relevant environment
  variables change after a workspace is created.
- The built wheel is now exercised from an isolated consumer process in CI.

### Security

- Windows CI now exercises storage confinement behavior, including escaping
  directory-symlink rejection.

### Upgrade notes

- Remove the `provider` argument from every `GenerationRequest`; select a
  supported `model` and let Core derive the provider.
- Update Git references in dependent repositories from `v0.2.0` to `v0.3.0`
  after the release tag is available.
- If a consumer references the bundled SoundFont by filename, update it to
  `FM-Piano1-20190916.sf2`. Consumers using Core's default do not need a change.
- Consumers may catch the new `ProviderError` subclasses instead of individual
  provider SDK exceptions.
- Existing generation histories require no migration.

## [0.2.0] - 2026-07-19

Version 0.2.0 hardens and extends the reusable Core library now that other
Conductor repositories install and depend on it directly. It focuses on safer
artifact persistence, more reliable provider routing, and stricter musical data
handling without adding application or evaluation dependencies to Core.

### Added

- Shared Conductor data-directory resolution through `CONDUCTOR_HOME` and
  Core-specific overrides through `CONDUCTOR_CORE_DATA_DIR`.
- Public helpers for resolving the Conductor home, Core data directory, and
  default artifact root.
- Configurable generation-history retention through `max_generations`, including
  unlimited retention with `None`.
- Cross-bar note durations of up to 64 sixteenth notes, with validation against
  the four-bar loop boundary.
- Consumer examples for generation, model inspection, MIDI round trips, and
  copied-history verification.
- Regression coverage for routing, MIDI conversion, storage boundaries, audio
  failures, public configuration, and example scripts.

### Changed

- The default generation-history location moved from a project-local
  `generations/` directory to `~/.conductor/core/generations/`.
- Provider identity is derived from the route actually used for the selected
  model instead of caller-supplied request metadata.
- Hosted model metadata is evaluated before Ollama discovery, avoiding an
  unnecessary local-service dependency for hosted routes.
- Model effort values are validated against packaged capability metadata.
- MIDI import and export use exact PPQ calculations and explicitly reject
  unsupported timing divisions instead of silently approximating them.
- Copied generation histories reconstruct artifact paths under their current
  store root rather than trusting paths persisted on another machine.

### Deprecated

- `GenerationRequest.provider` is ignored and retained temporarily for source
  compatibility. Consumers should select a supported model and allow Core to
  derive its provider.

### Fixed

- Sustained notes now survive MIDI conversion across bar boundaries and are
  clipped safely at the end of the four-bar loop.
- Enharmonic spellings such as C-flat and B-sharp now preserve octave
  boundaries correctly.
- Low-PPQ MIDI imports no longer divide by a rounded-down zero tick interval.
- Google responses tolerate missing usage-token counts, and Anthropic responses
  preserve unknown generation costs.
- Successful audio metadata records the resolved SoundFont, while skipped or
  failed updates preserve existing metadata appropriately.
- Failed MP3 renders no longer leave partial artifacts in generation history.

### Security

- Artifact operations validate generation IDs and confine workspaces to the
  configured store root.
- History loading rebinds persisted paths to validated local artifacts and
  rejects mismatched metadata, symbolic links, reparse points, and hard links.
- Metadata and copied audio files are replaced atomically to reduce partial
  writes and unsafe destination handling.

### Upgrade notes

- Existing project-local `generations/` directories are not moved automatically.
  Pass `artifact_root="generations"` to preserve that layout, or copy reviewed
  history into the new data directory explicitly.
- Remove `GenerationRequest.provider` from new integrations. Its value no longer
  influences routing.
- Check effort values against model metadata before submitting requests; invalid
  values now raise `ValueError`.
- Consumers that construct timing models directly should accept the expanded
  duration enums and the stricter four-bar boundary validation.
- Update Git references in dependent repositories from `v0.1.0` to `v0.2.0`
  after the release tag is available.

## [0.1.0] - 2026-07-11

Version 0.1.0 was primarily the transition point from LoopGPT into the broader
Conductor project suite. It established `conductor-core` as the installable,
UI-independent library for generation contracts, provider routing, music
models, MIDI conversion, artifact history, and optional playback helpers so the
other Conductor repositories could build on a shared engine.

### Added

- The initial `conductor-core` Python package and public generation API.
- Provider adapters and model metadata for OpenAI, Anthropic, Google, and
  Ollama.
- Validated four-bar music models and MIDI conversion utilities.
- Filesystem generation artifacts, history metadata, and optional audio
  rendering.
- Deterministic tests and package-boundary checks suitable for reuse outside the
  original LoopGPT application.

[Unreleased]: https://github.com/laceyp99/conductor-core/compare/v0.8.3...HEAD
[0.8.3]: https://github.com/laceyp99/conductor-core/compare/v0.6.0...v0.8.3
[0.6.0]: https://github.com/laceyp99/conductor-core/compare/v0.5.6...v0.6.0
[0.5.6]: https://github.com/laceyp99/conductor-core/compare/v0.5.5...v0.5.6
[0.5.5]: https://github.com/laceyp99/conductor-core/compare/v0.5.3...v0.5.5
[0.5.3]: https://github.com/laceyp99/conductor-core/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/laceyp99/conductor-core/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/laceyp99/conductor-core/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/laceyp99/conductor-core/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/laceyp99/conductor-core/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/laceyp99/conductor-core/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/laceyp99/conductor-core/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/laceyp99/conductor-core/tree/v0.1.0
