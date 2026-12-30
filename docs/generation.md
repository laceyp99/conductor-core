# Generation guide

## Generation flow

Provider-specific behavior stays at the routing and adapter boundary. The rest
of Core works with shared music models and result contracts.

```mermaid
flowchart LR
    request[GenerationRequest] --> engine[LoopGenerationEngine]
    engine --> routing[Provider and model routing]
    routing --> provider[Provider adapter]
    provider --> validation[Validated loop model]
    validation --> midi[MIDI conversion]
    midi --> storage[Artifact storage]
    storage --> result[GenerationResult]
    midi -. failure .-> unsaved[GenerationFailure]
    storage -. failure .-> unsaved
    storage -. render_audio .-> audio[Optional MP3 rendering]
    audio --> result
    audio -. failure .-> warning[Non-fatal warning]
    warning --> result
```

## Request options

| Field | Purpose |
| --- | --- |
| `key` | Supported note name used as the loop's root key, including accepted enharmonic spellings such as `C#` or `Eb`. | 
| `scale` | Supported scale name, matched case-insensitively against `Major` and `minor` scales. |
| `description`	| Nonblank natural-language description of the requested loop. |
| `provider` | Required keyword argument. Use `"OpenAI"`, `"Anthropic"`, `"Google"`, or `"Ollama"`. |
| `model` | Model ID registered under the selected hosted provider or installed on the selected Ollama server. |
| `bars` | Loop length: `4` (default), `8`, or `16`. Keyword-only. See [Loop length](#loop-length). |
| `temperature` | Finite integer or float from `0.0` through `2.0`; booleans are rejected. |
| `use_thinking` | Strict boolean reasoning control; `False` selects the model's lowest supported setting. |
| `effort` | Reasoning effort string or `None`, passed through when `use_thinking=True`. |
| `prompt_override` | Nonblank prompt for this request, or `None`. |
| `render_audio` | Strict boolean requesting an MP3 preview after MIDI generation. |
| `soundfont_path` | SoundFont name or path, or `None`. |
| `ollama_num_ctx` | Positive integer context window size sent to Ollama as `num_ctx`, or `None` to keep Ollama's server or model default. Ignored, with a warning, for cloud models. Also available on `VariationGenerationRequest`. |

Core sends the model a message built from `key`, `scale`, and `description`,
with the scale's notes and triads listed for reference:

```text
Key: D major
Scale notes: D, E, F#, G, A, B, C#
Chords: I = D major, ii = E minor, iii = F# minor, IV = G major, V = A major, vi = B minor, vii = C# dim

lofi chords with a lazy melody.
```

Each scale degree gets its own letter. Keys that would need double sharps or
flats, such as `D#` major, are listed with single accidentals instead:
sharps for sharp roots and flats for flat roots.

The `Chords` line gives the triad on each scale degree so the model can look up
Roman numerals in `description`. Uppercase numerals are major;
lowercase numerals are minor or diminished. Chord roots use the same spelling as
the scale notes.

Saved history keeps only the original `description` as the prompt.

### Loop length

Set `bars` to `4`, `8`, or `16`. Other integers raise `ValueError` and other types
raise `TypeError` before any provider call. Applications can check a value first
with `validate_loop_bars()`.

```python
request = GenerationRequest(
    key="C",
    scale="major",
    description="warm neo-soul electric piano",
    provider="OpenAI",
    model="gpt-6-sol",
    bars=8,
)
```

`bars` decides the length, even if `description` names a different one. For 8 and
16 bars, the packaged system prompt states the length and asks the model to develop
the music instead of copying earlier bars. To get repetition, ask for it in
`description`. Longer loops cost more and take longer.

The result's `loop.bars` holds every bar in order and `loop.bar_count` gives the
length, so the same code can read all three. To load saved loop JSON, use the
matching class from `conductor_core.models.LOOP_TYPES`; loading a longer loop with
`Loop` drops the bars after the fourth, or fails if a note sustains past it. A
single note or chord lasts at most four bars at every length.

[Variations](variations.md) accept the same `bars` values.

### Input Validation
Both `GenerationRequest` and `VariationGenerationRequest` validate the provider
and check hosted model IDs against that provider's catalog at construction.
The routing functions `generate_midi()` and `generate_variations()` also require
the `provider=` keyword. Only `provider="Ollama"` triggers local model discovery,
which happens during generation.
Wrong Python types raise `TypeError`; accepted types with invalid values raise
`ValueError`. Integrations receiving strings from forms, command lines, or
environment variables must parse booleans and numbers first.

Model-specific effort choices and SoundFont filesystem
checks happen later during routing and audio processing. Inspect capabilities
with `conductor_core.music.get_model_info()` or
[`scripts/inspect_models.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/inspect_models.py)
rather than assuming
all models accept temperature or the same reasoning settings.

## Chords and notes

Each bar in a loop or variation has two lists. Put harmony that shares a
release in `chords` and independent parts such as melody, bass, or arpeggios
in `notes`. Use an empty list for an unused part. Older bars that omit
`chords` load with an empty chord list.

Core keeps generated chord tones out of `bar.notes`. If you read `bar.notes`
to count, display or analyze all notes, switch to `loop.expanded_notes()`
to include chord tones.

For example, this C major seventh chord rolls upward one sixteenth at a
time. All four voices stop together halfway through the bar.

```python
from conductor_core.chords import ChordQuality
from conductor_core.models import Bar, Chord, TimeInformation

chord = Chord(
    root="C",
    octave=4,
    quality=ChordQuality.MAJOR_SEVENTH,
    voicing="closed",
    performance="roll_up",
    spacing=1,
    velocity=88,
    velocity_profile="top_heavy",
    time=TimeInformation(start_beat=1, duration=8),
)
bar = Bar(num=1, notes=[], chords=[chord])
notes = bar.expanded_notes()
```

| Voice | Start (sixteenths) | Duration (sixteenths) | Velocity |
| --- | ---: | ---: | ---: |
| C4 | 1 | 8 | 76 |
| E4 | 2 | 7 | 84 |
| G4 | 3 | 6 | 92 |
| B4 | 4 | 5 | 100 |

Use `chord.expand()` for one chord or `bar.expanded_notes()` for both lists
when all attacks start in the bar. For rolls that cross a bar line, use
`loop.expanded_notes()`. It returns `(bar_number, note)` pairs in start order,
with each start relative to its actual bar (1 through 4). MIDI export then
applies the [same-pitch overlap rules](artifacts-and-audio.md#direct-midi-utilities).

Expansion groups adjustments by category within each call. For instance,
three rolls that need tighter spacing produce one warning with the three
locations. Use `loop.expanded_notes(on_warning=messages.append)` with a list
named `messages` to collect these strings instead of emitting Python warnings.

### Chord settings

- **Pitch.** Supply a `root` such as `"Eb"` and an `octave` from -2 to 9.
  Choose a `quality` of `"5"`, `"major"`, `"minor"`, `"dim"`, `"aug"`,
  `"sus2"`, `"sus4"`, `"maj7"`, `"min7"`, `"7"`, `"maj9"`, or `"min9"`.
  Ninth chords keep the ninth 14 semitones above the root in root position.
- **Voicing.** `closed` starts in root position. `drop_2` lowers the
  second voice from the top by an octave and needs at least three voices.
  `drop_3` lowers the third and `drop_2_4` lowers the second and fourth.
  Both need four or more voices. Core warns and uses `closed` if there are
  too few voices. If pitches fall outside MIDI range 0 to 127, Core warns
  and shifts the whole chord by the fewest octaves needed to fit.
- **Performance.** `block` starts all voices together and ignores `spacing`.
  `roll_up` and `roll_down` play voices in pitch order. `bass_first` plays
  the lowest voice, then the others together. Set `spacing` to 1 through 4
  sixteenths between starts. If the attacks cannot fit before the shared
  release, Core warns and reduces spacing to the largest value that fits,
  falling back to `block` if necessary. Notes and chords must end by bar 4's
  final boundary.
- **Dynamics.** `velocity_profile` applies by pitch after voicing, even on
  a downward roll. `uniform` uses the base `velocity` for every voice.
  `top_heavy` spreads offsets from -12 to +12 from low to high, and
  `bottom_heavy` reverses them. `outer_accent` adds 12 to the lowest and
  highest voices and subtracts 12 from the rest. `inner_accent` reverses
  those offsets. Both accents use uniform velocity for two voices.
  Core limits each resulting velocity to 1 through 127.

## Reasoning settings

For models with discrete `effort_options`, options are ordered from lowest to
highest. 

Every thinking-capable model reports `thinking_off`, which says what
`use_thinking=False` does. Core ignores a higher `effort` in that case.

| `thinking_off` | Meaning | Applies to |
| --- | --- | --- |
| `disabled` | Core sends the provider's official no-reasoning setting. | Models with a `none` effort, a zero thinking budget, or a switch that turns thinking off. |
| `lowest_effort` | Reasoning cannot be turned off, so Core sends the lowest effort or thinking budget. | Models whose reasoning is always on. |

Models without extended thinking omit the field. When Core turns thinking off,
it ignores the requested effort. It sends the model's lowest effort only where
the provider's off setting takes one, such as Claude Sonnet 5.5, and uses the
requested temperature where the model accepts one.

With `use_thinking=True`, Core validates and sends the requested effort. Models
using thinking budgets retain their provider-specific limits. Because `effort`
defaults to `None`, callers enabling thinking for a model with discrete options
must select a supported value.

Direct Google, OpenAI, and Anthropic adapter calls (`loop_gen` and
`variations_gen`) follow the same rule. When thinking is enabled for a model
with discrete options, an omitted, empty, or unsupported effort raises
`ValueError` before client initialization or any provider request. The error
names the model, rejected value, and supported options so callers can correct
their reasoning controls. This also applies to Anthropic calls that previously
used an implicit `"low"` effort. Budget-based models do not require an effort
selection.

Models with `temperature_supported: false` reject or ignore a caller-selected
temperature, so Core never sends one and ignores the requested `temperature`.
Many reasoning models and every Claude model behave this way. Claude uses
Anthropic's default of `1.0`.

For models that support temperature, Core sends the requested value.

`thinking_fixed_temperature` is reserved for models that require a fixed
temperature while thinking is enabled. It is currently absent or `null` for
every model and does not affect requests.

### Ollama model discovery

Use `conductor_core.providers.ollama.get_model_list(host_address=host,
request_timeout=2.0)` for model names without reasoning inspection. It returns
`list[str]`, omitting unnamed entries and models whose Ollama capabilities lack
`completion`. An empty list means discovery succeeded with no usable named
models. Listing failures raise typed provider errors.
Catch `ProviderTimeoutError`, `ProviderConnectionError`, or other `ProviderError`
subclasses at the application boundary. A missing optional SDK raises
`ImportError` naming the package extra to install.

The default `request_timeout=None` leaves network waits unbounded. A finite
value sets network operation timeouts, including connection and read waits;
it is not a total deadline for discovery or generation.

`get_ollama_status()` also inspects every listed model; `get_model_status()`
inspects only the selected installed model. Both raise listing failures directly.

### Ollama reasoning capabilities

Successful model inspections report the reasoning controls Ollama confirms.
Offer controls from these capability fields:

| Capabilities | Control to offer | What Core sends |
| --- | --- | --- |
| `thinking_off: "disabled"` | On/off toggle | `think=true` or `think=false` |
| `thinking_off: "lowest_effort"` | Effort dropdown with no off option | The chosen level, or the lowest when thinking is off |
| `extended_thinking: false` | None | No `think` value |

#### Discovery status and failures

`get_ollama_status()` returns an `OllamaStatus` record with `.host` and `.models`.
The models are a tuple of `OllamaModelInspection` records. Each inspection keeps
its `.name`, `.capabilities`, and `.error` together. Exactly one of capabilities
or error is present. A failed inspection preserves the installed model's name,
sets capabilities to `None`, and retains the typed error and original cause.
Other models can still inspect successfully, even when one model fails.

```python
from conductor_core.providers.ollama import get_ollama_status

status = get_ollama_status(request_timeout=2.0)
for inspection in status.models:
    if inspection.error is not None:
        print(f"{inspection.name}: inspection failed: {inspection.error}")
    else:
        print(inspection.name, inspection.capabilities)
```

`get_model_status(name)` returns one inspection record for an installed model,
or `None` when listing succeeded and the selected model was absent or lacks
completion support. Following
Ollama's naming rules, an omitted tag means `latest`: `tiny` matches an installed
`tiny:latest`, and the record's `name` is the installed name. Explicit tags, such
as `qwen3:8b-q4_K_M`, and namespaces must match exactly. Listing
and client initialization failures raise directly from both helpers. A missing
optional SDK raises an actionable `ImportError` without breaking package imports.
An empty `.models` tuple means a successful listing with no usable named models.

Both generation routes raise the typed listing or selected inspection error
before sending a generation request. Successfully inspected models without
thinking support still report `extended_thinking=False`; a missing selected
model still raises `ValueError`.

#### Thinking metadata

Core reads thinking metadata through the SDK's raw request method. If a
successful server response omits the optional `thinking` field, Core retains
boolean thinking controls when the model advertises thinking support. If the
metadata request fails, Core reports an inspection error.

## Rate-limit metadata

Packaged cloud models expose `RPM`, `TPM`, and `RPD`. `RPM` is a conservative
baseline for the lowest generally supported account tier, or `null` for
OpenRouter models. `TPM` and `RPD` are positive integers when a comparable baseline is recorded
and `null` when unknown, unlimited, or not consistently representable. Metadata
alone does not distinguish unknown from unlimited; consumers should verify
active account quotas before scheduling requests. See Google's
[rate-limit guide](https://ai.google.dev/gemini-api/docs/rate-limits). Core
exposes this metadata but does not schedule or retry requests from it.

## Prompt customization

Set `prompt_override` on `EngineConfig` for every request made by an engine or
on `GenerationRequest` for one request. Request override takes precedence over
engine override, which takes precedence over the packaged prompt.

Core sends a custom prompt exactly as written. If you use [`bars`](#loop-length),
make sure the prompt does not ask for another length, or the later bars can be
silent. Either leave the length out or start from
`conductor_core.music.get_loop_prompt(bars)`, which states the right one.

## Progress reporting

Pass a callback to `generate(..., progress_callback=...)` to adapt synchronous
work to logs, progress bars, queues, or asynchronous UI wrappers. Current stages
cover provider generation, MIDI processing, and audio rendering. Reporting does
not cancel an in-flight provider request. Annotate your callback with
`conductor_core.ProgressCallback`; it receives one `ProgressEvent`, and Core
ignores any value it returns.

If your callback raises an `Exception`, Core logs it and continues, so a display
problem cannot lose a paid result. Raising one does not stop a generation or a
variation batch. The error is visible only if your application configures
[logging](#logging). If your callback does essential work, such as saving state,
handle its errors inside the callback.

Core emits the `audio` event after saving the MIDI and history entry.

## Errors

Hosted providers fail before constructing an SDK client when their required API
key is missing or blank. Authentication failures raise
`ProviderAuthenticationError`; other SDK failures use the public
`ProviderError` hierarchy and identify the provider and operation.

Core owns the SDK clients it creates for OpenAI, Anthropic, Google, and
OpenRouter loop and variation requests. It closes each client on success and
on failure.

OpenRouter rejects a request when none of its hosts supports every setting
sent, and Core raises `ProviderRequestError` with OpenRouter's message.

Anthropic loop and variation generation requires the terminal `message_stop` event. If the stream ends before that event, Core raises `ProviderConnectionError` with `operation="stream"`, even if valid music has already arrived. The incomplete response is not returned as a successful generation with an unconfirmed cost. The response and client are still closed. Core does not automatically retry this failure. The interrupted request may already have incurred charges, and retrying may produce different music.

When an Ollama response stops because the prompt and response filled the
model's context window, Core raises `ProviderContextLengthError`, a
`ProviderRequestError` subclass, instead of a parsing error. Its `model`,
`prompt_tokens`, `output_tokens`, and `context_length` attributes are set when
known; the message never includes partial output or thinking text. Core does
not retry. Lower or disable thinking, choose a model or server with a larger
context, or set `ollama_num_ctx` on the request. Core never chooses a context
size itself: larger windows use more memory and can prevent a model from
loading.

When a provider answers but its output cannot be used, Core raises
`ProviderResponseError`, a `ProviderRequestError` subclass with
`operation="response"`. This covers a missing answer and music that fails
validation, such as an unknown note name. For hosted providers, it also covers a
reply containing JSON that cannot be read. Google, OpenAI, and OpenRouter raise it
for a web page sent in place of JSON, too. The validation or decoding error, when
there is one, is the `__cause__`. Models can return different output on another attempt, so a
retry is reasonable. Core does not retry for you.

Provider and response errors are raised to the caller. Once a provider has
returned a valid loop, Core returns MIDI conversion and storage errors instead,
so the paid response is not lost. For variation batches, see
[Saving and partial batches](variations.md#saving-and-partial-batches).

### When a loop cannot be saved

`generate()` returns a `GenerationResult` with `status="complete"`, or a
`GenerationFailure` with `status="failed"`. Check `status` before using the
saved files:

```python
result = engine.generate(request)
if result.status == "failed":
    print(f"Not saved ({result.code}): {result.error}")
    print(result.loop.model_dump_json())
else:
    print(result.midi_path)
```

| `code` | Meaning |
| --- | --- |
| `midi_failed` | The loop could not be converted to MIDI. Saving it again will not help. |
| `save_failed` | The generation folder or its files could not be written. The loop can still be exported once storage works. |

A failure also carries `messages`, `cost`, and the original exception in
`error`. Core removes the unfinished files, so nothing appears in history. The
failure exists only in memory; keep the loop yourself if you need it.

Callers should catch exceptions at their application boundary and decide how to
display, retry, or log them.

Lower-level audio failures raise `AudioRenderingError`. The generation engine
treats optional audio failure as non-fatal and returns the MIDI with a warning
and `audio_path=None`.

For single-request ordered alternatives, see
[Generate loop variations](variations.md).

## Logging

Core logs under `conductor_core` and never configures handlers or global logging.
A `NullHandler` prevents warnings for consumers without logging configuration.

```python
import logging

logging.basicConfig(level=logging.INFO)
# Or route only Core records:
logging.getLogger("conductor_core").addHandler(my_handler)
```
