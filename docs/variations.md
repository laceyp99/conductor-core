# Generate loop variations

Core can generate 2 through 8 ordered alternatives for one musical brief with a
single provider request. Use the dedicated `VariationGenerationRequest`; it is
separate from `GenerationRequest` so count and batch prompt behavior remain
explicit. Set `bars` to 4 (default), 8, or 16
to choose the [length](generation.md#loop-length) of every variation.

For an editable manual-testing example that can make a real provider request,
see [`scripts/generate_variations.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/generate_variations.py).
Pass a model ID with `--provider`, `--effort`, `--count`, or `--bars` to customize the batch.
Use `--render-audio true` to add MP3 output.

```python
from conductor_core import (
    LoopGenerationEngine,
    VariationGenerationRequest,
)

engine = LoopGenerationEngine()
result = engine.generate_variations(
    VariationGenerationRequest(
        key="C",
        scale="Major",
        description="warm neo-soul electric piano",
        provider="OpenAI",
        model="gpt-4o-mini",
        count=4,
    )
)

print(result.status)
for item in result.items:
    print(item.index, item.generation.midi_path)
for failure in result.failures:
    print(failure.index, failure.code, failure.message)
for diagnostic in result.diagnostics:
    print(diagnostic.code, diagnostic.message)
```

`count` defaults to 4. `validate_variation_count()` and the request constructor
accept only integers from 2 through 8; booleans, floats, and strings are not
coerced. Core sends one shared brief and count to the selected OpenAI,
Anthropic, Google, Ollama, or OpenRouter adapter. The provider returns one internal JSON
object with an ordered `variations` array, allowing later items to follow the
earlier output context. Provider SDK objects never enter the public result.

The whole batch is one provider reply. Many long variations can exceed the model's
output limit, which fails the request after you have paid for it. If that happens,
lower `count` or `bars`.

## Retention capacity

Each variation is one saved generation. If the actual artifact store has a
finite `max_generations` below `count`, `generate_variations()` raises
`ValueError` before contacting the provider or creating a generation workspace.
The default, `None`, keeps every generation and never rejects a batch. For
example, four variations with a finite limit require `max_generations >= 4`:

```python
from conductor_core import EngineConfig, LoopGenerationEngine

config = EngineConfig.from_defaults(max_generations=4)
engine = LoopGenerationEngine(config=config)
```

An injected `FilesystemArtifactStore` supplies the effective limit even when
`EngineConfig.max_generations` differs. A limit equal to or above the requested
count permits the batch. On rejection, the progress callback receives batch
`started` and `failed` events, with no item events.

For an allowed sequential batch, retention protects the current batch's saved
generations while pruning prior history. The batch takes priority even if prior
history has later timestamps, for example after a clock change. Within the
remaining capacity, prior history is retained in the usual timestamp order.
Protection is limited to the current operation; later requests can prune
previously returned generations. Callers needing protection from concurrent
retention must serialize requests sharing an artifact root.

## Response validation

The complete collection is parsed as typed `Loop` data before any artifact is
created. If one sibling is malformed, Core raises `ProviderResponseError` and
writes no generation workspace or variation manifest. Setup, credential, transport,
and service failures also raise; Core does not retry or synthesize fallback
music. This rule covers the provider response only. See
[Saving and partial batches](#saving-and-partial-batches) for storage failures.

A provider can return a different number of variations than you asked for:

| Provider returns | What Core saves | `status` if every save works |
| --- | --- | --- |
| Fewer, at least one | All of them | `partial` |
| More | The first `requested_count`, in provider order | `complete` |
| None | Nothing, including no manifest | `failed` |

Each case adds a `wrong_count` diagnostic. `received_count` is the number the
provider returned. Extra loops stay in the batch messages.

`items` holds ordered `VariationResult` values, each with its validated loop,
finalized ordinary `GenerationMetadata`, and any non-fatal MIDI or audio warnings.

## Saving and partial batches

Core saves the batch manifest before any variation, then saves each variation in
order. The manifest holds the provider messages, usage, cost, and every planned
generation ID, so they survive if a variation cannot be saved or the process
stops partway through.

If one variation cannot be saved, Core keeps the saved ones and still tries the
rest. Check `result.status`:

| Status | Meaning |
| --- | --- |
| `complete` | Every requested variation was saved. |
| `partial` | Some were saved. The rest could not be saved or were never returned. |
| `failed` | Nothing was saved. |

`status` tells you whether you got what you asked for. `diagnostics` tells you
what was unusual, with one entry per kind of problem. A `complete` batch can
still have a `wrong_count` diagnostic, so do not treat a diagnostic as a failure.

| `code` | Meaning |
| --- | --- |
| `wrong_count` | The provider returned more or fewer variations than requested. |
| `midi_failed` | At least one loop could not be converted to MIDI. |
| `save_failed` | At least one loop's files, or the batch manifest, could not be written. |

`failures` lists loops that the provider returned but Core could not save. Each
`VariationFailure` has the variation's `index`, its validated `loop`, an error
`message`, and a `code` of `midi_failed` or `save_failed`, as for
[single loops](generation.md#when-a-loop-cannot-be-saved). The loop exists only
in the result, so keep it if you want to export it later. Loops that were never
returned are not in `failures`; compare `received_count` with `requested_count`.

If the manifest itself cannot be saved, Core writes nothing and returns a
`failed` result. `failures` holds every loop, and `metadata` still has the
messages, usage, and cost. That batch has no history record, so the result is the
only copy.

## Accounting, messages, and prompts

`VariationBatchMetadata` records the batch ID, provider, model, requested and
received counts, canonical messages, nullable token usage, and nullable total
cost for the single provider request. Child generation metadata always has
`cost=None`; Core never divides or duplicates the batch cost.

The shared provider messages are stored once in the variation manifest. Child
generation workspaces contain `loop.mid`, `metadata.json`, and an optional
`loop-<timestamp>.mp3`. Read the current preview path from
`item.generation.audio_path`. Core omits duplicate `messages.json` files.

Prompt precedence is the request's `prompt_override`, then the shared
`EngineConfig.prompt_override`, then the packaged `variation_gen.txt` prompt.
Batch history records the packaged prompt's revision as `variation_gen_v2`.
Either override replaces the complete variation system prompt and records
`prompt_version="override"`.
For a custom prompt at 8 or 16 bars, start from
`conductor_core.music.get_variation_prompt(bars)`, which states the right length.

## Progress

Pass `progress_callback` to `generate_variations()` to receive correlated
`ProgressEvent` values. A batch emits `started`; each item then emits
`persisting` and then `complete` or `failed` in provider order; the batch finally
emits its result status: `complete`, `partial`, or `failed`. An error that Core
raises also emits batch `failed` first. If the manifest cannot be saved, there are
no item events. Batch
events have no variation index, while item events use zero-based indexes. As with
[single-loop generation](generation.md#progress-reporting), Core logs and ignores
exceptions your callback raises.

Each item's `complete` event marks its saved MIDI. With `render_audio=True`,
Core finishes saving the batch before rendering previews
on up to `min(count, CPU count, 4)` worker threads. A failed render adds a
warning to that item. The batch completes after all renders finish.
To show MIDI first, leave audio off and call
`engine.render_audio(item.generation.id)` for each preview you want.
Finalization and retention never run concurrently. Each FluidSynth process
loads its own copy of the SoundFont, so peak memory grows with the worker
count.

## Variation history

Saved children remain ordinary generations under the configured artifact
root. Core stores one versioned batch manifest in
`<artifact_root>/variations/` (by default
`~/.conductor/core/generations/variations/`). Each artifact root owns its own
variation history, including when roots share a parent directory. It contains
the ordered generation IDs and batch request metadata, not copied MIDI, audio,
or `Loop` data.

`save_variation_history()` raises `FileExistsError` if the batch ID already
exists, including an identical replay. Creation is atomic; a rejected save
leaves the original manifest and its creation timestamp unchanged.

After each save attempt, Core atomically replaces the manifest with an updated
copy that preserves the original batch metadata. If the update fails, Core logs
a warning and includes the outstanding outcomes in the next update. A failed
update does not change the generation result or interrupt the batch.

The artifact filesystem must support hard links. Manifests accept hard links,
including the temporary name used during publication and links created outside
Core. A leftover temporary name does not prevent reading a published batch.
Temporary-file cleanup failures are logged as warnings. A published batch still
returns successfully; if publication fails, its original error is preserved.
After replacement, existing hard links still refer to the previous copy.
Symbolic links, reparse points, and non-regular files remain rejected. Generation
metadata, MIDI, audio, and message files continue to reject hard links.

### Read and manage batches

Use `list_variation_history()`, `get_variation_history()`,
`delete_variation_history()`, and `clear_variation_history()` from the top-level
package, or the corresponding `FilesystemArtifactStore` methods. The read APIs
return structured results:

```python
from conductor_core import get_variation_history, list_variation_history

# Fetch all batches and diagnostics so the application can present a full list.
listing = list_variation_history()
for record in listing.records:
    print(record.manifest.batch_id, record.manifest.generation_ids)
for diagnostic in listing.diagnostics:
    print(diagnostic.code, diagnostic.batch_id, diagnostic.generation_id)

lookup = get_variation_history("a-batch-id")
if lookup.record is not None:
    print(lookup.record.generations)
```

Listing returns all valid batches and all diagnostics in one call. Both the
top-level helper and `FilesystemArtifactStore` method take no arguments; the
result contains `records` and `diagnostics`, with no record or diagnostic caps.
Variation manifests store UTC creation timestamps. Records are ordered newest
first, with batch ID ascending when timestamps tie. Listings use file modification
time for legacy manifests with offset-free timestamps. A malformed or unreadable
manifest is skipped and diagnosed without hiding valid neighboring batches.
Reference diagnostics are ordered by batch ID, generation ID, and code,
followed by malformed-manifest diagnostics by batch ID.

Fetching all history gives an application the complete list in one call without
scroll-triggered requests. Loading time and memory use grow with the number and
size of manifests, including provider messages and resolved generation metadata.
Each call reads current history; call again to refresh after saving or deleting
a batch. Concurrent filesystem changes do not produce a guaranteed frozen
snapshot. Directory-level access failures can still raise rather than returning
a partial listing.

A lookup has either a record or a `manifest_missing` or `manifest_invalid`
diagnostic. A record resolves surviving ordinary generations in manifest order.
Its `missing_generation_ids` identify generations whose directories are absent,
whether they were never saved or were deleted later;
`invalid_generation_ids` identify existing generations with invalid metadata or
required artifacts. Read results also report these as `generation_missing` and
`generation_invalid` diagnostics. Every diagnostic has a stable `code`, a
`batch_id`, an optional `generation_id`, and a readable `message`.
A batch can appear in history while its variations are still being saved; those
not yet saved are reported as `generation_invalid`. An interrupted process can
leave the same state behind.
`record.save_outcomes` maps each generation ID to its original save result.
`saved` means generation finalization succeeded, even if optional audio failed.
`failed` means Core could not convert or save that loop. A missing entry resolves to `unknown`,
including for older batches, interrupted saves, or unrecorded updates.
For example, a `saved` generation in `missing_generation_ids` was saved and
later disappeared. History cannot tell whether a user or retention removed it.

Valid manifests remain in listings even when their generations are missing or
invalid. Retrieving their history does not restore deleted MIDI or audio files.

History reads do not create directories, rewrite manifests, or repair artifacts.
Generation deletion and retention never rewrite a manifest, and deleting a
manifest never deletes a generation. `clear_variation_history()` considers all
valid manifests. Core coordinates manifest updates and deletion across threads
in the same process. If multiple processes share an artifact root, wait for
the writer to finish before deleting or clearing active batches. Otherwise
an in-flight update can restore a deleted manifest and its provider messages.

Variation manifests are retained indefinitely and can accumulate. They include
provider messages, so applications should apply their own privacy and lifecycle
policy and explicitly delete or clear them when no longer needed.
