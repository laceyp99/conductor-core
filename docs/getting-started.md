# Getting started

## Install as a dependency

**Conductor Core** is pre-release. Pin it to a release tag and choose only the
optional features your application needs. Use `providers` for every provider,
a provider name such as `google` for one provider. Audio previews require
FluidSynth and FFmpeg installed separately.

=== "uv"

    ```powershell
    uv add "conductor-core[providers] @ git+https://github.com/laceyp99/conductor-core.git@v0.27.1"
    ```

=== "pip"

    ```powershell
    python -m pip install "conductor-core[providers] @ git+https://github.com/laceyp99/conductor-core.git@v0.27.1"
    ```

Provider extras are `openai`, `anthropic`, `google`, and `ollama`. OpenRouter
uses the `openai` extra.

Extras can be combined to install several providers.
See [Audio previews](artifacts-and-audio.md#audio-previews) for external tools,
or [local setup](development.md#set-up-the-environment) for Core plus Ollama.

## Generate a loop

```python
from conductor_core import EngineConfig, GenerationRequest, LoopGenerationEngine

engine = LoopGenerationEngine(EngineConfig.from_defaults())
result = engine.generate(
    GenerationRequest(
        key="C",
        scale="Major",
        description="warm neo-soul electric piano chords",
        provider="Google",
        model="gemini-3.1-flash-lite",
        temperature=0.3,
    )
)

if result.status == "failed":
    print(result.loop.model_dump_json())  # Keep the loop you paid for.
    raise result.error
print(result.generation_id)
print(result.midi_path)
print(result.cost)
```

`generate()` is synchronous. It calls the selected provider, converts the
validated loop to MIDI, and persists the artifacts before returning. If the loop
cannot be saved, it returns a failure that
[still holds the loop](generation.md#when-a-loop-cannot-be-saved). See
[`scripts/generate_midi.py`](https://github.com/laceyp99/conductor-core/blob/main/scripts/generate_midi.py)
for a command-line example with model, effort, and audio controls. It makes
a real provider call and may incur usage charges. See the
[generation examples](development.md#examples) for single loops, effort sweeps,
and variation batches.

## Credentials

Credentials can be injected by the calling application:

```python
from conductor_core import EngineConfig, ProviderCredentials

config = EngineConfig.from_defaults(
    artifact_root="my-output",
    provider_credentials=ProviderCredentials(
        openai_api_key="...",
        google_api_key="...",
        anthropic_api_key="...",
        openrouter_api_key="...",
        ollama_host="http://localhost:11434",
    ),
)
```

If a credential is not injected, provider modules use these environment
variables:

```ini
OPENAI_API_KEY="..."
GEMINI_API_KEY="..."
ANTHROPIC_API_KEY="..."
OPENROUTER_API_KEY="..."
OLLAMA_API_HOST_ADDRESS="http://localhost:11434"
```

Pass `provider=` and `model=` together on both `GenerationRequest` and
`VariationGenerationRequest`. Choose `"OpenAI"`, `"Google"`, `"Anthropic"`,
`"OpenRouter"`, or `"Ollama"`. Core only looks for the model on the selected provider.

Inspect models
and capabilities without contacting a provider with:

```powershell
uv run python scripts/inspect_models.py
```
