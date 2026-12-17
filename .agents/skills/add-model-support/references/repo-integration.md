# Repo Integration Notes

Use these notes to keep edits aligned with Conductor Core and its current suite consumers.

## File Map

- `src/conductor_core/resources/model_list.json`: canonical cloud-model registry, pricing, limits, and capability source.
- `src/conductor_core/providers/openai.py`: OpenAI request construction, parsing, and cost calculation.
- `src/conductor_core/providers/anthropic.py`: Anthropic request construction, parsing, and reasoning behavior.
- `src/conductor_core/providers/google.py`: Google request construction, parsing, and reasoning behavior.
- `src/conductor_core/providers/openrouter.py`: OpenRouter requests through the OpenAI SDK; cost comes from OpenRouter's response, so its registry `cost` is informational.
- `src/conductor_core/providers/ollama.py`: local-model discovery and request behavior; usually reference-only for announced cloud models.
- `src/conductor_core/routing.py`: central provider routing; change only when an existing-provider model exposes a real routing assumption.
- `tests/`: Core registry, provider, routing, and response-parsing coverage.
- `AGENTS.md`: repository guidance when present.

When downstream projects are available, check their own repositories rather
than assuming they are siblings of Core:

- Conductor Main's model dropdowns and metadata-driven temperature, thinking,
  and effort controls.
- Conductor Eval's model selection, rate limits, and reasoning variations.

## Model Registry Schema

The current schema is provider keyed under `models`.

Example shape:

```json
{
  "models": {
    "OpenAI": {
      "model-id": {
        "extended_thinking": true,
        "thinking_off": "lowest_effort",
        "always_on_adaptive_thinking": false,
        "effort_options": ["low", "medium", "high"],
        "max_tokens": 128000,
        "cost": {
          "input": 1.25,
          "cached input": 0.125,
          "output": 10.0
        },
        "rate_limits": {
          "TPM": 2000000,
          "RPM": 10000,
          "RPD": null
        }
      }
    }
  }
}
```

Keep field names and nesting consistent with nearby entries. If a provider does not publish one of these values, do not fabricate it.
Anthropic models that always apply adaptive thinking should set
`always_on_adaptive_thinking` to `true`; omit the field otherwise. If such a
model turns thinking off with its own `thinking` type rather than
`{"type": "disabled"}`, set `thinking_off` to `"disabled"` and
`thinking_off_type` to that type (for example, `"between_tools"`). The type
must be listed in `THINKING_OFF_TYPES` in `src/conductor_core/music.py`;
metadata validation rejects any other value.
Record reasoning and temperature behavior from the provider's documentation.
Offline tests check these fields against the request each adapter builds
(`tests/test_thinking_off_metadata.py` and
`tests/test_thinking_temperature_metadata.py`):

- `thinking_off` is required when `extended_thinking` is `true`. Use
  `"disabled"` when the provider offers an official way to turn reasoning off,
  such as a `none` effort, a zero thinking budget, or a disable switch. Use
  `"lowest_effort"` when reasoning is always on.
- Set `temperature_supported` to `false` when the API rejects a
  caller-selected temperature; adapters then omit it. Omit the field otherwise.
- Set `thinking_fixed_temperature` when the provider requires a fixed
  temperature while thinking is enabled; omit it otherwise.

### OpenRouter models

OpenRouter entries are keyed by OpenRouter's model ID, such as
`deepseek/deepseek-v4.1-flash-1214`. Its public catalog
(`https://openrouter.ai/api/v1/models`) supplies prices, `max_tokens`
(`top_provider.max_completion_tokens`), structured output support, and
reasoning hints. Only add models that list `structured_outputs`.

Treat the catalog's `reasoning.supported_efforts` as a starting point, not a
source of truth; it has listed wrong efforts before. Confirm each model with a
live request at every effort, with thinking off, and with a temperature,
after the developer approves the cost. Prefer the efforts the model's own host
accepts, such as those named in its error message.

OpenRouter documents no request limits for paid models, so its `rate_limits`
are all `null`.

## Provider Module Checks

For the matching provider file in `src/conductor_core/providers/`, verify all of the following before deciding no code change is needed:

- The model identifier is accepted by the provider API call path.
- The module uses the right parameter names for temperature, thinking, or effort controls.
- Provider-specific request constraints, such as always-on adaptive thinking, are driven by model metadata rather than model-name checks.
- The cost calculation matches the registry fields used by that provider.
- Structured output parsing still works for loop generation.

Keep changes minimal. This workflow is not for creating a new provider module.

## Reporting Expectations

The final report should include:

- Official sources used.
- Metadata fields added or changed.
- Provider-module and UI changes, if any.
- Any gaps in published pricing, rate limits, or parameter support.
- What was validated automatically and what still needs manual confirmation.
