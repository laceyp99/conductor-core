# Repo Integration Notes

Use these notes to keep edits aligned with Conductor Core and its current suite consumers.

## File Map

- `src/conductor_core/resources/model_list.json`: canonical cloud-model registry, pricing, limits, and capability source.
- `src/conductor_core/model_registry.py`: registry field types, validation, and loading; change it only when metadata needs a new field or rule.
- `src/conductor_core/providers/openai.py`: OpenAI request construction, parsing, and cost calculation.
- `src/conductor_core/providers/anthropic.py`: Anthropic request construction, parsing, and reasoning behavior.
- `src/conductor_core/providers/google.py`: Google request construction, parsing, and reasoning behavior.
- `src/conductor_core/providers/openrouter.py`: OpenRouter requests through the OpenAI SDK; cost comes from OpenRouter's response, so its registry `cost` is informational.
- `src/conductor_core/providers/ollama.py`: local-model discovery and request behavior; usually reference-only for announced cloud models.
- `src/conductor_core/routing.py`: central provider routing; change only when an existing-provider model exposes a real routing assumption.
- `tests/`: Core registry, provider, routing, and response-parsing coverage.
- `AGENTS.md`: repository guidance when present.

## Model Registry Schema

Use the registry entry closest to the requested capabilities as the example.
Check these distinctions when translating vendor documentation into fields.

- `max_tokens` is the maximum output length. A context window includes input.
- Use standard input and output prices per million tokens and the provider's
  cache fields. Report any tiers the existing calculation omits. Keep new
  pricing logic separate unless the requested change requires it.
- Follow the [rate-limit conventions](../../../../docs/generation.md#rate-limit-metadata)
  for the baseline account tier and nullable quotas. Never copy a neighboring
  model's limits without evidence.

Anthropic models that always apply adaptive thinking should set
`always_on_adaptive_thinking` to `true`; omit the field otherwise. If such a
model turns thinking off with its own `thinking` type rather than
`{"type": "disabled"}`, set `thinking_off` to `"disabled"` and
`thinking_off_type` to that type (for example, `"between_tools"`). The type
must be listed in `THINKING_OFF_TYPES` in `src/conductor_core/model_registry.py`;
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
  temperature while thinking is enabled; omit it otherwise. No adapter reads
  this field yet, so using it also requires adapter support.

### OpenRouter models

OpenRouter entries are keyed by OpenRouter's model ID, such as
`deepseek/deepseek-v4.1-flash-1214`. Its public catalog
(`https://openrouter.ai/api/v1/models`) supplies prices, `max_tokens`
(`top_provider.max_completion_tokens`), structured output support, and
reasoning hints. Only add models that list `structured_outputs`.

The catalog has listed incorrect `reasoning.supported_efforts`. Cross-check
the model host's documentation and report any unverified efforts. Use the
same [effort sweep](../SKILL.md#live-validation-for-new-model-support) as
other providers. Record any differences from the catalog.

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
