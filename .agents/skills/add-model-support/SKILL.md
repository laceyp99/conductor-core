---
name: add-model-support
description: Add a model or update pricing, limits, or reasoning controls for an existing Conductor Core provider.
---

# Add Model Support

Check the requested ID and provider against the registry and adapter. If the
provider is new, explain the estimated integration work and confirm scope
before implementing it. Respect research-only requests.

## Verify the model

Use official model, API, pricing, and quota docs. Check supplied URLs directly.
For large multi-model requests, split independent research by provider when
delegation is available and useful.
Verify the exact API ID, endpoint/version, structured output support, output
limit, prices, rate limits, temperature, and reasoning controls. Separate
published facts from assumptions. If a required value cannot be represented
safely, report the gap and ask for the missing decision.

Read the [integration notes](references/repo-integration.md) for field
semantics, provider checks, and OpenRouter-specific evidence requirements.

## Implement the smallest compatible change

Start with the nearest comparable entry under the same provider in
`src/conductor_core/resources/model_list.json`. Preserve the schema enforced
by `model_registry._validate_model_info`. Inspect the adapter for loop and variation
requests, parsing, and cost calculation. If the current path handles the
model, leave the adapter, routing, and dependencies alone.

When new API behavior requires SDK support, check the locked version and
declared minimum against official SDK release notes. If needed, raise the
minimum, run `uv lock --upgrade-package <sdk-package>`, and review the diff.

## Decide what to document

For a routine addition or metadata correction, put the details in the registry
and summarize the user-visible change in a short changelog bullet. Use
`[Unreleased]` until preparing a release. Follow the repo's AGENTS.md for PR
versioning and install pins. Skip per-model headings, tables, and examples.

Before editing guide prose, identify the instruction a caller must change or
the existing statement that would become false. Update that passage in place.
For example, replace a retired ID in a working example. Leave a valid example
alone when a newer model ships.

## Validate and report

Run the relevant offline checks first, then the full checks in
`docs/development.md`.

```sh
uv run --locked --all-extras pytest -q tests/test_model_metadata.py tests/test_thinking_off_metadata.py tests/test_thinking_temperature_metadata.py
```

Run matching provider tests. Check which cases already exercise the new
entry. Extend a parameterized case for uncovered behavior, such as a new
thinking-off request or cache charge. Avoid tests that just copy registry
values. Offline request tests establish what Core sends. They cannot prove
the vendor accepts it.

### Live validation for new model support

After offline checks pass, use the allowance in [AGENTS.md](../../../AGENTS.md#working-rules)
only for the requested new models. Skip research, metadata-only edits, offline
tasks and models without effort options. Check credentials without exposing
them and verify FluidSynth, FFmpeg and the soundfont before spending. Report
missing prerequisites instead of sending probes.

Check that `effort_options` has no duplicates before running the script,
which submits one generation per list entry. Run once per eligible model,
using the exact registry keys.

```sh
uv run --locked --all-extras python scripts/generate_midi_efforts.py "<model>" --provider "<provider>" --render-audio true
```

Do not manually retry, rerun after interruption, or add separate thinking-off,
temperature, variation or fallback requests. Provider SDKs may retry
internally. Reuse saved MIDI for any local
audio recovery. Embed each successful MP3 in chat with its absolute path,
effort and estimated USD cost so the developer can listen. Sum the script's
per-effort estimates across all requested models. Report failures and unknown
costs by effort. Label incomplete totals as known subtotals and report the
total as unavailable if no costs were returned.

Report official sources, changed fields and files, assumptions, gaps, and
validation results. Flag concrete downstream implications as follow-up.
Keep work in Core unless the user asks for cross-repository changes.
