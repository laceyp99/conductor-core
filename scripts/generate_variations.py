"""Generate several MIDI loop alternatives with one provider request.

WARNING: Running this file makes a real provider request. It requires the provider's
SDK and credentials, may send the musical description to that provider, and may
incur usage charges. Audio rendering additionally requires FluidSynth and FFmpeg
with MP3 encoding support on PATH.

Run ``python scripts/generate_variations.py MODEL --provider Google --count 4``
from the repository root. Importing this module does not make a provider call.
"""

import argparse

from conductor_core import (
    EngineConfig,
    LoopGenerationEngine,
    VariationGenerationRequest,
)
from conductor_core.models import LOOP_TYPES

# --- Edit these values before running the example. ---
PROVIDER = "Google"
MODEL = "gemini-4-hydrogen"
KEY = "A"
SCALE = "minor"
DESCRIPTION = (
    "warm neo-soul electric piano chords with syncopated upper extensions "
    "and a simple bass movement"
)
COUNT = 4
BARS = 4
TEMPERATURE = 0.0
EFFORT = "low"
RENDER_AUDIO = False

# None uses Conductor Core's packaged variation prompt. To customize the complete
# system prompt for this request, replace None with text such as this example:
PROMPT_OVERRIDE = None
# PROMPT_OVERRIDE = "Generate distinct piano-only alternatives using the schema."

# None asks the playback helpers to resolve Core's default packaged SoundFont.
SOUNDFONT_PATH = None


def report_progress(event):
    """Print correlated progress from the synchronous variation engine."""
    item = (
        f" variation={event.variation_index + 1}"
        if event.variation_index is not None
        else ""
    )
    status = f" status={event.status}" if event.status else ""
    detail = f" ({event.detail})" if event.detail else ""
    print(f"[{event.stage}]{item}{status} {event.message}{detail}")


def main(
    engine=None,
    *,
    provider=PROVIDER,
    model=MODEL,
    effort=EFFORT,
    count=COUNT,
    bars=BARS,
    render_audio=RENDER_AUDIO,
):
    """Run the configured batch generation and return its result."""
    if engine is None:
        config = EngineConfig.from_defaults()
        engine = LoopGenerationEngine(config)

    request = VariationGenerationRequest(
        key=KEY,
        scale=SCALE,
        description=DESCRIPTION,
        provider=provider,
        model=model,
        count=count,
        bars=bars,
        temperature=TEMPERATURE,
        use_thinking=effort != "off",
        effort=None if effort == "off" else effort,
        prompt_override=PROMPT_OVERRIDE,
        render_audio=render_audio,
        soundfont_path=SOUNDFONT_PATH,
    )
    result = engine.generate_variations(request, progress_callback=report_progress)

    print(f"\nVariation batch {result.status}")
    print(f"Batch ID: {result.metadata.batch_id}")
    print(
        "Estimated provider cost: "
        f"{result.metadata.cost if result.metadata.cost is not None else 'unavailable'}"
    )
    for diagnostic in result.diagnostics:
        print(f"Diagnostic: {diagnostic.code}: {diagnostic.message}")

    for item in result.items:
        print(f"\nVariation {item.index + 1}")
        print(f"ID: {item.generation.id}")
        print(f"MIDI: {item.generation.midi_path}")
        print(f"Audio: {item.generation.audio_path or 'not rendered'}")
        if item.warnings:
            print("Warnings:")
            for warning in item.warnings:
                print(f"- {warning}")

    for failure in result.failures:
        print(
            f"\nVariation {failure.index + 1} was not saved ({failure.code}): {failure.message}"
        )
        # Storage may be failing, so print the only copy instead of writing a file.
        print(failure.loop.model_dump_json())

    return result


if __name__ == "__main__":
    from generate_midi import add_render_audio_argument, escape_unprintable_output

    escape_unprintable_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=MODEL, help="Provider model ID")
    parser.add_argument(
        "--provider", default=PROVIDER, help="Provider (default: %(default)s)"
    )
    parser.add_argument(
        "--effort",
        default=EFFORT,
        help="Model effort level, or off to turn thinking off (default: %(default)s)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=COUNT,
        help="Number of variations, from 2 to 8 (default: %(default)s)",
    )
    parser.add_argument(
        "--bars",
        type=int,
        choices=LOOP_TYPES,
        default=BARS,
        help="Length of every variation in bars (default: %(default)s)",
    )
    add_render_audio_argument(parser, default=RENDER_AUDIO)
    main(**vars(parser.parse_args()))
