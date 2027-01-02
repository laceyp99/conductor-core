"""Smoke-test the built wheel from a consumer-style installation."""

from importlib import resources

import conductor_core
from conductor_core import music
from conductor_core.music import (
    VARIATION_PROMPT_VERSION,
    get_loop_prompt,
    get_model_info,
    get_variation_prompt,
)

expected_public_api = {
    "EngineConfig",
    "GenerationFailure",
    "GenerationMetadata",
    "GenerationRequest",
    "GenerationResult",
    "LoopGenerationEngine",
    "ProgressEvent",
    "ProviderCredentials",
    "VariationBatchMetadata",
    "VariationBatchResult",
    "VariationDiagnostic",
    "VariationResult",
    "VariationUsage",
    "resolve_conductor_home",
    "resolve_data_dir",
    "resolve_default_artifact_root",
    "validate_variation_count",
}
for name in expected_public_api:
    assert name in conductor_core.__all__, name
    assert getattr(conductor_core, name) is not None, name

# Consumers import these from music, although other modules define them.
music_reexports = {
    "ENHARMONIC_NOTE_NAMES",
    "NOTE_NAMES",
    "THINKING_OFF_MODES",
    "THINKING_OFF_TYPES",
    "ModelConfig",
    "ModelCost",
    "ModelInfo",
    "RateLimits",
    "base_midi_numbers",
    "get_model_info",
    "midi_number_to_name_and_octave",
    "note_name_to_pitch_class",
    "pitch_class_to_note",
    "pitch_to_midi_number",
}
for name in music_reexports:
    assert hasattr(music, name), name

py_typed = resources.files("conductor_core").joinpath("py.typed")
assert py_typed.is_file()

model_info = get_model_info()
assert isinstance(model_info.get("models"), dict)
assert model_info["models"]

loop_prompt = get_loop_prompt()
assert isinstance(loop_prompt, str)
assert loop_prompt.strip()

assert VARIATION_PROMPT_VERSION == "variation_gen_v3"
variation_prompt = get_variation_prompt()
assert isinstance(variation_prompt, str)
assert variation_prompt.strip()

soundfont = resources.files("conductor_core.resources").joinpath(
    "soundfonts",
    "FM-Piano1-20190916.sf2",
)
assert soundfont.is_file()
with soundfont.open("rb") as soundfont_file:
    assert soundfont_file.read(4) == b"RIFF"
