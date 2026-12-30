import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from importlib import resources
from os import PathLike
from typing import Any, NotRequired, cast

from pydantic import JsonValue
from typing_extensions import TypedDict

from conductor_core.chords import ChordQuality
from conductor_core.models import Note


class DurationDefinition(TypedDict):
    beats: float
    sixteenths: int
    display: str
    aliases: list[str]


ModelCost = TypedDict(
    "ModelCost",
    {
        "input": float,
        "output": float,
        "cache": NotRequired[dict[str, float]],
        "cached input": NotRequired[float],
        "cache write": NotRequired[float],
        "5m cache input": NotRequired[float],
        "1h cache input": NotRequired[float],
        "cache hits/refreshes": NotRequired[float],
    },
)


class RateLimits(TypedDict):
    RPM: int | None
    TPM: int | None
    RPD: int | None


class ModelConfig(TypedDict):
    extended_thinking: bool
    max_tokens: int
    cost: ModelCost
    rate_limits: RateLimits
    thinking_off: NotRequired[str | None]
    temperature_supported: NotRequired[bool]
    effort_options: NotRequired[list[str]]
    max_thinking_budget: NotRequired[int]
    min_thinking_budget: NotRequired[int]
    thinking_fixed_temperature: NotRequired[float | None]
    always_on_adaptive_thinking: NotRequired[bool]
    thinking_off_type: NotRequired[str]


class ModelInfo(TypedDict):
    models: dict[str, dict[str, ModelConfig]]


# Flat list of chromatic note names (pitch class 0-11, sharps only)
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Enharmonic note name variants per pitch class (for scale spelling, validation, etc.)
ENHARMONIC_NOTE_NAMES = [
    ["B#", "C", "Dbb"],  # 0
    ["C#", "Db", "B##"],  # 1
    ["D", "C##", "Ebb"],  # 2
    ["D#", "Eb", "Fbb"],  # 3
    ["E", "Fb", "D##"],  # 4
    ["E#", "F", "Gbb"],  # 5
    ["F#", "Gb", "E##"],  # 6
    ["G", "F##", "Abb"],  # 7
    ["G#", "Ab"],  # 8
    ["A", "G##", "Bbb"],  # 9
    ["A#", "Bb", "Cbb"],  # 10
    ["B", "Cb", "A##"],  # 11
]
# A dictionary that maps note names to their corresponding MIDI numbers
base_midi_numbers = {
    "C": 0,
    "Dbb": 0,
    "B♯♯": 13,
    "B##": 13,
    "C♯": 1,
    "C#": 1,
    "D♭": 1,
    "Db": 1,
    "C♯♯": 2,
    "C##": 2,
    "D": 2,
    "Ebb": 2,
    "D♯": 3,
    "D#": 3,
    "E♭": 3,
    "Eb": 3,
    "Fbb": 3,
    "D♯♯": 4,
    "D##": 4,
    "E": 4,
    "Fb": 4,
    "F♭": 4,
    "E♯": 5,
    "E#": 5,
    "F": 5,
    "Gbb": 5,
    "E♯♯": 6,
    "E##": 6,
    "F♯": 6,
    "F#": 6,
    "Gb": 6,
    "G♭": 6,
    "F♯♯": 7,
    "F##": 7,
    "G": 7,
    "Abb": 7,
    "G♯": 8,
    "G#": 8,
    "A♭": 8,
    "Ab": 8,
    "G♯♯": 9,
    "G##": 9,
    "A": 9,
    "Bbb": 9,
    "A♯": 10,
    "A#": 10,
    "B♭": 10,
    "Bb": 10,
    "Cbb": -2,
    "A♯♯": 11,
    "A##": 11,
    "B": 11,
    "Cb": -1,
    "C♭": -1,
    "B♯": 12,
    "B#": 12,
}

# Scale intervals (semitones from root) for each mode
SCALE_INTERVALS = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
}

# Canonical duration definitions: name -> beats, sixteenths, display string, and aliases
DURATION_MAP: dict[str, DurationDefinition] = {
    "sixteenth": {
        "beats": 0.25,
        "sixteenths": 1,
        "display": "1/16",
        "aliases": ["16th"],
    },
    "eighth": {"beats": 0.5, "sixteenths": 2, "display": "1/8", "aliases": ["8th"]},
    "quarter": {"beats": 1.0, "sixteenths": 4, "display": "1/4", "aliases": []},
    "half": {"beats": 2.0, "sixteenths": 8, "display": "1/2", "aliases": []},
    "whole": {"beats": 4.0, "sixteenths": 16, "display": "1 bar", "aliases": []},
}

# Derived lookups from DURATION_MAP
DURATION_BEATS = {name: d["beats"] for name, d in DURATION_MAP.items()}
DURATION_SIXTEENTHS_TO_DISPLAY = {
    d["sixteenths"]: d["display"] for d in DURATION_MAP.values()
}
DURATION_KEYWORDS = {name: name for name in DURATION_MAP}
for name, d in DURATION_MAP.items():
    for alias in d["aliases"]:
        DURATION_KEYWORDS[alias] = name
DURATION_BEATS_TO_NAME = {d["beats"]: name.title() for name, d in DURATION_MAP.items()}

# Interval names (semitones 0-11 relative to root)
INTERVAL_NAMES = [
    "Root",
    "m2",
    "M2",
    "m3",
    "M3",
    "P4",
    "Tritone",
    "P5",
    "m6",
    "M6",
    "m7",
    "M7",
]

_model_info_cache: ModelInfo | None = None

# What ``use_thinking=False`` sends: the provider's official "no reasoning"
# setting, or the model's lowest effort when reasoning cannot be turned off.
THINKING_OFF_MODES = ("disabled", "lowest_effort")

# Model-specific ``thinking`` types that turn reasoning off in place of the
# standard "disabled" type. Add a value here before using it in metadata.
THINKING_OFF_TYPES = ("between_tools",)

# Batch history identifies the prompt revision independently of its filename.
VARIATION_PROMPT_VERSION = "variation_gen_v2"


def _validate_model_info(model_info: dict[str, Any]) -> None:
    """Validate invariants for packaged, selectable cloud-model metadata."""
    models_by_provider = model_info.get("models")
    if not isinstance(models_by_provider, dict):
        raise ValueError("model metadata must contain a 'models' object")

    expected_rate_limit_fields = {"RPM", "TPM", "RPD"}
    for provider, models in models_by_provider.items():
        if not isinstance(models, dict):
            raise ValueError(f"model metadata for {provider} must be an object")

        for model, model_config in models.items():
            rate_limits = model_config.get("rate_limits")
            model_label = f"{provider}/{model}"
            always_on_adaptive_thinking = model_config.get(
                "always_on_adaptive_thinking", False
            )
            if not isinstance(always_on_adaptive_thinking, bool):
                raise ValueError(
                    f"{model_label} always_on_adaptive_thinking must be a boolean"
                )
            fixed_temperature = model_config.get("thinking_fixed_temperature")
            if fixed_temperature is not None and (
                isinstance(fixed_temperature, bool)
                or not isinstance(fixed_temperature, (int, float))
                or fixed_temperature < 0
            ):
                raise ValueError(
                    f"{model_label} thinking_fixed_temperature must be a "
                    "non-negative number or null"
                )
            temperature_supported = model_config.get("temperature_supported", True)
            if not isinstance(temperature_supported, bool):
                raise ValueError(
                    f"{model_label} temperature_supported must be a boolean"
                )
            if "extended_thinking" in model_config and not isinstance(
                model_config["extended_thinking"], bool
            ):
                raise ValueError(f"{model_label} extended_thinking must be a boolean")
            if fixed_temperature is not None and not temperature_supported:
                raise ValueError(
                    f"{model_label} cannot set thinking_fixed_temperature when "
                    "temperature_supported is false"
                )
            thinking_off = model_config.get("thinking_off")
            if model_config.get("extended_thinking"):
                if thinking_off not in THINKING_OFF_MODES:
                    raise ValueError(
                        f"{model_label} thinking_off must be one of: "
                        f"{', '.join(THINKING_OFF_MODES)}"
                    )
            elif thinking_off is not None:
                raise ValueError(
                    f"{model_label} thinking_off requires extended_thinking"
                )
            if not isinstance(rate_limits, dict):
                raise ValueError(f"{model_label} must define rate_limits")
            if set(rate_limits) != expected_rate_limit_fields:
                raise ValueError(
                    f"{model_label} rate_limits must contain exactly RPM, TPM, and RPD"
                )

            for field in ("RPM", "TPM", "RPD"):
                value = rate_limits[field]
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, int) or value <= 0
                ):
                    raise ValueError(
                        f"{model_label} {field} must be a positive integer or null"
                    )

            # These fields form the public metadata contract consumed by routing
            # and provider cost calculations.
            if "extended_thinking" not in model_config:
                raise ValueError(f"{model_label} extended_thinking must be a boolean")
            max_tokens = model_config.get("max_tokens")
            if (
                isinstance(max_tokens, bool)
                or not isinstance(max_tokens, int)
                or max_tokens <= 0
            ):
                raise ValueError(f"{model_label} max_tokens must be a positive integer")
            effort_options = model_config.get("effort_options", [])
            if not isinstance(effort_options, list) or not all(
                isinstance(effort, str) for effort in effort_options
            ):
                raise ValueError(
                    f"{model_label} effort_options must be a list of strings"
                )
            for field in ("max_thinking_budget", "min_thinking_budget"):
                if field not in model_config:
                    continue
                value = model_config[field]
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"{model_label} {field} must be an integer")
            if (
                "thinking_off_type" in model_config
                and model_config["thinking_off_type"] not in THINKING_OFF_TYPES
            ):
                raise ValueError(
                    f"{model_label} thinking_off_type must be one of: "
                    f"{', '.join(THINKING_OFF_TYPES)}"
                )
            cost = model_config.get("cost")
            if not isinstance(cost, dict) or not all(
                isinstance(cost.get(field), (int, float))
                and not isinstance(cost.get(field), bool)
                for field in ("input", "output")
            ):
                raise ValueError(
                    f"{model_label} cost must include numeric input and output"
                )
            for field, value in cost.items():
                if field == "cache":
                    if not isinstance(value, dict) or not all(
                        isinstance(rate, (int, float)) and not isinstance(rate, bool)
                        for rate in value.values()
                    ):
                        raise ValueError(f"{model_label} cache costs must be numeric")
                elif not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"{model_label} {field} cost must be numeric")


def get_model_info() -> ModelInfo:
    """Load, validate, and cache packaged model metadata."""
    # A module-level cache keeps packaged metadata loading to one read per process.
    global _model_info_cache  # noqa: PLW0603

    if _model_info_cache is None:
        model_info_resource = resources.files("conductor_core.resources").joinpath(
            "model_list.json"
        )
        with model_info_resource.open("r", encoding="utf-8") as model_file:
            model_info = json.load(model_file)
        _validate_model_info(model_info)
        _model_info_cache = cast(ModelInfo, model_info)

    return deepcopy(_model_info_cache)


def get_loop_prompt(bars: int = 4) -> str:
    """Load the packaged loop generation prompt for a loop of ``bars`` bars."""
    prompt_resource = (
        resources.files("conductor_core.resources")
        .joinpath("prompts")
        .joinpath("loop_gen.txt")
    )
    with prompt_resource.open("r", encoding="utf-8") as prompt_file:
        prompt = prompt_file.read()
    if bars != 4:
        prompt = prompt.replace("bar 4", f"bar {bars}")
        prompt = prompt.replace("four bars", f"{bars} bars")
    return prompt


def get_variation_prompt(bars: int = 4) -> str:
    """Load the packaged variation prompt for loops of ``bars`` bars."""
    prompt_resource = (
        resources.files("conductor_core.resources")
        .joinpath("prompts")
        .joinpath("variation_gen.txt")
    )
    with prompt_resource.open("r", encoding="utf-8") as prompt_file:
        prompt = prompt_file.read()
    if bars != 4:
        last_bar = '"Bar_4": {"num": 4, "notes": [Note, ...], "chords": [Chord, ...]}'
        later_bars = (last_bar.replace("4", str(n)) for n in range(4, bars + 1))
        prompt = prompt.replace(last_bar, ", ".join(later_bars))
        prompt = prompt.replace(
            "four bars named Bar_1 through Bar_4, with matching bar numbers 1 through 4",
            f"{bars} bars named Bar_1 through Bar_{bars}, with matching bar numbers "
            f"1 through {bars}",
        )
        prompt = prompt.replace("bar 4", f"bar {bars}")
        prompt = prompt.replace("four-bar loop", f"{bars}-bar loop")
    return prompt


def split_reported_cache_tokens(
    total_tokens: int | None, cached_tokens: int | None
) -> tuple[int, int]:
    """Return uncached and cached token counts from provider-reported usage.

    Cache savings should come from actual provider usage fields, not estimated
    cache behavior. Malformed negative values are ignored, and cached tokens are
    capped to the reported total so input-token costs cannot go negative.
    """
    total = max(total_tokens or 0, 0)
    cached = min(max(cached_tokens or 0, 0), total)
    return total - cached, cached


def pitch_class_to_note(pc: int) -> str:
    """Convert a pitch class integer (0-11) to a note name.

    Args:
        pc (int): Pitch class (0 = C, 1 = C#, ..., 11 = B).

    Returns:
        str: Note name string (sharp spelling).
    """
    return NOTE_NAMES[pc % 12]


def _clean_pitch_name(name: str) -> str:
    """Normalize a pitch name to the ASCII spelling used by ``base_midi_numbers``.

    Strips whitespace and maps unicode accidentals and ``x`` (double sharp) to
    ``#``/``b`` so ``"C𝄪"``, ``"Cx"``, and ``"C##"`` all resolve the same way.
    """
    return (
        name.strip()
        .replace("♯", "#")
        .replace("♭", "b")
        .replace("𝄪", "##")
        .replace("x", "##")
        .replace("𝄫", "bb")
    )


def note_name_to_pitch_class(name: str) -> int:
    """Convert a note name to its pitch class using base_midi_numbers.

    Supports ASCII and unicode sharps/flats, double sharps, etc.

    Args:
        name (str): Note name (e.g. "C", "F#", "Eb", "G##", "Cx", "D𝄫").

    Returns:
        int: Pitch class (0-11).

    Raises:
        ValueError: If the note name is not recognized.
    """
    pc = base_midi_numbers.get(_clean_pitch_name(name))
    if pc is None:
        raise ValueError(f"Unrecognized note name: {name}")
    return pc % 12


def pitch_class_to_interval(pc: int, root_pc: int) -> str:
    """Convert a pitch class to an interval name relative to a root.

    Args:
        pc (int): Pitch class of the note.
        root_pc (int): Pitch class of the root note.

    Returns:
        str: Interval name (e.g. "m3", "P5").
    """
    semitones = (pc - root_pc) % 12
    return INTERVAL_NAMES[semitones]


def beats_to_duration_name(beats: float) -> str:
    """Convert a beat ratio to a human-readable duration name.

    Args:
        beats (float): Duration in beats (e.g. 0.25, 0.5, 1.0, 2.0, 4.0).

    Returns:
        str: Duration name (e.g. "Sixteenth", "Quarter") or "{beats} beats" for
            non-standard values.
    """
    name = DURATION_BEATS_TO_NAME.get(beats)
    if name:
        return name
    return f"{beats} beats"


def scale(scale_letter: str, scale_mode: str) -> list[str]:
    """Returns all the possible notes of a scale given the scale letter and mode.

    Args:
        scale_letter (str): The letter of the scale.
        scale_mode (str): A ``SCALE_INTERVALS`` mode, "major" or "minor",
            matched case-insensitively like ``GenerationRequest``.

    Returns:
        list[str]: A list of note names in the scale.

    Raises:
        ValueError: If the scale letter or mode is invalid.
    """
    # Find the starting pitch class of the scale letter
    start_index = None
    for i, enharmonics in enumerate(ENHARMONIC_NOTE_NAMES):
        if scale_letter in enharmonics:
            start_index = i
            break
    if start_index is None:
        raise ValueError(f"Invalid scale letter: {scale_letter}")

    intervals = SCALE_INTERVALS.get(scale_mode.lower())
    if intervals is None:
        raise ValueError(f"Invalid scale mode: {scale_mode}")

    return [
        note
        for interval in intervals
        for note in ENHARMONIC_NOTE_NAMES[(start_index + interval) % 12]
    ]


_NATURAL_PITCH_CLASSES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_LETTERS = "CDEFGAB"
_FLAT_NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def spell_scale(root: str, scale_mode: str) -> list[str]:
    """Return one readable note name per scale degree.

    Each degree uses its own letter (D major: D, E, F#, G, A, B, C#). When
    that would need a double sharp or double flat, an unusual root is first
    respelled to its common name (Fb major is spelled as E major). If the
    scale still needs doubles, it falls back to single accidentals in the
    root's direction (D# major: D#, F, G, G#, A#, C, D), because models tend
    to drop one accidental from doubles.

    Args:
        root (str): A note name accepted by ``GenerationRequest.key``.
        scale_mode (str): A ``SCALE_INTERVALS`` mode, matched case-insensitively.

    Raises:
        ValueError: If the root or mode is invalid.
    """
    intervals = SCALE_INTERVALS.get(scale_mode.lower())
    if intervals is None:
        raise ValueError(f"Invalid scale mode: {scale_mode}")
    root = _clean_pitch_name(root)
    root_pc = note_name_to_pitch_class(root)
    names = _FLAT_NOTE_NAMES if "b" in root[1:] else NOTE_NAMES

    for candidate in (root, names[root_pc]):
        start = _LETTERS.index(candidate[0])
        spelled = []
        for degree, interval in enumerate(intervals):
            letter = _LETTERS[(start + degree) % 7]
            offset = (root_pc + interval - _NATURAL_PITCH_CLASSES[letter] + 6) % 12 - 6
            spelled.append(letter + ("#" * offset if offset > 0 else "b" * -offset))
        if not any("##" in note or "bb" in note for note in spelled):
            return spelled

    return [names[(root_pc + interval) % 12] for interval in intervals]


_NUMERALS = ("I", "II", "III", "IV", "V", "VI", "VII")
# Semitones from a triad's root to its third and fifth
_TRIAD_QUALITIES = {
    (4, 7): ChordQuality.MAJOR,
    (3, 7): ChordQuality.MINOR,
    (3, 6): ChordQuality.DIMINISHED,
}


def spell_triads(root: str, scale_mode: str) -> list[str]:
    """Return each scale degree's triad as ``"<numeral> = <root> <quality>"``.

    Triads stack scale thirds (D major: I = D major, ii = E minor, ...).
    Numerals are uppercase for major triads and lowercase for minor and
    diminished ones. Root names come from ``spell_scale``.

    Args:
        root (str): A note name accepted by ``GenerationRequest.key``.
        scale_mode (str): A ``SCALE_INTERVALS`` mode, matched case-insensitively.

    Raises:
        ValueError: If the root or mode is invalid.
    """
    notes = spell_scale(root, scale_mode)
    intervals = SCALE_INTERVALS[scale_mode.lower()]
    triads = []
    for degree, (numeral, note) in enumerate(zip(_NUMERALS, notes, strict=True)):
        third, fifth = (
            (intervals[(degree + step) % 7] - intervals[degree]) % 12 for step in (2, 4)
        )
        quality = _TRIAD_QUALITIES[third, fifth]
        label = numeral if third == 4 else numeral.lower()
        triads.append(f"{label} = {note} {quality}")
    return triads


def calculate_midi_number(note: Note) -> int:
    """Calculates the MIDI number for a given note.

    Args:
        note (Note Object): The note object that holds the pitch and octave of the note.

    Returns:
        int: A MIDI number that corresponds to the note.
    """
    return pitch_to_midi_number(note.pitch, note.octave)


def pitch_to_midi_number(pitch: str, octave: int) -> int:
    """Resolve a spelled pitch before range checks or whole-chord octave shifts."""
    cleaned_pitch = _clean_pitch_name(pitch)
    if cleaned_pitch not in base_midi_numbers:
        raise ValueError(f"Unrecognized note name: {pitch}")
    base_number = base_midi_numbers[cleaned_pitch]
    return base_number + ((octave + 1) * 12)


def midi_number_to_name_and_octave(midi_number: int) -> tuple[str, int]:
    """Converts a MIDI number to a note name and octave.

    Args:
        midi_number (int): The MIDI number to convert.

    Returns:
        note_name (str): The note name corresponding to the MIDI number.
        octave (int): The octave of the note corresponding to the MIDI number.
    """
    octave = midi_number // 12 - 1
    return pitch_class_to_note(midi_number), octave


def midi_to_note_name(midi_numbers: list[int]) -> list[str]:
    """Converts a list of MIDI numbers to a list of note names.

    Args:
        midi_numbers (list[int]): A list of MIDI numbers to convert.

    Returns:
        midi_names (list[str]): A list of note names corresponding to the MIDI numbers.
    """
    return [f"{pitch_class_to_note(n)}{n // 12 - 1}" for n in midi_numbers]


def save_messages_to_json(
    messages: Sequence[Mapping[str, JsonValue]], filename: str | PathLike[str]
) -> None:
    """Save messages to a JSON file.

    Args:
        messages (list[dict]): Message payloads to serialize.
        filename (str): Output filename, with or without a ``.json`` suffix.
    """
    base_filename = filename if str(filename).endswith(".json") else f"{filename}.json"
    with open(base_filename, "w", encoding="utf-8") as json_file:
        json.dump(messages, json_file, indent=4)
