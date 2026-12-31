"""Scales, triads, durations, and packaged prompts.

Consumers also import pitch helpers and model metadata from here, so this module
re-exports them with ``name as name`` imports. Their code belongs in ``pitch`` and
``model_registry``.
"""

import json
from collections.abc import Mapping, Sequence
from importlib import resources
from os import PathLike

from pydantic import JsonValue
from typing_extensions import TypedDict

from conductor_core.chords import ChordQuality
from conductor_core.model_registry import THINKING_OFF_MODES as THINKING_OFF_MODES
from conductor_core.model_registry import THINKING_OFF_TYPES as THINKING_OFF_TYPES
from conductor_core.model_registry import ModelConfig as ModelConfig
from conductor_core.model_registry import ModelCost as ModelCost
from conductor_core.model_registry import ModelInfo as ModelInfo
from conductor_core.model_registry import RateLimits as RateLimits
from conductor_core.model_registry import get_model_info as get_model_info
from conductor_core.models import Note
from conductor_core.pitch import ENHARMONIC_NOTE_NAMES as ENHARMONIC_NOTE_NAMES
from conductor_core.pitch import NOTE_NAMES as NOTE_NAMES
from conductor_core.pitch import _clean_pitch_name
from conductor_core.pitch import base_midi_numbers as base_midi_numbers
from conductor_core.pitch import (
    midi_number_to_name_and_octave as midi_number_to_name_and_octave,
)
from conductor_core.pitch import note_name_to_pitch_class as note_name_to_pitch_class
from conductor_core.pitch import pitch_class_to_note as pitch_class_to_note
from conductor_core.pitch import pitch_to_midi_number as pitch_to_midi_number


class DurationDefinition(TypedDict):
    beats: float
    sixteenths: int
    display: str
    aliases: list[str]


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

# Batch history identifies the prompt revision independently of its filename.
VARIATION_PROMPT_VERSION = "variation_gen_v3"


def get_loop_prompt() -> str:
    """Load the packaged default loop generation prompt."""
    prompt_resource = (
        resources.files("conductor_core.resources")
        .joinpath("prompts")
        .joinpath("loop_gen.txt")
    )
    with prompt_resource.open("r", encoding="utf-8") as prompt_file:
        return prompt_file.read()


def get_variation_prompt() -> str:
    """Load the packaged default variation generation prompt."""
    prompt_resource = (
        resources.files("conductor_core.resources")
        .joinpath("prompts")
        .joinpath("variation_gen.txt")
    )
    with prompt_resource.open("r", encoding="utf-8") as prompt_file:
        return prompt_file.read()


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
        messages: Message mappings to serialize.
        filename (str): Output filename, with or without a ``.json`` suffix.
    """
    base_filename = filename if str(filename).endswith(".json") else f"{filename}.json"
    payload = json.dumps([dict(message) for message in messages], indent=4)
    with open(base_filename, "w", encoding="utf-8") as json_file:
        json_file.write(payload)
