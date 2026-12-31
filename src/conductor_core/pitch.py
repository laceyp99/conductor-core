"""Pitch names, spellings, and MIDI numbers.

This module imports nothing from Core, so ``models``, ``chords``, and ``music``
can all use it without import cycles.
"""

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
