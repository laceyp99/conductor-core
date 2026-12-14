"""Chord vocabulary and deterministic voicing, timing and dynamics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from conductor_core._warnings import WarningCollector

if TYPE_CHECKING:
    from conductor_core.models import Chord, Note


class ChordQuality(StrEnum):
    POWER = "5"
    MAJOR = "major"
    MINOR = "minor"
    DIMINISHED = "dim"
    AUGMENTED = "aug"
    SUS2 = "sus2"
    SUS4 = "sus4"
    MAJOR_SEVENTH = "maj7"
    MINOR_SEVENTH = "min7"
    DOMINANT_SEVENTH = "7"
    MAJOR_NINTH = "maj9"
    MINOR_NINTH = "min9"


_INTERVALS: dict[ChordQuality, tuple[int, ...]] = {
    ChordQuality.POWER: (0, 7),
    ChordQuality.MAJOR: (0, 4, 7),
    ChordQuality.MINOR: (0, 3, 7),
    ChordQuality.DIMINISHED: (0, 3, 6),
    ChordQuality.AUGMENTED: (0, 4, 8),
    ChordQuality.SUS2: (0, 2, 7),
    ChordQuality.SUS4: (0, 5, 7),
    ChordQuality.MAJOR_SEVENTH: (0, 4, 7, 11),
    ChordQuality.MINOR_SEVENTH: (0, 3, 7, 10),
    ChordQuality.DOMINANT_SEVENTH: (0, 4, 7, 10),
    ChordQuality.MAJOR_NINTH: (0, 4, 7, 11, 14),
    ChordQuality.MINOR_NINTH: (0, 3, 7, 10, 14),
}


@dataclass(frozen=True)
class _VoicingRule:
    minimum_voices: int
    drops: tuple[int, ...]


_VOICINGS = {
    "closed": _VoicingRule(2, ()),
    "drop_2": _VoicingRule(3, (2,)),
    "drop_3": _VoicingRule(4, (3,)),
    "drop_2_4": _VoicingRule(4, (2, 4)),
}


def _velocity_at(chord: Chord, index: int, count: int) -> int:
    offset = 0
    if chord.velocity_profile in ("top_heavy", "bottom_heavy"):
        offset = 24 * index // (count - 1) - 12
        if chord.velocity_profile == "bottom_heavy":
            offset = -offset
    elif count > 2 and chord.velocity_profile in ("outer_accent", "inner_accent"):
        offset = 12 if index in (0, count - 1) else -12
        if chord.velocity_profile == "inner_accent":
            offset = -offset
    return min(127, max(1, chord.velocity + offset))


def _pitches(chord: Chord, correct: Callable[[str, str], None]) -> list[int]:
    from conductor_core.music import pitch_to_midi_number

    root = pitch_to_midi_number(chord.root, chord.octave)
    pitches = [root + step for step in _INTERVALS[chord.quality]]
    rule = _VOICINGS[chord.voicing]
    if len(pitches) < rule.minimum_voices:
        correct("Voicing fallbacks", f"{chord.voicing} needs more voices, using closed")
    else:
        for position in rule.drops:
            pitches[-position] -= 12
        pitches.sort()

    shift = 0
    while pitches[0] + shift < 0:
        shift += 12
    while pitches[-1] + shift > 127:
        shift -= 12
    if shift:
        correct("Octave shifts", f"shifted {shift // 12:+d} octave(s)")
    return [pitch + shift for pitch in pitches]


def _delays(chord: Chord, count: int, correct: Callable[[str, str], None]) -> list[int]:
    """Return attack delays in ascending pitch order, even for descending rolls."""
    if chord.performance == "block":
        return [0] * count
    groups = list(range(count))
    if chord.performance == "roll_down":
        groups.reverse()
    elif chord.performance == "bass_first":
        groups = [0] + [1] * (count - 1)

    spacing = min(chord.spacing, (chord.time.duration - 1) // max(groups))
    if spacing == 0:
        correct("Block fallbacks", "too short, using block")
    elif spacing < chord.spacing:
        correct(
            "Spacing reductions", f"reduced spacing from {chord.spacing} to {spacing}"
        )
    return [group * spacing for group in groups]


def _expand_chord(
    chord: Chord, bar: int | None, collector: WarningCollector
) -> list[tuple[int, Note]]:
    from conductor_core.models import (
        SIXTEENTHS_PER_BAR,
        DurationSixteenth,
        Note,
        SixteenthNote,
        TimeInformation,
    )
    from conductor_core.music import midi_number_to_name_and_octave

    def correct(category: str, message: str) -> None:
        location = f"Bar {bar}, " if bar is not None else ""
        collector.record(
            category,
            f"{chord.root}{chord.octave} {chord.quality}: {message}",
            f"{location}step {chord.time.start_beat.value}",
        )

    pitches = _pitches(chord, correct)
    delays = _delays(chord, len(pitches), correct)
    result = []
    for index, (pitch, delay) in enumerate(zip(pitches, delays, strict=True)):
        carry, beat = divmod(chord.time.start_beat - 1 + delay, SIXTEENTHS_PER_BAR)
        name, octave = midi_number_to_name_and_octave(pitch)
        note = Note(
            pitch=name,
            octave=octave,
            velocity=_velocity_at(chord, index, len(pitches)),
            time=TimeInformation(
                start_beat=SixteenthNote(beat + 1),
                duration=DurationSixteenth(chord.time.duration - delay),
            ),
        )
        result.append(((1 if bar is None else bar) + carry, note))
    return result
