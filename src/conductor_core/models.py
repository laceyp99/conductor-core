"""Models used to generate MIDI information."""

import warnings
from collections.abc import Callable
from enum import IntEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SIXTEENTHS_PER_BAR = 16
BARS_PER_LOOP = 4
SIXTEENTHS_PER_LOOP = SIXTEENTHS_PER_BAR * BARS_PER_LOOP

# Durations are deliberately a different vocabulary from positions.  A note may
# start only within its bar (1-16), but it may sustain for any part of the
# four-bar loop (1-64).
_DURATION_SIXTEENTH_NAMES = (
    "ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN "
    "FOURTEEN FIFTEEN SIXTEEN SEVENTEEN EIGHTEEN NINETEEN TWENTY TWENTY_ONE "
    "TWENTY_TWO TWENTY_THREE TWENTY_FOUR TWENTY_FIVE TWENTY_SIX TWENTY_SEVEN "
    "TWENTY_EIGHT TWENTY_NINE THIRTY THIRTY_ONE THIRTY_TWO THIRTY_THREE "
    "THIRTY_FOUR THIRTY_FIVE THIRTY_SIX THIRTY_SEVEN THIRTY_EIGHT THIRTY_NINE "
    "FORTY FORTY_ONE FORTY_TWO FORTY_THREE FORTY_FOUR FORTY_FIVE FORTY_SIX "
    "FORTY_SEVEN FORTY_EIGHT FORTY_NINE FIFTY FIFTY_ONE FIFTY_TWO FIFTY_THREE "
    "FIFTY_FOUR FIFTY_FIVE FIFTY_SIX FIFTY_SEVEN FIFTY_EIGHT FIFTY_NINE SIXTY "
    "SIXTY_ONE SIXTY_TWO SIXTY_THREE SIXTY_FOUR"
)


# Sixteenth Note Objects
class SixteenthNote(IntEnum):
    ONE = 1
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    ELEVEN = 11
    TWELVE = 12
    THIRTEEN = 13
    FOURTEEN = 14
    FIFTEEN = 15
    SIXTEEN = 16


DurationSixteenth = IntEnum(
    "DurationSixteenth",
    _DURATION_SIXTEENTH_NAMES,
    start=1,
)


# Time Information Objects
class TimeInformation(BaseModel):
    start_beat: SixteenthNote = Field(
        ...,
        description="First attack within this bar, in sixteenths (1-16, one-based).",
    )
    duration: DurationSixteenth = Field(
        ...,
        description="Duration in sixteenth notes (1-64 for the four-bar loop).",
    )


# Note Objects
def _validate_midi_pitch(note: "Note") -> "Note":
    """Ensure a pitch and octave identify an encodable MIDI note."""
    from conductor_core.music import calculate_midi_number

    midi_number = calculate_midi_number(note)
    if not 0 <= midi_number <= 127:
        raise ValueError(
            f"Pitch {note.pitch}{note.octave} maps to MIDI note {midi_number}; "
            "expected a value from 0 to 127"
        )
    return note


class Note(BaseModel):
    pitch: str = Field(
        ...,
        description=(
            'Pitch name including any accidental (e.g. "C", "F#", "Bb", "E#"). '
            "Do not include the octave number"
        ),
    )
    octave: int = Field(
        ...,
        strict=True,
        ge=-2,
        le=9,
        description=(
            "Scientific pitch octave from -2 through 9; the exact MIDI range "
            "depends on the pitch spelling"
        ),
    )
    velocity: int = Field(
        ...,
        strict=True,
        ge=1,
        le=127,
        description="Note-on velocity (1-127)",
    )
    time: TimeInformation

    @model_validator(mode="after")
    def validate_midi_pitch(self) -> "Note":
        return _validate_midi_pitch(self)


_CHORD_INTERVALS = {
    "5": (0, 7),
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "7": (0, 4, 7, 10),
    "maj9": (0, 4, 7, 11, 14),
    "min9": (0, 3, 7, 10, 14),
}
_DROPS = {"closed": (), "drop_2": (2,), "drop_3": (3,), "drop_2_4": (2, 4)}
_MIN_VOICES = {"closed": 2, "drop_2": 3, "drop_3": 4, "drop_2_4": 4}


class Chord(BaseModel):
    """A harmonic group with a shared release. Use individual notes for independent lines."""

    model_config = ConfigDict(extra="forbid")

    root: str = Field(description="Root pitch name without octave, e.g. Eb")
    octave: int = Field(strict=True, ge=-2, le=9)
    quality: Literal[
        "5",
        "major",
        "minor",
        "dim",
        "aug",
        "sus2",
        "sus4",
        "maj7",
        "min7",
        "7",
        "maj9",
        "min9",
    ]
    voicing: Literal["closed", "drop_2", "drop_3", "drop_2_4"] = Field(
        description="Drop voices counted from the top. Drop 2 needs 3 voices, other drops need 4."
    )
    performance: Literal["block", "roll_up", "roll_down", "bass_first"]
    spacing: int = Field(
        strict=True,
        ge=1,
        le=4,
        description="Sixteenths between attacks, ignored for block",
    )
    velocity: int = Field(strict=True, ge=1, le=127)
    velocity_profile: Literal[
        "uniform", "top_heavy", "bottom_heavy", "outer_accent", "inner_accent"
    ]
    time: TimeInformation = Field(description="From first attack to common release")

    @field_validator("root")
    @classmethod
    def validate_root(cls, value: str) -> str:
        from conductor_core.music import note_name_to_pitch_class

        note_name_to_pitch_class(value)
        return value

    def _velocity_at(self, index: int, count: int) -> int:
        offset = 0
        if self.velocity_profile in ("top_heavy", "bottom_heavy"):
            offset = 24 * index // (count - 1) - 12
            if self.velocity_profile == "bottom_heavy":
                offset = -offset
        elif count > 2 and self.velocity_profile in ("outer_accent", "inner_accent"):
            offset = 12 if index in (0, count - 1) else -12
            if self.velocity_profile == "inner_accent":
                offset = -offset
        return min(127, max(1, self.velocity + offset))

    def expand(self) -> list[Note]:
        """Return attacks in time order. Use Loop.expanded_notes for cross-bar rolls."""
        messages: list[str] = []
        attacks = self._expand(None, messages.append)
        _warn(messages)
        return _within_bar(attacks, 1)

    def _expand(
        self, bar: int | None, report: Callable[[str], None]
    ) -> list[tuple[int, Note]]:
        from conductor_core.music import (
            midi_number_to_name_and_octave,
            pitch_to_midi_number,
        )

        def correct(message: str) -> None:
            location = f"Bar {bar}, " if bar is not None else ""
            report(
                f"{location}step {self.time.start_beat.value}, "
                f"{self.root}{self.octave} {self.quality}: {message}"
            )

        root = pitch_to_midi_number(self.root, self.octave)
        pitches = [root + step for step in _CHORD_INTERVALS[self.quality]]
        count = len(pitches)
        if count < _MIN_VOICES[self.voicing]:
            correct(f"{self.voicing} needs more voices, using closed")
        else:
            for position in _DROPS[self.voicing]:
                pitches[-position] -= 12
            pitches.sort()

        shift = 0
        while pitches[0] + shift < 0:
            shift += 12
        while pitches[-1] + shift > 127:
            shift -= 12
        if shift:
            correct(f"shifted {shift // 12:+d} octave(s)")

        # Groups are indexed by ascending pitch, even for descending rolls.
        groups = list(range(count))
        if self.performance == "block":
            groups = [0] * count
        elif self.performance == "roll_down":
            groups.reverse()
        elif self.performance == "bass_first":
            groups = [0] + [1] * (count - 1)
        spacing = self.spacing
        if last_group := max(groups):
            spacing = min(spacing, (self.time.duration - 1) // last_group)
            if spacing < self.spacing:
                correct(
                    f"reduced spacing to {spacing}"
                    if spacing
                    else "too short, using block"
                )

        result = []
        for index, pitch in enumerate(pitches):
            delay = groups[index] * spacing
            carry, beat = divmod(self.time.start_beat - 1 + delay, SIXTEENTHS_PER_BAR)
            name, octave = midi_number_to_name_and_octave(pitch + shift)
            note = Note(
                pitch=name,
                octave=octave,
                velocity=self._velocity_at(index, count),
                time=TimeInformation(
                    start_beat=SixteenthNote(beat + 1),
                    duration=DurationSixteenth(self.time.duration - delay),
                ),
            )
            result.append(((1 if bar is None else bar) + carry, note))
        return result


def _warn(messages: list[str]) -> None:
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=3)


def _within_bar(attacks: list[tuple[int, Note]], number: int) -> list[Note]:
    if any(bar != number for bar, _ in attacks):
        raise ValueError(
            "For attacks crossing a bar boundary, use Loop.expanded_notes()"
        )
    return sorted((note for _, note in attacks), key=lambda n: n.time.start_beat)


# Bar Objects
class Bar(BaseModel):
    # Request both lists from providers while accepting historical notes-only bars.
    model_config = ConfigDict(
        json_schema_extra={"required": ["num", "chords", "notes"]}
    )

    num: int = Field(..., description="Number of the bar (e.g. 1-4)")
    chords: list[Chord] = Field(
        default_factory=list, description="Harmonic groups starting in this bar"
    )
    notes: list[Note] = Field(
        description="Individual notes such as melody, bass or arpeggios"
    )

    def expanded_notes(self) -> list[Note]:
        """Combine individual and chord notes when all attacks fit within this bar."""
        messages: list[str] = []
        attacks = self._expand(self.num, messages.append)
        _warn(messages)
        return _within_bar(attacks, self.num)

    def _expand(
        self, bar: int, report: Callable[[str], None]
    ) -> list[tuple[int, Note]]:
        attacks = [(bar, note) for note in self.notes]
        for chord in self.chords:
            attacks.extend(chord._expand(bar, report))
        return attacks


# Loop Objects
def _validate_loop_note_boundaries(loop: "Loop") -> "Loop":
    """Reject notes and chords that sustain beyond the four-bar loop."""
    for bar_index in range(BARS_PER_LOOP):
        bar = getattr(loop, f"Bar_{bar_index + 1}")
        for event in (*bar.notes, *bar.chords):
            start = event.time.start_beat
            duration = event.time.duration
            if (
                bar_index * SIXTEENTHS_PER_BAR + (start - 1) + duration
                > SIXTEENTHS_PER_LOOP
            ):
                raise ValueError(
                    f"{type(event).__name__} duration extends beyond the four-bar loop boundary. "
                    "Shorten the duration or start earlier."
                )
    return loop


class Loop(BaseModel):
    Bar_1: Bar = Field(..., description="The first bar of the four bar loop")
    Bar_2: Bar = Field(..., description="The second bar of the four bar loop")
    Bar_3: Bar = Field(..., description="The third bar of the four bar loop")
    Bar_4: Bar = Field(..., description="The fourth bar of the four bar loop")

    @model_validator(mode="after")
    def validate_note_boundaries(self) -> "Loop":
        return _validate_loop_note_boundaries(self)

    def expanded_notes(
        self, *, on_warning: Callable[[str], None] | None = None
    ) -> list[tuple[int, Note]]:
        """Return (one-based bar, note) pairs in chronological order, including rolled attacks."""
        messages: list[str] = []
        report = messages.append if on_warning is None else on_warning
        attacks = []
        for number, bar in enumerate(
            (self.Bar_1, self.Bar_2, self.Bar_3, self.Bar_4), 1
        ):
            attacks.extend(bar._expand(number, report))
        _warn(messages)
        return sorted(
            attacks,
            key=lambda item: (item[0], item[1].time.start_beat),
        )
