"""Models used to generate MIDI information."""

import json
from collections.abc import Callable
from enum import IntEnum
from typing import Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from conductor_core._warnings import WarningCollector
from conductor_core.chords import ChordQuality, _expand_chord

SIXTEENTHS_PER_BAR = 16
BARS_PER_LOOP = 4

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


class Chord(BaseModel):
    """A harmonic group with a shared release. Use individual notes for independent lines."""

    model_config = ConfigDict(extra="forbid")

    root: str = Field(description="Root pitch name without octave, e.g. Eb")
    octave: int = Field(strict=True, ge=-2, le=9)
    quality: ChordQuality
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

    def expand(self) -> list[Note]:
        """Return attacks in time order. Use Loop.expanded_notes for cross-bar rolls."""
        collector = WarningCollector()
        attacks = _expand_chord(self, None, collector)
        collector.emit()
        return _within_bar(attacks, 1)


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
        collector = WarningCollector()
        attacks = self._expand(self.num, collector)
        collector.emit()
        return _within_bar(attacks, self.num)

    def _expand(self, bar: int, collector: WarningCollector) -> list[tuple[int, Note]]:
        attacks = [(bar, note) for note in self.notes]
        for chord in self.chords:
            # An in-place edit can bypass validation, including on nested timing.
            try:
                checked = Chord.model_validate(chord.model_dump(warnings=False))
            except ValidationError as exc:
                error = exc.errors(include_input=False)[0]
                field = ".".join(map(str, error["loc"]))
                step = getattr(getattr(chord, "time", None), "start_beat", None)
                collector.drop(
                    f"Dropped chord with invalid {field}: {error['msg']}", bar, step
                )
                continue
            attacks.extend(_expand_chord(checked, bar, collector))
        return attacks


# Loop Objects
_BAR_COUNT_WORDS = {4: "four", 8: "eight", 16: "sixteen"}


def _validate_loop_note_boundaries(loop: "Loop") -> "Loop":
    """Reject notes and chords that sustain beyond the end of the loop."""
    for bar_index, bar in enumerate(loop.bars):
        for event in (*bar.notes, *bar.chords):
            start = event.time.start_beat
            duration = event.time.duration
            if (
                bar_index * SIXTEENTHS_PER_BAR + (start - 1) + duration
                > loop.bar_count * SIXTEENTHS_PER_BAR
            ):
                raise ValueError(
                    f"{type(event).__name__} duration extends beyond the "
                    f"{_BAR_COUNT_WORDS[loop.bar_count]}-bar loop boundary. "
                    "Shorten the duration or start earlier."
                )
    return loop


class Loop(BaseModel):
    bar_count: ClassVar[int] = BARS_PER_LOOP

    Bar_1: Bar = Field(..., description="The first bar of the four bar loop")
    Bar_2: Bar = Field(..., description="The second bar of the four bar loop")
    Bar_3: Bar = Field(..., description="The third bar of the four bar loop")
    Bar_4: Bar = Field(..., description="The fourth bar of the four bar loop")

    @property
    def bars(self) -> tuple[Bar, ...]:
        """Return every bar in order."""
        return tuple(
            getattr(self, f"Bar_{number}") for number in range(1, self.bar_count + 1)
        )

    @model_validator(mode="after")
    def validate_note_boundaries(self) -> "Loop":
        return _validate_loop_note_boundaries(self)

    def expanded_notes(
        self, *, on_warning: Callable[[str], None] | None = None
    ) -> list[tuple[int, Note]]:
        """Return (one-based bar, note) pairs in chronological order, including rolled attacks."""
        collector = WarningCollector()
        attacks = self._expand(collector)
        collector.emit(on_warning)
        return attacks

    def _expand(self, collector: WarningCollector) -> list[tuple[int, Note]]:
        attacks = []
        for number, bar in enumerate(self.bars, 1):
            attacks.extend(bar._expand(number, collector))
        return sorted(
            attacks,
            key=lambda item: (item[0], item[1].time.start_beat),
        )


def _describe_length(schema: dict[str, Any], bars: int) -> dict[str, Any]:
    """Replace the four-bar wording in a schema that contains a longer loop."""
    return json.loads(
        json.dumps(schema)
        .replace("four bar loop", f"{_BAR_COUNT_WORDS[bars]} bar loop")
        .replace("(e.g. 1-4)", f"(e.g. 1-{bars})")
        .replace("1-64 for the four-bar loop", "1-64, at most four bars")
    )


class _LongLoop(Loop):
    """Base for longer loops. A single note still lasts at most four bars."""

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
        """Describe this length to the model instead of the inherited four bars."""
        return _describe_length(
            super().model_json_schema(*args, **kwargs), cls.bar_count
        )


class Loop8(_LongLoop):
    bar_count: ClassVar[int] = 8

    Bar_5: Bar = Field(..., description="The fifth bar of the four bar loop")
    Bar_6: Bar = Field(..., description="The sixth bar of the four bar loop")
    Bar_7: Bar = Field(..., description="The seventh bar of the four bar loop")
    Bar_8: Bar = Field(..., description="The eighth bar of the four bar loop")


class Loop16(Loop8):
    bar_count: ClassVar[int] = 16

    Bar_9: Bar = Field(..., description="The ninth bar of the four bar loop")
    Bar_10: Bar = Field(..., description="The tenth bar of the four bar loop")
    Bar_11: Bar = Field(..., description="The eleventh bar of the four bar loop")
    Bar_12: Bar = Field(..., description="The twelfth bar of the four bar loop")
    Bar_13: Bar = Field(..., description="The thirteenth bar of the four bar loop")
    Bar_14: Bar = Field(..., description="The fourteenth bar of the four bar loop")
    Bar_15: Bar = Field(..., description="The fifteenth bar of the four bar loop")
    Bar_16: Bar = Field(..., description="The sixteenth bar of the four bar loop")


LoopBars = Literal[4, 8, 16]
LOOP_TYPES: dict[LoopBars, type[Loop]] = {4: Loop, 8: Loop8, 16: Loop16}
