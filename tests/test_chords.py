"""Chord voicing, performance, and single-track MIDI export."""

import warnings

import pytest
from mido import MidiFile
from pydantic import ValidationError

from conductor_core.chords import ChordQuality
from conductor_core.midi import loop_to_midi, midi_to_loop
from conductor_core.models import Chord, Loop, Note
from conductor_core.music import calculate_midi_number
from conductor_core.providers._variations import VariationCollection


def chord(**changes: object) -> Chord:
    return Chord.model_validate(
        {
            "root": "C",
            "octave": 4,
            "quality": "major",
            "voicing": "closed",
            "performance": "block",
            "spacing": 1,
            "velocity": 90,
            "velocity_profile": "uniform",
            "time": {"start_beat": 1, "duration": 16},
            **changes,
        }
    )


def pitches(notes: list[Note]) -> list[int]:
    return [calculate_midi_number(note) for note in notes]


@pytest.mark.parametrize("quality", ChordQuality)
def test_every_quality_expands_from_its_wire_value(quality: ChordQuality):
    notes = chord(quality=quality.value).expand()
    assert len(notes) >= 2
    assert pitches(notes)[0] == 60


@pytest.mark.parametrize(
    ("quality", "voicing", "expected"),
    [
        ("5", "closed", [60, 67]),
        ("minor", "drop_2", [51, 60, 67]),
        ("dim", "closed", [60, 63, 66]),
        ("aug", "closed", [60, 64, 68]),
        ("sus2", "closed", [60, 62, 67]),
        ("sus4", "closed", [60, 65, 67]),
        ("maj7", "drop_3", [52, 60, 67, 71]),
        ("min7", "drop_2_4", [48, 55, 63, 70]),
        ("7", "closed", [60, 64, 67, 70]),
        ("min9", "closed", [60, 63, 67, 70, 74]),
    ],
)
def test_voicings(quality: str, voicing: str, expected: list[int]) -> None:
    assert pitches(chord(quality=quality, voicing=voicing).expand()) == expected


@pytest.mark.parametrize(
    ("changes", "expected", "message"),
    [
        ({"octave": 9, "quality": "maj9"}, [108, 112, 115, 119, 122], "-1 octave"),
        ({"octave": -1, "voicing": "drop_2"}, [4, 12, 19], "[+]1 octave"),
        ({"quality": "5", "voicing": "drop_2"}, [60, 67], "closed"),
        ({"voicing": "drop_3"}, [60, 64, 67], "closed"),
        ({"voicing": "drop_2_4"}, [60, 64, 67], "closed"),
    ],
)
def test_pitch_correction(
    changes: dict[str, object], expected: list[int], message: str
) -> None:
    with pytest.warns(UserWarning, match=message):
        notes = chord(**changes).expand()
    assert pitches(notes) == expected


@pytest.mark.parametrize(
    ("duration", "starts", "message"),
    [(6, [1, 3, 5], "spacing"), (2, [1, 1, 1], "block")],
)
def test_roll_fits_common_release(
    duration: int, starts: list[int], message: str
) -> None:
    roll = chord(
        performance="roll_up", spacing=4, time={"start_beat": 1, "duration": duration}
    )
    with pytest.warns(UserWarning, match=message):
        notes = roll.expand()
    assert pitches(notes) == [60, 64, 67]
    assert [n.time.start_beat for n in notes] == starts
    assert {n.time.start_beat + n.time.duration for n in notes} == {1 + duration}


@pytest.mark.parametrize(
    ("profile", "velocity", "expected"),
    [
        ("bottom_heavy", 120, [127, 124, 116, 108]),
        ("inner_accent", 10, [1, 22, 22, 1]),
        ("outer_accent", 90, [102, 78, 78, 102]),
    ],
)
def test_bass_first_after_drop(
    profile: str, velocity: int, expected: list[int]
) -> None:
    notes = chord(
        quality="7",
        voicing="drop_2",
        performance="bass_first",
        spacing=3,
        velocity_profile=profile,
        velocity=velocity,
    ).expand()
    assert pitches(notes) == [55, 60, 64, 70]
    assert [n.time.start_beat for n in notes] == [1, 4, 4, 4]
    assert [n.velocity for n in notes] == expected


@pytest.mark.parametrize("profile", ["inner_accent", "outer_accent"])
def test_two_voices_uniform(profile: str) -> None:
    notes = chord(quality="5", velocity_profile=profile).expand()
    assert [n.velocity for n in notes] == [90, 90]


def test_cross_bar_roll_keeps_velocity_by_pitch_and_orders_attacks(
    loop_factory, note_factory
):
    roll = chord(
        performance="roll_down",
        spacing=2,
        velocity_profile="top_heavy",
        time={"start_beat": 16, "duration": 6},
    )
    melody = note_factory(pitch="A", start_beat=3, duration=1)
    loop = loop_factory(bars=[[], [melody], [], []])
    loop.Bar_1.chords.append(roll)
    with pytest.raises(ValueError, match="expanded_notes"):
        roll.expand()
    with pytest.raises(ValueError, match="expanded_notes"):
        loop.Bar_1.expanded_notes()
    assert [
        (bar, calculate_midi_number(n), n.time.start_beat, n.time.duration, n.velocity)
        for bar, n in loop.expanded_notes()
    ] == [(1, 67, 16, 6, 102), (2, 64, 2, 4, 90), (2, 69, 3, 1, 96), (2, 60, 4, 2, 78)]


def test_reject_invalid_root_before_rendering():
    with pytest.raises(ValidationError, match="root"):
        chord(root="H")


@pytest.mark.parametrize(
    "edit", [{"root": "H"}, {"quality": "bad"}, {"voicing": "bad"}]
)
def test_midi_skips_only_the_invalid_edited_chord(loop_factory, note_factory, edit):
    loop = loop_factory(bars=[[note_factory(pitch="A")], [], [], []])
    loop.Bar_1.chords.extend([chord().model_copy(update=edit), chord()])
    midi = MidiFile()
    (warning,) = loop_to_midi(midi, loop)
    assert "Dropped chord" in warning
    assert "bar 1, step 1" in warning
    assert next(iter(edit)) in warning
    assert sorted(m.note for m in midi.tracks[0] if m.type == "note_on") == [
        60,
        64,
        67,
        69,
    ]


def test_chord_release_beyond_loop_rejected(sample_loop):
    sample_loop.Bar_4.chords.append(chord(time={"start_beat": 16, "duration": 2}))
    with pytest.raises(ValidationError, match="loop boundary"):
        Loop.model_validate(sample_loop.model_dump())


@pytest.mark.parametrize("contract", [Loop, VariationCollection])
def test_generation_requires_both_lists(contract):
    required = contract.model_json_schema()["$defs"]["Bar"]["required"]
    assert {"num", "chords", "notes"} <= set(required)


def test_historical_notes_only_loop_loads_and_renders(sample_loop, midi_builder):
    data = sample_loop.model_dump()
    for bar in data.values():
        bar.pop("chords")
    restored = Loop.model_validate(data)
    assert restored == sample_loop
    assert midi_to_loop(midi_builder(restored)) == sample_loop


def test_midi_combines_roles_and_cleans_retriggers_without_mutation(
    loop_factory, note_factory, tmp_path
):
    melody = note_factory(pitch="G", start_beat=5, duration=2)
    loop = loop_factory(bars=[[melody], [], [], []])
    loop.Bar_1.chords.append(chord(root="Eb"))
    original = loop.model_copy(deep=True)
    assert pitches(loop.Bar_1.expanded_notes()) == [63, 67, 70, 67]

    midi = MidiFile()
    warnings = loop_to_midi(midi, loop)
    assert warnings
    assert loop == original
    assert len(midi.tracks) == 1
    path = tmp_path / "mixed.mid"
    midi.save(path)
    imported = midi_to_loop(path)
    assert imported.Bar_1.chords == []
    assert sorted(
        (calculate_midi_number(n), n.time.start_beat, n.time.duration, n.velocity)
        for n in imported.Bar_1.notes
    ) == [(63, 1, 16, 90), (67, 1, 4, 90), (67, 5, 2, 96), (70, 1, 16, 90)]


def test_midi_records_the_same_correction_as_bar_expansion(loop_factory):
    loop = loop_factory(bars=[[], [], [], []])
    loop.Bar_2.chords.append(chord(octave=9, quality="maj9"))
    with pytest.warns(UserWarning, match="Bar 2.*-1 octave") as caught:
        loop.Bar_2.expanded_notes()
    assert loop_to_midi(MidiFile(), loop) == [str(caught[0].message)]


def test_corrections_group_by_category_across_chords_and_bars(loop_factory):
    loop = loop_factory(bars=[[], [], [], []])
    for bar, start in [(loop.Bar_1, 1), (loop.Bar_1, 9), (loop.Bar_3, 5)]:
        bar.chords.append(
            chord(
                voicing="drop_3",
                performance="roll_up",
                spacing=4,
                time={"start_beat": start, "duration": 4},
            )
        )

    with pytest.warns(UserWarning, match="^step 1") as caught:
        loop.Bar_1.chords[0].expand()
    assert len(caught) == 2
    assert any("using closed" in str(w.message) for w in caught)
    assert any("reduced spacing" in str(w.message) for w in caught)

    locations = ["Bar 1, step 1", "Bar 1, step 9", "Bar 3, step 5"]

    def grouped_messages(expand, count):
        with pytest.warns(UserWarning, match="Bar 1, step 1") as caught:
            expand()
        messages = [str(w.message) for w in caught]
        assert len(messages) == 2
        assert any(f"Voicing fallbacks ({count})" in msg for msg in messages)
        assert any(f"Spacing reductions ({count})" in msg for msg in messages)
        for message in messages:
            assert all(location in message for location in locations[:count])
        return sorted(messages)

    grouped_messages(loop.Bar_1.expanded_notes, 2)
    expected = grouped_messages(loop.expanded_notes, 3)
    reported: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loop.expanded_notes(on_warning=reported.append)
        exported = loop_to_midi(MidiFile(), loop)
    assert sorted(reported) == expected == sorted(exported)


def test_expansion_warnings_identify_the_caller_and_available_bar(loop_factory):
    loop = loop_factory(bars=[[], [], [], []])
    high = chord(octave=9, quality="maj9")
    loop.Bar_2.chords.append(high)
    for expand, location in (
        (high.expand, "^step 1"),
        (loop.Bar_2.expanded_notes, "^Bar 2, step 1"),
        (loop.expanded_notes, "^Bar 2, step 1"),
    ):
        with pytest.warns(UserWarning, match=location) as caught:
            expand()
        assert caught[0].filename == __file__


@pytest.mark.parametrize("start", [13, 14])
def test_midi_drops_late_attacks_after_editing_final_bar(loop_factory, start):
    loop = loop_factory(bars=[[], [], [], []])
    loop.Bar_4.chords.append(
        chord(
            performance="roll_up", spacing=2, time={"start_beat": start, "duration": 16}
        )
    )
    midi = MidiFile()
    warnings = loop_to_midi(midi, loop)
    assert any("Dropped" in message for message in warnings)
    assert [(m.type, m.note) for m in midi.tracks[0] if not m.is_meta] == [
        ("note_on", 60),
        ("note_on", 64),
        ("note_off", 60),
        ("note_off", 64),
    ]
    assert sum(m.time for m in midi.tracks[0]) == 16 * midi.ticks_per_beat
