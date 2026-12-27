import pytest
from mido import Message, MetaMessage, MidiFile, MidiTrack

from conductor_core.midi import loop_to_midi, midi_to_loop
from conductor_core.models import Loop


def _write_midi(path, *tracks, ticks_per_beat=480, midi_type=1):
    midi = MidiFile(type=midi_type, ticks_per_beat=ticks_per_beat)
    midi.tracks.extend(MidiTrack(messages) for messages in tracks)
    midi.save(path)
    return path


def _note_events_with_absolute_times(midi):
    events = []
    absolute_time = 0
    for msg in midi.tracks[0]:
        absolute_time += msg.time
        if msg.type != "end_of_track":
            events.append((msg.type, msg.note, absolute_time))
    return events


@pytest.mark.parametrize("duration", [0, -1])
def test_edited_invalid_duration_cannot_leave_a_hanging_note(sample_loop, duration):
    sample_loop.Bar_1.notes[0].time.duration = duration
    midi = MidiFile()
    warnings = loop_to_midi(midi, sample_loop)
    assert any("invalid duration" in warning for warning in warnings)
    assert [msg.note for msg in midi.tracks[0] if msg.type == "note_on"] == [64, 67, 71]


def test_loop_to_midi_orders_note_off_before_note_on_at_same_tick(
    loop_factory, note_factory
):
    loop = loop_factory(
        bars=[
            [
                note_factory(pitch="C", start_beat=1, duration=4),
                note_factory(pitch="E", start_beat=5, duration=4),
            ],
            [],
            [],
            [],
        ]
    )
    midi = MidiFile(ticks_per_beat=480)

    loop_to_midi(midi, loop)

    messages = [msg for msg in midi.tracks[0] if msg.type != "end_of_track"]

    assert [(msg.type, msg.note, msg.time) for msg in messages] == [
        ("note_on", 60, 0),
        ("note_off", 60, 480),
        ("note_on", 64, 0),
        ("note_off", 64, 480),
    ]


@pytest.mark.parametrize(
    ("first_duration", "second_duration"),
    [(12, 4), (8, 8)],
    ids=["nested", "crossing"],
)
def test_loop_to_midi_shortens_same_pitch_overlaps_without_mutating_loop(
    loop_factory, note_factory, first_duration, second_duration
):
    loop = loop_factory(
        bars=[
            [
                note_factory(start_beat=1, duration=first_duration, velocity=80),
                note_factory(start_beat=5, duration=second_duration, velocity=110),
            ],
            [],
            [],
            [],
        ]
    )
    original = loop.model_dump()
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)

    assert _note_events_with_absolute_times(midi) == [
        ("note_on", 60, 0),
        ("note_off", 60, 480),
        ("note_on", 60, 480),
        ("note_off", 60, (4 + second_duration) * 120),
    ]
    assert loop.model_dump() == original
    assert len(warnings) == 1
    assert "shortened 1" in warnings[0].lower()
    assert "consolidated" not in warnings[0].lower()
    assert "Original Loop unchanged" in warnings[0]
    assert {msg.channel for msg in midi.tracks[0] if not msg.is_meta} == {0}


def test_loop_to_midi_cleans_cross_bar_overlap_and_round_trips(
    tmp_path, loop_factory, note_factory
):
    loop = loop_factory(
        bars=[
            [note_factory(start_beat=15, duration=8, velocity=70)],
            [note_factory(start_beat=2, duration=4, velocity=115)],
            [],
            [],
        ]
    )
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)
    path = tmp_path / "cleaned-cross-bar.mid"
    midi.save(path)
    imported = midi_to_loop(str(path))

    assert _note_events_with_absolute_times(midi) == [
        ("note_on", 60, 1680),
        ("note_off", 60, 2040),
        ("note_on", 60, 2040),
        ("note_off", 60, 2520),
    ]
    assert len(warnings) == 1
    assert "shortened 1" in warnings[0].lower()
    assert [
        (note.time.start_beat, note.time.duration, note.velocity)
        for bar in [imported.Bar_1, imported.Bar_2]
        for note in bar.notes
    ] == [
        (15, 3, 70),
        (2, 4, 115),
    ]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("later_start", [None, 5])
def test_loop_to_midi_consolidates_enharmonics_by_velocity_then_duration(
    tmp_path, loop_factory, note_factory, reverse, later_start
):
    notes = [
        note_factory(pitch="C#", duration=12, velocity=80),
        note_factory(pitch="Db", duration=4, velocity=110),
        note_factory(pitch="C#", duration=8, velocity=110),
        note_factory(pitch="Db", duration=8, velocity=110),
    ]
    if later_start is not None:
        notes.append(
            note_factory(pitch="C#", start_beat=later_start, duration=4, velocity=90)
        )
    if reverse:
        notes.reverse()
    loop = loop_factory(bars=[notes, [], [], []])
    original = loop.model_dump()
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)
    path = tmp_path / "consolidated.mid"
    midi.save(path)
    imported = midi_to_loop(str(path))

    expected = [(1, 8, 110)] if later_start is None else [(1, 4, 110), (5, 4, 90)]
    assert [
        (note.time.start_beat, note.time.duration, note.velocity)
        for note in imported.Bar_1.notes
    ] == expected
    assert loop.model_dump() == original
    expected_changes = ["consolidated 3"]
    if later_start is not None:
        expected_changes.append("shortened 1")
    for message, change in zip(sorted(warnings), expected_changes, strict=True):
        assert message.lower().startswith(change)
        assert "Original Loop unchanged" in message


@pytest.mark.parametrize("second_pitch", ["C", "E"])
def test_loop_to_midi_preserves_touching_notes_and_different_pitch_overlaps(
    loop_factory, note_factory, second_pitch
):
    second_start = 5 if second_pitch == "C" else 3
    loop = loop_factory(
        bars=[
            [
                note_factory(start_beat=1, duration=4),
                note_factory(pitch=second_pitch, start_beat=second_start, duration=4),
            ],
            [],
            [],
            [],
        ]
    )
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)

    assert warnings == []
    expected = (
        [
            ("note_on", 60, 0),
            ("note_off", 60, 480),
            ("note_on", 60, 480),
            ("note_off", 60, 960),
        ]
        if second_pitch == "C"
        else [
            ("note_on", 60, 0),
            ("note_on", 64, 240),
            ("note_off", 60, 480),
            ("note_off", 64, 720),
        ]
    )
    assert _note_events_with_absolute_times(midi) == expected


def test_loop_to_midi_clamps_out_of_range_velocity(loop_factory, note_factory):
    note = note_factory(pitch="C", start_beat=1, duration=4).model_copy(
        update={"velocity": 200}
    )
    loop = loop_factory(
        bars=[
            [note],
            [],
            [],
            [],
        ]
    )
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)

    note_messages = [msg for msg in midi.tracks[0] if msg.type != "end_of_track"]

    assert [msg.velocity for msg in note_messages] == [127, 127]
    assert warnings == ["Clamped velocity for MIDI note C4 from 200 to 127."]


def test_midi_groups_velocity_clamps_but_identifies_each_dropped_note(
    loop_factory, note_factory
):
    loop = loop_factory(bars=[[], [], [], []])
    for bar, start in [(loop.Bar_1, 3), (loop.Bar_3, 7)]:
        bar.notes.extend(
            [
                note_factory(start_beat=start).model_copy(update={"velocity": 0}),
                note_factory(pitch="E", start_beat=start).model_copy(
                    update={"velocity": 200}
                ),
            ]
        )

    messages = loop_to_midi(MidiFile(), loop)

    assert len(messages) == 3
    dropped = [msg.lower() for msg in messages if "Dropped" in msg]
    assert len(dropped) == 2
    assert any("bar 1, step 3" in msg for msg in dropped)
    assert any("bar 3, step 7" in msg for msg in dropped)
    assert any("Velocity clamps (2)" in msg for msg in messages)


@pytest.mark.parametrize(
    ("pitch", "octave", "midi_number"),
    [("C", -2, -12), ("C", 12, 156)],
)
def test_loop_to_midi_drops_out_of_range_pitch_pairs(
    loop_factory, note_factory, pitch, octave, midi_number
):
    invalid_note = note_factory(pitch=pitch, start_beat=1, duration=4).model_copy(
        update={"octave": octave}
    )
    loop = loop_factory(
        bars=[
            [note_factory(pitch="G", octave=9, start_beat=1, duration=4)],
            [],
            [],
            [],
        ]
    )
    unvalidated_bar = loop.Bar_1.model_copy(
        update={"notes": [invalid_note, loop.Bar_1.notes[0]]}
    )
    loop = loop.model_copy(update={"Bar_1": unvalidated_bar})
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)

    assert _note_events_with_absolute_times(midi) == [
        ("note_on", 127, 0),
        ("note_off", 127, 480),
    ]
    (message,) = warnings
    assert f"Dropped out-of-range MIDI note {pitch}{octave} ({midi_number})" in message
    assert "valid range is 0-127" in message
    assert "bar 1, step 1" in message.lower()


def test_loop_to_midi_drops_non_positive_velocity_pair(loop_factory, note_factory):
    silent_note = note_factory(start_beat=1, duration=4).model_copy(
        update={"velocity": 0}
    )
    loop = loop_factory(bars=[[silent_note], [], [], []])
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)

    assert _note_events_with_absolute_times(midi) == []
    (message,) = warnings
    assert "Dropped MIDI note C4 with non-positive velocity 0" in message
    assert "bar 1, step 1" in message.lower()


def test_loop_to_midi_drops_non_integer_note_number(loop_factory, note_factory):
    invalid_note = note_factory().model_copy(update={"octave": 4.5})
    loop = loop_factory(bars=[[invalid_note], [], [], []])
    midi = MidiFile(ticks_per_beat=480)

    warnings = loop_to_midi(midi, loop)

    assert _note_events_with_absolute_times(midi) == []
    (message,) = warnings
    assert "Dropped MIDI note C4.5 with invalid note number 66.0" in message
    assert "bar 1, step 1" in message.lower()


def test_loop_to_midi_allows_notes_to_cross_early_bar_boundaries(
    loop_factory, note_factory
):
    loop = loop_factory(
        bars=[
            [note_factory(pitch="C", start_beat=16, duration=4)],
            [],
            [],
            [],
        ]
    )
    midi = MidiFile(ticks_per_beat=480)

    loop_to_midi(midi, loop)

    assert _note_events_with_absolute_times(midi) == [
        ("note_on", 60, 1800),
        ("note_off", 60, 2280),
    ]


def test_loop_to_midi_preserves_note_at_exact_four_bar_boundary(
    loop_factory, note_factory
):
    loop = loop_factory(
        bars=[[], [], [], [note_factory(pitch="C", start_beat=16, duration=1)]]
    )
    midi = MidiFile(ticks_per_beat=480)

    loop_to_midi(midi, loop)

    assert _note_events_with_absolute_times(midi) == [
        ("note_on", 60, 7560),
        ("note_off", 60, 7680),
    ]


@pytest.mark.parametrize("ticks_per_beat", [0, 1, 2, 3, 5, -24])
def test_loop_to_midi_rejects_ppq_without_an_exact_sixteenth_grid(
    sample_loop, ticks_per_beat
):
    midi = MidiFile(ticks_per_beat=ticks_per_beat)

    with pytest.raises(ValueError, match="positive ticks_per_beat divisible by 4"):
        loop_to_midi(midi, sample_loop)

    assert midi.tracks == []


@pytest.mark.parametrize("midi_type", [0, 1])
def test_midi_to_loop_round_trips_integer_timing(sample_loop, midi_builder, midi_type):
    midi_path = midi_builder(sample_loop)
    midi = MidiFile(midi_path)
    midi.type = midi_type
    midi.save(midi_path)

    loop = midi_to_loop(str(midi_path))

    assert isinstance(loop, Loop)
    assert [
        bar.notes[0].pitch for bar in [loop.Bar_1, loop.Bar_2, loop.Bar_3, loop.Bar_4]
    ] == [
        "C",
        "E",
        "G",
        "B",
    ]
    assert all(
        bar.notes[0].time.start_beat == 1
        for bar in [loop.Bar_1, loop.Bar_2, loop.Bar_3, loop.Bar_4]
    )
    assert all(
        bar.notes[0].time.duration == 16
        for bar in [loop.Bar_1, loop.Bar_2, loop.Bar_3, loop.Bar_4]
    )


def test_midi_to_loop_rejects_independent_format_2_patterns(tmp_path):
    tracks = [
        [
            Message("note_on", note=pitch, velocity=80, time=0),
            Message("note_off", note=pitch, time=duration),
        ]
        for pitch, duration in [(60, 480), (64, 960)]
    ]
    path = _write_midi(tmp_path / "patterns.mid", *tracks, midi_type=2)

    with pytest.raises(ValueError, match=r"MIDI format 2.*independent patterns"):
        midi_to_loop(path)


def _on(delta, velocity=96, channel=0):
    return Message("note_on", note=60, time=delta, velocity=velocity, channel=channel)


def _off(delta, channel=0):
    return Message("note_off", note=60, time=delta, velocity=0, channel=channel)


def _two_channels(first_off):
    starts = [_on(0, 80), _on(0, 100, channel=1)]
    return [*starts, _off(120, first_off), _off(360, 1 - first_off)]


def _case(name, tracks, notes, ppq=480, *, ordered=False):
    return pytest.param(ppq, tracks, notes, ordered, id=name)


# Expected notes use (bar, start sixteenth, duration in sixteenths, velocity).
@pytest.mark.parametrize(
    ("ticks_per_beat", "tracks", "expected_notes", "ordered"),
    [
        _case("clip-at-four-bars", [[_on(7560), _off(480)]], [(4, 16, 1, 96)]),
        *[
            _case(
                f"ignore-other-channel-{release.type}",
                [[_on(0), release, _off(360)]],
                [(1, 1, 4, 96)],
            )
            for release in (_off(120, channel=1), _on(120, velocity=0, channel=1))
        ],
        _case(
            "channel-0-off-first", [_two_channels(0)], [(1, 1, 1, 80), (1, 1, 4, 100)]
        ),
        _case(
            "channel-1-off-first", [_two_channels(1)], [(1, 1, 4, 80), (1, 1, 1, 100)]
        ),
        _case(
            "pair-same-channel-overlaps-in-order",
            [[_on(0, 80), _on(120, 100), _off(120), _off(240)]],
            [(1, 1, 2, 80), (1, 2, 3, 100)],
            ordered=True,
        ),
        _case(
            "pair-same-pitch-across-tracks-by-channel",
            [[_on(0, 80), _off(480)], [_on(120, 100, channel=1), _off(240, channel=1)]],
            [(1, 1, 4, 80), (1, 2, 2, 100)],
        ),
        *[
            _case(f"low-ppq-{ppq}", [[_on(4 * ppq), _off(ppq)]], [(2, 1, 4, 96)], ppq)
            for ppq in (1, 2, 3, 5)
        ],
    ],
)
def test_midi_to_loop_note_timing(
    tmp_path, ticks_per_beat, tracks, expected_notes, ordered
):
    path = _write_midi(tmp_path / "notes.mid", *tracks, ticks_per_beat=ticks_per_beat)
    loop = midi_to_loop(str(path))
    bars = (loop.Bar_1, loop.Bar_2, loop.Bar_3, loop.Bar_4)
    notes = [
        (bar_number, note.time.start_beat, note.time.duration, note.velocity)
        for bar_number, bar in enumerate(bars, 1)
        for note in bar.notes
    ]
    if ordered:
        assert notes == expected_notes
    else:
        assert sorted(notes) == sorted(expected_notes)


@pytest.mark.parametrize("ticks_per_beat", [0, -24])
def test_midi_to_loop_rejects_non_ppq_time_divisions(tmp_path, ticks_per_beat):
    path = _write_midi(
        tmp_path / f"division-{ticks_per_beat}.mid", [], ticks_per_beat=ticks_per_beat
    )

    with pytest.raises(ValueError, match="positive PPQ time division"):
        midi_to_loop(str(path))


def test_midi_to_loop_skips_notes_beyond_the_first_four_bars(tmp_path):
    midi_path = _write_midi(
        tmp_path / "fifth_bar.mid",
        [
            Message("note_on", note=60, velocity=96, time=7680),
            Message("note_off", note=60, velocity=96, time=120),
            MetaMessage("end_of_track", time=0),
        ],
    )

    loop = midi_to_loop(str(midi_path))

    assert loop.Bar_1.notes == []
    assert loop.Bar_2.notes == []
    assert loop.Bar_3.notes == []
    assert loop.Bar_4.notes == []


@pytest.mark.parametrize(
    ("ticks", "expected_sixteenths"),
    [
        pytest.param(2040, 17, id="one-sixteenth-past-bar"),
        pytest.param(5760, 48, id="three-full-bars"),
    ],
)
def test_midi_sustain_round_trips_across_bars(tmp_path, ticks, expected_sixteenths):
    source = _write_midi(
        tmp_path / "sustain.mid",
        [
            Message("note_on", note=60, velocity=96, time=0),
            Message("note_off", note=60, velocity=0, time=ticks),
        ],
    )

    loop = midi_to_loop(str(source))
    assert loop.Bar_1.notes[0].time.duration == expected_sixteenths

    exported = MidiFile(ticks_per_beat=480)
    loop_to_midi(exported, loop)

    assert _note_events_with_absolute_times(exported) == [
        ("note_on", 60, 0),
        ("note_off", 60, ticks),
    ]
