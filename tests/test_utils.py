import json
from collections import UserDict

import pytest
from pydantic import JsonValue

from conductor_core import music as utils


def test_message_export_accepts_mappings_and_preserves_file_on_encoding_error(tmp_path):
    path = tmp_path / "messages.json"
    utils.save_messages_to_json([UserDict(content="hello")], path)
    assert json.loads(path.read_text()) == [{"content": "hello"}]

    previous = path.read_bytes()
    circular: list[JsonValue] = []
    circular.append(circular)
    with pytest.raises(ValueError, match="Circular reference"):
        utils.save_messages_to_json([{"content": circular}], path)
    assert path.read_bytes() == previous


@pytest.mark.parametrize(
    ("pitch_class", "expected_note"),
    [
        (0, "C"),
        (12, "C"),
        (-1, "B"),
        (25, "C#"),
    ],
)
def test_pitch_class_to_note_wraps_chromatic_values(pitch_class, expected_note):
    assert utils.pitch_class_to_note(pitch_class) == expected_note


@pytest.mark.parametrize(
    ("name", "expected_pitch_class"),
    [
        ("C", 0),
        ("C#", 1),
        ("Db", 1),
        ("G♭", 6),
        ("Cb", 11),
        ("B#", 0),
        ("Cx", 2),
        ("C𝄪", 2),
        ("D𝄫", 0),
        (" F# ", 6),
    ],
)
def test_note_name_to_pitch_class_supports_enharmonics(name, expected_pitch_class):
    assert utils.note_name_to_pitch_class(name) == expected_pitch_class


def test_note_name_to_pitch_class_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unrecognized note name"):
        utils.note_name_to_pitch_class("H")


@pytest.mark.parametrize(
    ("pitch_class", "root_pitch_class", "expected_interval"),
    [
        (0, 0, "Root"),
        (4, 0, "M3"),
        (11, 4, "P5"),
        (0, 11, "m2"),
    ],
)
def test_pitch_class_to_interval_uses_wrapped_distance(
    pitch_class,
    root_pitch_class,
    expected_interval,
):
    assert (
        utils.pitch_class_to_interval(pitch_class, root_pitch_class)
        == expected_interval
    )


@pytest.mark.parametrize(
    ("beats", "expected"),
    [
        (0.25, "Sixteenth"),
        (1.0, "Quarter"),
        (4.0, "Whole"),
        (1.5, "1.5 beats"),
    ],
)
def test_beats_to_duration_name_formats_standard_and_nonstandard_lengths(
    beats, expected
):
    assert utils.beats_to_duration_name(beats) == expected


def test_split_reported_cache_tokens_uses_reported_counts():
    assert utils.split_reported_cache_tokens(1000, 400) == (600, 400)


def test_split_reported_cache_tokens_clamps_malformed_counts():
    assert utils.split_reported_cache_tokens(100, 150) == (0, 100)
    assert utils.split_reported_cache_tokens(100, -20) == (100, 0)


def test_scale_returns_expected_note_family_for_c_major():
    scale_notes = utils.scale("C", "major")

    for note_name in ["C", "D", "E", "F", "G", "A", "B"]:
        assert note_name in scale_notes


@pytest.mark.parametrize(
    ("root", "mode", "expected"),
    [
        ("D", "major", "D E F# G A B C#"),
        ("F", "minor", "F G Ab Bb C Db Eb"),
        ("F#", "Major", "F# G# A# B C# D# E#"),
        ("Gb", "major", "Gb Ab Bb Cb Db Eb F"),
        # One letter per degree would need double sharps or flats here.
        ("D#", "major", "D# F G G# A# C D"),
        # Unusual roots are respelled before falling back.
        ("Fb", "major", "E F# G# A B C# D#"),
        ("Ebb", "major", "D E F# G A B C#"),
        ("E#", "major", "F G A Bb C D E"),
    ],
)
def test_spell_scale_uses_readable_single_accidentals(root, mode, expected):
    assert utils.spell_scale(root, mode) == expected.split()


@pytest.mark.parametrize(
    ("root", "mode", "expected"),
    [
        (
            "D",
            "Major",
            "I = D major, ii = E minor, iii = F# minor, IV = G major, "
            "V = A major, vi = B minor, vii = C# dim",
        ),
        (
            "Bb",
            "minor",
            "i = Bb minor, ii = C dim, III = Db major, iv = Eb minor, "
            "v = F minor, VI = Gb major, VII = Ab major",
        ),
        # Roots reuse spell_scale's single-accidental fallback.
        (
            "D#",
            "major",
            "I = D# major, ii = F minor, iii = G minor, IV = G# major, "
            "V = A# major, vi = C minor, vii = D dim",
        ),
    ],
)
def test_spell_triads_labels_each_degree(root, mode, expected):
    assert ", ".join(utils.spell_triads(root, mode)) == expected


def test_spell_scale_never_needs_double_accidentals_for_accepted_keys():
    for root in (note for names in utils.ENHARMONIC_NOTE_NAMES for note in names):
        for mode, intervals in utils.SCALE_INTERVALS.items():
            notes = utils.spell_scale(root, mode)
            root_pc = utils.note_name_to_pitch_class(root)
            assert [utils.note_name_to_pitch_class(n) for n in notes] == [
                (root_pc + interval) % 12 for interval in intervals
            ]
            assert not any("##" in n or "bb" in n for n in notes), (root, mode)


@pytest.mark.parametrize("mode", ["Major", "MAJOR", "Minor"])
def test_scale_accepts_modes_case_insensitively_like_generation_request(mode):
    assert utils.scale("C", mode) == utils.scale("C", mode.lower())


def test_scale_rejects_invalid_root_and_mode():
    with pytest.raises(ValueError, match="Invalid scale letter"):
        utils.scale("H", "major")

    with pytest.raises(ValueError, match="Invalid scale mode"):
        utils.scale("C", "dorian")


def test_advertised_enharmonic_spellings_convert_to_midi(note_factory):
    for pitch_class_notes in utils.ENHARMONIC_NOTE_NAMES:
        for pitch in pitch_class_notes:
            note = note_factory(pitch=pitch)

            assert isinstance(utils.calculate_midi_number(note), int)


@pytest.mark.parametrize(
    ("pitch", "octave", "expected_midi_number"),
    [
        pytest.param("C", 4, 60, id="middle-c"),
        pytest.param("F♯", 3, 54, id="unicode-f-sharp"),
        pytest.param("A♭", 4, 68, id="unicode-a-flat"),
        pytest.param("C♯", 4, 61, id="unicode-c-sharp"),
        pytest.param("Dbb", 4, 60, id="d-double-flat"),
        pytest.param("Ebb", 4, 62, id="e-double-flat"),
        pytest.param("Fbb", 4, 63, id="f-double-flat"),
        pytest.param("Gbb", 4, 65, id="g-double-flat"),
        pytest.param("Abb", 4, 67, id="a-double-flat"),
        pytest.param("Bbb", 4, 69, id="b-double-flat"),
        pytest.param("Cb", 4, 59, id="previous-octave-c-flat"),
        pytest.param("C♭", 4, 59, id="previous-octave-unicode-c-flat"),
        pytest.param("Cbb", 4, 58, id="previous-octave-c-double-flat"),
        pytest.param("C𝄫", 4, 58, id="previous-octave-unicode-c-double-flat"),
        pytest.param("B#", 4, 72, id="next-octave-b-sharp"),
        pytest.param("B♯", 4, 72, id="next-octave-unicode-b-sharp"),
        pytest.param("B##", 4, 73, id="next-octave-b-double-sharp"),
        pytest.param("B𝄪", 4, 73, id="next-octave-unicode-b-double-sharp"),
    ],
)
def test_calculate_midi_number_from_pitch_and_octave(
    note_factory,
    pitch,
    octave,
    expected_midi_number,
):
    note = note_factory(pitch=pitch, octave=octave)

    assert utils.calculate_midi_number(note) == expected_midi_number


def test_calculate_midi_number_rejects_unknown_pitch_names(note_factory):
    note = note_factory().model_copy(update={"pitch": "H"})

    with pytest.raises(ValueError, match="Unrecognized note name"):
        utils.calculate_midi_number(note)


@pytest.mark.parametrize(
    ("midi_number", "expected_name", "expected_octave"),
    [
        (60, "C", 4),
        (61, "C#", 4),
        (73, "C#", 5),
    ],
)
def test_midi_number_to_name_and_octave_returns_canonical_name_and_octave(
    midi_number,
    expected_name,
    expected_octave,
):
    note_name, octave = utils.midi_number_to_name_and_octave(midi_number)

    assert note_name == expected_name
    assert octave == expected_octave


def test_midi_to_note_name_accepts_plain_python_lists():
    assert utils.midi_to_note_name([60, 61, 73]) == ["C4", "C#4", "C#5"]


@pytest.mark.parametrize("filename", ["messages", "messages.json"])
def test_save_messages_to_json_normalizes_suffix_and_round_trips_utf8(
    tmp_path, filename
):
    output_path = tmp_path / filename
    messages = [{"content": "Lydian ♯4 and “quotes”"}]
    expected_path = (
        output_path
        if output_path.suffix == ".json"
        else output_path.with_suffix(".json")
    )

    utils.save_messages_to_json(messages, output_path)

    assert expected_path.exists()
    assert json.loads(expected_path.read_text(encoding="utf-8")) == messages
    assert (tmp_path / "messages.json.json").exists() is False
