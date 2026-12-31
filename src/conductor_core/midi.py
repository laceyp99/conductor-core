"""
This module provides functions to convert between MIDI files and our loop object representation.
It supports converting a loop into MIDI (with proper absolute and delta timing) and parsing a MIDI file into our structured loop objects.
"""

import logging
from os import PathLike

from mido import Message, MetaMessage, MidiFile, MidiTrack, merge_tracks

from conductor_core import models as objects
from conductor_core import music as utils
from conductor_core._warnings import WarningCollector

logger = logging.getLogger(__name__)


def _export_ticks_per_sixteenth(ticks_per_beat: int) -> int:
    """Return an exact sixteenth-note tick size for a target MIDI file."""
    if ticks_per_beat <= 0 or ticks_per_beat % 4:
        raise ValueError(
            "MIDI export requires a positive ticks_per_beat divisible by 4 "
            f"to represent the sixteenth-note grid exactly; got {ticks_per_beat}."
        )
    return ticks_per_beat // 4


def _validate_import_ppq(ticks_per_beat: int) -> None:
    """Reject unsupported SMPTE or invalid MIDI time divisions."""
    if ticks_per_beat <= 0:
        raise ValueError(
            "MIDI import requires a positive PPQ time division; "
            f"SMPTE timing is not supported (ticks_per_beat={ticks_per_beat})."
        )


def loop_to_midi(midi: MidiFile, loop: objects.Loop) -> list[str]:
    """
    Converts a loop object into MIDI format.

    This function schedules all note on/off events with absolute timing, sorts them,
    then computes the delta times required by MIDI format before appending them to a new track.
    Same-pitch overlaps become single-channel retriggers. Simultaneous notes of
    the same pitch keep the highest velocity, then the longest duration. The
    input loop is unchanged; returned warnings include chord adjustments and overlap cleanup.

    Args:
        midi (MidiFile): The MidiFile instance to which the track will be added.
        loop: The loop object containing 4 bars (Bar_1, Bar_2, Bar_3, Bar_4).
    Returns:
        A list of warnings describing notes changed or dropped during export. The
        function also modifies the midi.tracks in place.
    """
    if loop is None:
        raise ValueError("The loop object is None. Ensure it is properly initialized.")
    bars = [getattr(loop, f"Bar_{i}", None) for i in range(1, 5)]
    if any(bar is None for bar in bars):
        raise ValueError(
            "One or more bars in the loop object are None. Ensure all bars are initialized."
        )

    collector = WarningCollector()

    # Create a new track to hold the MIDI messages of the Loop
    track = MidiTrack()
    # Calculated ticks per sixteenth note, based on provided ticks per beat (quarter note).
    ticks_per_sixteenth = _export_ticks_per_sixteenth(midi.ticks_per_beat)
    bar_length = 16 * ticks_per_sixteenth
    final_bar_ticks = 4 * bar_length

    # One retained note per MIDI pitch and absolute start: (end tick, velocity).
    scheduled_notes: dict[tuple[int, int], tuple[int, int]] = {}
    consolidated = 0

    for bar_number, note in loop._expand(collector):
        bar_offset = (bar_number - 1) * bar_length
        start_beat = note.time.start_beat
        try:
            note_num = utils.calculate_midi_number(note)
        except (AttributeError, TypeError, ValueError) as exc:
            warning = f"Dropped note with invalid pitch {getattr(note, 'pitch', None)!r}: {exc}"
            collector.drop(warning, bar_number, start_beat)
            continue

        if type(note_num) is not int:
            warning = (
                f"Dropped MIDI note {note.pitch}{note.octave} with invalid "
                f"note number {note_num!r}."
            )
            collector.drop(warning, bar_number, start_beat)
            continue
        if not 0 <= note_num <= 127:
            warning = (
                f"Dropped out-of-range MIDI note {note.pitch}{note.octave} ({note_num}); "
                "valid range is 0-127."
            )
            collector.drop(warning, bar_number, start_beat)
            continue

        velocity = note.velocity
        if type(velocity) is not int:
            warning = (
                f"Dropped MIDI note {note.pitch}{note.octave} with invalid "
                f"velocity {velocity!r}."
            )
            collector.drop(warning, bar_number, start_beat)
            continue
        if velocity <= 0:
            warning = (
                f"Dropped MIDI note {note.pitch}{note.octave} with non-positive "
                f"velocity {velocity}."
            )
            collector.drop(warning, bar_number, start_beat)
            continue
        if velocity > 127:
            warning = (
                f"Clamped velocity for MIDI note {note.pitch}{note.octave} "
                f"from {velocity} to 127."
            )
            collector.record("Velocity clamps", warning)
            velocity = 127

        duration = note.time.duration
        if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
            collector.drop(
                f"Dropped MIDI note {note_num} with invalid duration {duration!r}.",
                bar_number,
                start_beat,
            )
            continue

        # Convert the note's time information to absolute ticks.
        note_start_tick = bar_offset + (start_beat - 1) * ticks_per_sixteenth
        # An edit after validation can push a rolled attack past the last bar.
        if note_start_tick >= final_bar_ticks:
            collector.drop(
                f"Dropped MIDI note {note_num} starting at or beyond the four-bar loop boundary.",
                bar_number,
                start_beat,
            )
            continue
        note_duration_ticks = duration * ticks_per_sixteenth
        note_end_tick = note_start_tick + note_duration_ticks
        if note_end_tick > final_bar_ticks:
            warning = "Note output was clamped to the four-bar loop boundary."
            collector.record("Duration clamps", warning)
            note_end_tick = final_bar_ticks

        note_key = (note_num, note_start_tick)
        previous = scheduled_notes.get(note_key)
        if previous is not None:
            consolidated += 1
            if (velocity, note_end_tick) <= (previous[1], previous[0]):
                continue
        scheduled_notes[note_key] = (note_end_tick, velocity)

    # Sorting by pitch and start makes each note's next retrigger explicit,
    # including across bars and regardless of the input note order.
    notes = sorted(scheduled_notes.items())
    events = []
    shortened = 0
    for index, ((note_num, note_start_tick), (written_end_tick, velocity)) in enumerate(
        notes
    ):
        note_end_tick = written_end_tick
        if index + 1 < len(notes):
            (next_pitch, next_start), _ = notes[index + 1]
            if next_pitch == note_num and next_start < note_end_tick:
                note_end_tick = next_start
                shortened += 1
        events.append((note_start_tick, "note_on", note_num, velocity))
        events.append((note_end_tick, "note_off", note_num, velocity))

    if shortened:
        collector.record(
            "Retriggers",
            f"Shortened {shortened} note{'s' if shortened != 1 else ''} for same-pitch retriggers. Original Loop unchanged.",
        )
    if consolidated:
        collector.record(
            "Duplicates",
            f"Consolidated {consolidated} simultaneous same-pitch note{'s' if consolidated != 1 else ''}. Original Loop unchanged.",
        )

    # Sort events by time; for equal timestamps, note_off is processed before note_on.
    events.sort(key=lambda ev: (ev[0], 0 if ev[1] == "note_off" else 1))

    # Convert absolute times to delta times for the MIDI messages.
    prev_tick = 0
    # Iterate through the sorted events and create MIDI messages.
    for event_time, event_type, note_num, velocity in events:
        # Calculate the delta time from the previous event.
        delta_time = event_time - prev_tick

        # Create the MIDI message using the delta time.
        msg = Message(event_type, note=note_num, velocity=velocity, time=delta_time)
        # Append the message to the track and update previous tick.
        track.append(msg)
        prev_tick = event_time

    if prev_tick < final_bar_ticks:
        remaining = final_bar_ticks - prev_tick
        track.append(MetaMessage("end_of_track", time=remaining))
    else:
        track.append(MetaMessage("end_of_track", time=0))

    # Append the track to the MIDI file.
    midi.tracks.append(track)
    messages = collector.messages()
    for message in messages:
        logger.warning("[MIDI] %s", message)
    return messages


def midi_to_loop(midi_filename: str | PathLike[str]) -> objects.Loop:
    """
    Converts a MIDI file into a loop object.

    The function merges all tracks, computes absolute timestamps, and then assigns notes to the
    appropriate bar based on their timing (assuming 16 sixteenth notes per bar). MIDI channels
    are used to pair note events correctly, but are not retained in the normalized loop model.

    Args:
        midi_filename (str): The path to the MIDI file.
    Returns:
        A canonical ``Loop`` with numeric timing values.
    Raises:
        ValueError: If the file uses format 2 independent patterns or unsupported timing.
    """
    # Load the MIDI file and set some basic time parameters.
    midi = MidiFile(midi_filename)
    if midi.type == 2:
        raise ValueError(
            "MIDI format 2 is unsupported because its tracks are independent patterns; "
            "extract a pattern into a format 0 or 1 file first."
        )
    ticks_per_beat = midi.ticks_per_beat
    _validate_import_ppq(ticks_per_beat)
    loop_end_tick = objects.BARS_PER_LOOP * 4 * ticks_per_beat

    # Merge all tracks and compute absolute time for each message.
    merged = merge_tracks(midi.tracks)
    absolute_time = 0
    active_notes = {}  # (MIDI channel, note number) -> list of (start_tick, velocity)
    note_events = []  # Collection of tuples: (note_number, start_tick, end_tick, velocity)

    # Iterate through the merged messages to process note events.
    for msg in merged:
        absolute_time += msg.time
        # Handle note_on messages.
        if msg.type == "note_on":
            note_key = (msg.channel, msg.note)
            # If velocity is greater than 0, it's a note_on event.
            if msg.velocity > 0:
                active_notes.setdefault(note_key, []).append(
                    (absolute_time, msg.velocity)
                )
            else:
                # A note_on with velocity 0 signifies note_off.
                # Check if the note is active and remove it from the active notes.
                if active_notes.get(note_key):
                    start_tick, velocity = active_notes[note_key].pop(0)
                    note_events.append((msg.note, start_tick, absolute_time, velocity))
        # Handle note_off messages.
        elif msg.type == "note_off":
            note_key = (msg.channel, msg.note)
            if active_notes.get(note_key):
                # Check if the note is active and remove it from the active notes.
                start_tick, velocity = active_notes[note_key].pop(0)
                note_events.append((msg.note, start_tick, absolute_time, velocity))

    # Create empty bars for the first four bars.
    bars = {0: [], 1: [], 2: [], 3: []}

    # Process each note event and assign it to the appropriate bar.
    for note_number, start_tick, recorded_end_tick, velocity in note_events:
        # The public Loop model is exactly four bars. Preserve sustained notes
        # within that window and clip a MIDI note-off beyond it, matching the
        # export boundary policy. Notes that begin after the window are skipped.
        if start_tick >= loop_end_tick:
            continue
        end_tick = min(recorded_end_tick, loop_end_tick)
        # Determine the sixteenth-note position (1-based indexing).
        start_sixteenth = (start_tick * 4 // ticks_per_beat) + 1
        duration_ticks = (end_tick - start_tick) * 4
        duration_sixteenth = max(
            1, (duration_ticks + ticks_per_beat - 1) // ticks_per_beat
        )

        # Determine the bar (each bar has 16 sixteenth notes).
        bar_index = (start_sixteenth - 1) // 16
        if bar_index < 0 or bar_index > 3:
            continue  # Skip notes outside the first four bars.

        # Compute the relative start within the bar (1-16).
        relative_start = ((start_sixteenth - 1) % 16) + 1

        # Convert the MIDI note number to pitch name and octave.
        pitch_name, octave = utils.midi_number_to_name_and_octave(note_number)

        time_info = objects.TimeInformation(
            start_beat=relative_start, duration=duration_sixteenth
        )
        note_obj = objects.Note(
            pitch=pitch_name, octave=octave, velocity=velocity, time=time_info
        )
        bars[bar_index].append(note_obj)

    # Build the loop object using the processed bars.
    return objects.Loop(
        Bar_1=objects.Bar(num=1, notes=bars[0]),
        Bar_2=objects.Bar(num=2, notes=bars[1]),
        Bar_3=objects.Bar(num=3, notes=bars[2]),
        Bar_4=objects.Bar(num=4, notes=bars[3]),
    )
