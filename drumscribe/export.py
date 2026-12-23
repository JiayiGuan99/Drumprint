"""Score -> MusicXML (drum notation) and Score -> MIDI (General MIDI channel 10)."""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

from .model import (
    CRASH,
    FOOT_INSTRUMENTS,
    HIHAT,
    KICK,
    OPEN_HIHAT,
    RIDE,
    SNARE,
    TOM_HI,
    TOM_LO,
    TOM_MID,
    Score,
)

# inst -> (GM note, display step, display octave, notehead, name)
DRUM_MAP = {
    KICK: (36, "F", 4, None, "Bass Drum"),
    SNARE: (38, "C", 5, None, "Snare"),
    HIHAT: (42, "G", 5, "x", "Closed Hi-Hat"),
    OPEN_HIHAT: (46, "G", 5, "circle-x", "Open Hi-Hat"),
    CRASH: (49, "A", 5, "x", "Crash Cymbal"),
    RIDE: (51, "F", 5, "x", "Ride Cymbal"),
    TOM_HI: (48, "E", 5, None, "High Tom"),
    TOM_MID: (45, "D", 5, None, "Mid Tom"),
    TOM_LO: (43, "A", 4, None, "Floor Tom"),
}

# length in 16ths (with divisions=4) -> (type, dotted)
NOTE_TYPES = {
    16: ("whole", False),
    12: ("half", True),
    8: ("half", False),
    6: ("quarter", True),
    4: ("quarter", False),
    3: ("eighth", True),
    2: ("eighth", False),
    1: ("16th", False),
}


def _fits(start: int, length: int, tpb: int) -> bool:
    """Is a note/rest of `length` ticks starting at `start` (bar-relative) cleanly notated?"""
    if length < tpb:
        return start % tpb + length <= tpb  # stays inside one beat
    if length in (6, 12):
        return start % 8 == 0
    return start % length == 0


def _choose_len(start: int, gap: int, tpb: int) -> int:
    for c in sorted(NOTE_TYPES, reverse=True):
        if c <= gap and _fits(start, c, tpb):
            return c
    return 1


def _rests(start: int, end: int, tpb: int, voice: int) -> list[str]:
    out = []
    while start < end:
        c = _choose_len(start, end - start, tpb)
        typ, dot = NOTE_TYPES[c]
        out.append(
            f"<note><rest/><duration>{c}</duration><voice>{voice}</voice>"
            f"<type>{typ}</type>{'<dot/>' if dot else ''}</note>"
        )
        start += c
    return out


def _voice_xml(events: dict[int, list[str]], tpbar: int, tpb: int, voice: int, stem: str) -> list[str]:
    out: list[str] = []
    ticks = sorted(events)
    cursor = 0
    for i, t in enumerate(ticks):
        out += _rests(cursor, t, tpb, voice)
        nxt = ticks[i + 1] if i + 1 < len(ticks) else tpbar
        c = _choose_len(t, nxt - t, tpb)
        typ, dot = NOTE_TYPES[c]
        for j, inst in enumerate(sorted(events[t], key=lambda s: DRUM_MAP[s][0])):
            gm, step, octave, head, _ = DRUM_MAP[inst]
            out.append(
                "<note>"
                + ("<chord/>" if j else "")
                + f"<unpitched><display-step>{step}</display-step>"
                f"<display-octave>{octave}</display-octave></unpitched>"
                f"<duration>{c}</duration><instrument id=\"P1-I{gm}\"/>"
                f"<voice>{voice}</voice><type>{typ}</type>{'<dot/>' if dot else ''}"
                f"<stem>{stem}</stem>"
                + (f"<notehead>{head}</notehead>" if head else "")
                + "</note>"
            )
        cursor = t + c
    out += _rests(cursor, tpbar, tpb, voice)
    return out


def to_musicxml(score: Score, title: str = "Drums") -> str:
    if score.ticks_per_beat != 4:
        raise ValueError("MusicXML export assumes a 16th-note grid (ticks_per_beat=4)")
    tpb, tpbar = score.ticks_per_beat, score.ticks_per_bar

    bars: dict[int, dict[int, dict[int, list[str]]]] = {}
    for n in score.notes:
        bar, pos = divmod(n.tick, tpbar)
        voice = 2 if n.inst in FOOT_INSTRUMENTS else 1
        bars.setdefault(bar, {1: {}, 2: {}})[voice].setdefault(pos, []).append(n.inst)

    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">',
        '<score-partwise version="4.0">',
        f"<work><work-title>{escape(title)}</work-title></work>",
        '<part-list><score-part id="P1"><part-name>Drums</part-name>',
    ]
    for gm, *_, name in DRUM_MAP.values():
        parts.append(f'<score-instrument id="P1-I{gm}"><instrument-name>{name}</instrument-name></score-instrument>')
    for gm, *_ in DRUM_MAP.values():
        parts.append(
            f'<midi-instrument id="P1-I{gm}"><midi-channel>10</midi-channel>'
            f"<midi-unpitched>{gm + 1}</midi-unpitched></midi-instrument>"
        )
    parts.append('</score-part></part-list><part id="P1">')

    bpm = round(score.bpm)
    for b in range(score.n_bars):
        parts.append(f'<measure number="{b + 1}">')
        if b == 0:
            parts.append(
                f"<attributes><divisions>{tpb}</divisions><key><fifths>0</fifths></key>"
                f"<time><beats>{score.beats_per_bar}</beats><beat-type>4</beat-type></time>"
                "<clef><sign>percussion</sign></clef></attributes>"
                '<direction placement="above"><direction-type><metronome>'
                f"<beat-unit>quarter</beat-unit><per-minute>{bpm}</per-minute>"
                f'</metronome></direction-type><sound tempo="{bpm}"/></direction>'
            )
        voices = bars.get(b, {1: {}, 2: {}})
        parts += _voice_xml(voices[1], tpbar, tpb, 1, "up")
        if voices[2]:
            parts.append(f"<backup><duration>{tpbar}</duration></backup>")
            parts += _voice_xml(voices[2], tpbar, tpb, 2, "down")
        parts.append("</measure>")
    parts.append("</part></score-partwise>")
    return "\n".join(parts)


def to_midi(score: Score) -> bytes:
    import mido

    ppq = 480
    per_tick = ppq // score.ticks_per_beat
    mid = mido.MidiFile(ticks_per_beat=ppq)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(score.bpm), time=0))
    track.append(
        mido.MetaMessage("time_signature", numerator=score.beats_per_bar, denominator=4, time=0)
    )

    events = []
    for n in score.notes:
        gm = DRUM_MAP[n.inst][0]
        vel = int(max(1, min(127, 40 + n.vel * 87)))
        start = n.tick * per_tick
        events.append((start, 1, gm, vel))
        events.append((start + per_tick // 2, 0, gm, 0))
    events.sort(key=lambda e: (e[0], e[1]))
    now = 0
    for t, on, gm, vel in events:
        msg = "note_on" if on else "note_off"
        track.append(mido.Message(msg, channel=9, note=gm, velocity=vel, time=t - now))
        now = t
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()
