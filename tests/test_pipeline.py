import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import pytest

from drumscribe.export import to_midi, to_musicxml
from drumscribe.model import Note, Score
from drumscribe.rhythm import fill_hihat_gaps, quantize, track_beats
from drumscribe.simplify import LEVELS, simplify
from drumscribe.transcribe import detect_hits

from .synth import SR, make_loop

TOL = 0.03  # seconds


def f_measure(hits, truth, inst):
    est = sorted(h.time for h in hits if h.inst == inst)
    ref = sorted(t for t, i, _ in truth if i == inst)
    used, tp = set(), 0
    for r in ref:
        for j, e in enumerate(est):
            if j not in used and abs(e - r) < TOL:
                used.add(j)
                tp += 1
                break
    p = tp / len(est) if est else 0.0
    r = tp / len(ref) if ref else 1.0
    return 2 * p * r / (p + r) if p + r else 0.0


@pytest.fixture(scope="module")
def loop():
    return make_loop(bpm=110, bars=8)


@pytest.fixture(scope="module")
def hits(loop):
    y, _ = loop
    return detect_hits(y, SR)


@pytest.mark.parametrize("inst,minimum", [("kick", 0.9), ("snare", 0.85), ("hihat", 0.75), ("crash", 0.6)])
def test_detection_per_instrument(hits, loop, inst, minimum):
    _, truth = loop
    assert f_measure(hits, truth, inst) >= minimum


def test_toms_detected(hits, loop):
    toms = [h for h in hits if h.inst.startswith("tom")]
    n_true = sum(1 for _, i, _ in loop[1] if i.startswith("tom"))
    assert len(toms) >= n_true - 2


@pytest.fixture(scope="module")
def score(loop, hits):
    y, _ = loop
    beats = track_beats(y, SR)
    return fill_hihat_gaps(quantize(hits, beats))


def test_tempo_and_grid(score, loop):
    assert abs(score.bpm - 110) < 3
    _, truth = loop
    true_kicks = {tick for _, i, tick in truth if i == "kick"}
    est_kicks = {n.tick for n in score.notes if n.inst == "kick"}
    # Downbeat found and grid aligned: kicks land on the same ticks.
    assert len(true_kicks & est_kicks) >= 0.9 * len(true_kicks)


def test_levels_get_simpler(score):
    counts = [len(simplify(score, lv).notes) for lv in LEVELS]
    assert counts == sorted(counts, reverse=True)
    easy = simplify(score, "easy")
    assert all(n.tick % 4 == 0 for n in easy.notes)
    assert not any(n.inst.startswith("tom") for n in easy.notes)
    medium = simplify(score, "medium")
    assert all(n.tick % 2 == 0 for n in medium.notes)


def test_hand_limit(score):
    for lv in LEVELS:
        c = Counter(n.tick for n in simplify(score, lv).notes if n.inst != "kick")
        assert max(c.values()) <= 2


def test_ghost_notes_removed_from_hard():
    s = Score(bpm=120, notes=[Note(0, "snare", 0.9), Note(3, "snare", 0.1)])
    assert [n.tick for n in simplify(s, "hard").notes] == [0]
    assert len(simplify(s, "expert").notes) == 2


def test_musicxml_measures_add_up(score):
    for lv in LEVELS:
        root = ET.fromstring(to_musicxml(simplify(score, lv)).split("\n", 2)[2])
        for m in root.iter("measure"):
            per_voice = Counter()
            for n in m.iter("note"):
                if n.find("chord") is None:
                    per_voice[n.findtext("voice")] += int(n.findtext("duration"))
            assert all(v == 16 for v in per_voice.values()), (lv, m.get("number"), per_voice)


def test_midi_roundtrip(score):
    import io

    import mido

    mid = mido.MidiFile(file=io.BytesIO(to_midi(score)))
    ons = [m for m in mid.tracks[0] if m.type == "note_on" and m.velocity > 0]
    assert len(ons) == len(score.notes)
    assert all(m.channel == 9 for m in ons)
