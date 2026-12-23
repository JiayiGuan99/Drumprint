"""Beat tracking, downbeat estimation and quantization of hits onto a 16th-note grid."""

from __future__ import annotations

import numpy as np

from .model import CRASH, HAND_INSTRUMENTS, HIHAT, KICK, SNARE, Hit, Note, Score


def track_beats(y: np.ndarray, sr: int, bpm_hint: float | None = None) -> np.ndarray:
    """Return beat times (seconds). y may be (channels, samples)."""
    import librosa

    if y.ndim == 2:
        y = y.mean(0)
    hop = 512
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
    kwargs = dict(onset_envelope=env, sr=sr, hop_length=hop, units="time")
    if bpm_hint:
        kwargs.update(start_bpm=float(bpm_hint), tightness=400)
    _, beats = librosa.beat.beat_track(**kwargs)
    beats = np.asarray(beats, dtype=float)
    if bpm_hint and len(beats) >= 2:
        # beat_track only uses the hint as a prior: if it locked onto a tempo octave, fix it.
        found = 60.0 / np.median(np.diff(beats))
        ratio = bpm_hint / found
        if ratio > 1.5:
            beats = _subdivide(beats, int(round(ratio)))
        elif ratio < 0.67:
            beats = beats[:: int(round(1 / ratio))]
    return beats


def _subdivide(beats: np.ndarray, k: int) -> np.ndarray:
    out = []
    for a, b in zip(beats[:-1], beats[1:]):
        out.extend(a + (b - a) * np.arange(k) / k)
    out.append(beats[-1])
    return np.array(out)


def _extend_beats(beats: np.ndarray, t0: float, t1: float) -> tuple[np.ndarray, int]:
    """Extrapolate beats so they cover [t0, t1]. Returns (beats, number prepended)."""
    if len(beats) < 2:
        beats = np.array([0.0, 0.5])
    period = float(np.median(np.diff(beats)))
    pre = []
    t = beats[0] - period
    while t > t0 - period:
        pre.append(t)
        t -= period
    post = []
    t = beats[-1] + period
    while t < t1 + 2 * period:
        post.append(t)
        t += period
    return np.concatenate([pre[::-1], beats, post]), len(pre)


def _strength_near(hits: list[Hit], inst: str, beats: np.ndarray, tol: float) -> np.ndarray:
    s = np.zeros(len(beats))
    ts = np.array([h.time for h in hits if h.inst == inst])
    vs = np.array([h.vel for h in hits if h.inst == inst])
    if len(ts) == 0:
        return s
    for i, b in enumerate(beats):
        m = np.abs(ts - b) < tol
        if m.any():
            s[i] = vs[m].max()
    return s


def estimate_downbeat_phase(hits: list[Hit], beats: np.ndarray, beats_per_bar: int = 4) -> int:
    """Which beat index (mod beats_per_bar) is beat 1.

    Rock/pop prior: kick and crash on beat 1, snare backbeat on 2 and 4.
    """
    if len(beats) < beats_per_bar:
        return 0
    tol = 0.25 * float(np.median(np.diff(beats)))
    kick = _strength_near(hits, KICK, beats, tol)
    snare = _strength_near(hits, SNARE, beats, tol)
    crash = _strength_near(hits, CRASH, beats, tol)
    idx = np.arange(len(beats))
    best, best_score = 0, -np.inf
    for ph in range(beats_per_bar):
        pos = (idx - ph) % beats_per_bar
        score = (
            1.0 * kick[pos == 0].sum()
            + 2.0 * crash[pos == 0].sum()
            - 0.7 * snare[pos == 0].sum()
            + 0.4 * kick[pos == 2].sum()
        )
        if beats_per_bar == 4:
            score += 1.0 * snare[(pos == 1) | (pos == 3)].sum()
        if score > best_score:
            best, best_score = ph, score
    return best


def quantize(
    hits: list[Hit],
    beats: np.ndarray,
    beats_per_bar: int = 4,
    ticks_per_beat: int = 4,
) -> Score:
    if not hits:
        bpm = 60.0 / float(np.median(np.diff(beats))) if len(beats) > 1 else 120.0
        return Score(bpm=round(bpm, 1), notes=[], beats_per_bar=beats_per_bar, ticks_per_beat=ticks_per_beat)

    times = np.array([h.time for h in hits])
    phase = estimate_downbeat_phase(hits, beats, beats_per_bar)
    ext, n_pre = _extend_beats(np.asarray(beats, float), times.min(), times.max())
    phase = (phase + n_pre) % beats_per_bar  # re-index after prepending

    # Bar 0 starts at the last downbeat at or before the first hit
    # (minus a small tolerance so a slightly-early first hit still counts as on the downbeat).
    period = float(np.median(np.diff(ext)))
    downbeats = np.arange(phase, len(ext), beats_per_bar)
    ok = downbeats[ext[downbeats] <= times.min() + 0.5 * period / ticks_per_beat]
    start = int(ok[-1]) if len(ok) else int(downbeats[0])

    best: dict[tuple[int, str], float] = {}
    for h in hits:
        i = int(np.clip(np.searchsorted(ext, h.time) - 1, 0, len(ext) - 2))
        frac = (h.time - ext[i]) / (ext[i + 1] - ext[i])
        tick = (i - start) * ticks_per_beat + int(round(frac * ticks_per_beat))
        if tick < 0:
            continue
        key = (tick, h.inst)
        best[key] = max(best.get(key, 0.0), h.vel)

    notes = [Note(t, inst, round(v, 3)) for (t, inst), v in best.items()]
    beat_times = ext[start:].tolist()
    return Score(
        bpm=round(60.0 / period, 1),
        notes=sorted(notes, key=lambda n: (n.tick, n.inst)),
        beats_per_bar=beats_per_bar,
        ticks_per_beat=ticks_per_beat,
        bar0_time=float(ext[start]),
        beat_times=[round(t, 4) for t in beat_times],
    )


def fill_hihat_gaps(score: Score) -> Score:
    """Restore hi-hats masked by a simultaneous snare.

    When a snare and a closed hi-hat hit together, the snare's noise covers the
    hi-hat and the detector only reports the snare. If the hi-hat is playing a
    regular pattern on both sides (same spacing), put the missing hit back.
    """
    by_tick: dict[int, set[str]] = {}
    for n in score.notes:
        by_tick.setdefault(n.tick, set()).add(n.inst)
    hh = {n.tick for n in score.notes if n.inst == HIHAT}
    added = []
    for t, insts in by_tick.items():
        if HIHAT in insts or SNARE not in insts:
            continue
        hands = insts & HAND_INSTRUMENTS
        if len(hands) >= 2:
            continue
        for step in (2, 4, 1):
            if {t - 2 * step, t - step, t + step, t + 2 * step} <= hh:
                added.append(Note(t, HIHAT, 0.6))
                break
    return score.copy_with(score.notes + added)
