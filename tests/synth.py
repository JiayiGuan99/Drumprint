"""Synthesize a drum loop with known ground truth, for testing without real recordings."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100


def _env(n: int, decay_s: float) -> np.ndarray:
    return np.exp(-np.arange(n) / (decay_s * SR))


def _noise(n: int, rng) -> np.ndarray:
    return rng.standard_normal(n)


def kick(rng) -> np.ndarray:
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 50 + 100 * np.exp(-t / 0.03)
    return 0.9 * np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(n, 0.12)


def snare(rng) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    body = 0.4 * np.sin(2 * np.pi * 190 * t) * _env(n, 0.05)
    wires = sosfilt(butter(2, [1200, 7000], "band", fs=SR, output="sos"), _noise(n, rng)) * _env(n, 0.07)
    return body + 0.9 * wires


def hihat(rng) -> np.ndarray:
    n = int(0.08 * SR)
    return 0.5 * sosfilt(butter(4, 7500, "high", fs=SR, output="sos"), _noise(n, rng)) * _env(n, 0.015)


def crash(rng) -> np.ndarray:
    n = int(1.5 * SR)
    return 0.7 * sosfilt(butter(4, 5000, "high", fs=SR, output="sos"), _noise(n, rng)) * _env(n, 0.6)


def tom(rng, freq: float) -> np.ndarray:
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    return 0.8 * np.sin(2 * np.pi * freq * (1 + 0.3 * np.exp(-t / 0.02)) * t) * _env(n, 0.15)


def make_loop(bpm: float = 110.0, bars: int = 8, seed: int = 0, lead_in: float = 0.5):
    """Rock beat: 8th hi-hats, kick on 1 & 3 (+ the 'and' of 3), snare 2 & 4,
    crash on bar 1 of every 4, last bar a tom fill. Returns (audio, truth),
    truth = list of (time_s, inst, tick)."""
    rng = np.random.default_rng(seed)
    six = 60.0 / bpm / 4
    total = int((lead_in + bars * 16 * six + 2.0) * SR)
    y = np.zeros(total)
    truth = []

    def put(tick: int, inst: str, sample: np.ndarray, gain: float = 1.0):
        t = lead_in + tick * six
        i = int(t * SR)
        y[i : i + len(sample)] += gain * sample[: total - i]
        truth.append((t, inst, tick))

    for b in range(bars):
        base = b * 16
        if b == bars - 1:  # fill
            for k, (inst, f) in enumerate([("tom_hi", 240), ("tom_hi", 240), ("tom_mid", 190), ("tom_mid", 190),
                                           ("tom_lo", 110), ("tom_lo", 110)]):
                put(base + 8 + k, inst, tom(rng, f))
            put(base, "kick", kick(rng))
            put(base + 4, "snare", snare(rng))
            put(base, "hihat", hihat(rng))
            put(base + 2, "hihat", hihat(rng))
            put(base + 4, "hihat", hihat(rng))
            put(base + 6, "hihat", hihat(rng))
            continue
        for e in range(0, 16, 2):
            if b % 4 == 0 and e == 0:
                put(base, "crash", crash(rng))
            else:
                put(base + e, "hihat", hihat(rng), 0.8 + 0.2 * rng.random())
        for e in (0, 8, 10):
            put(base + e, "kick", kick(rng))
        for e in (4, 12):
            put(base + e, "snare", snare(rng))
        if b % 2 == 1:
            put(base + 15, "snare", snare(rng), 0.2)  # ghost note
    y /= np.abs(y).max() * 1.1
    return y.astype(np.float32), truth
