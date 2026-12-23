"""Drum hit detection + classification on an (isolated) drum stem.

Signal-processing baseline, no training data needed:

1. Log-magnitude STFT -> positive spectral flux.
2. Candidate onsets = union of peak-picks on several frequency-band flux envelopes
   (a soft hi-hat between two loud kicks would be lost on a single full-band envelope).
3. Each onset is described by its flux energy per band; rules decide which
   instruments are present (several can sound at once, e.g. kick + crash).

The public entry point is `detect_hits`; a learned model (e.g. an ADT network)
can replace it as long as it returns the same list[Hit].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import CRASH, HIHAT, KICK, SNARE, TOM_HI, TOM_LO, TOM_MID, Hit

N_FFT = 2048
HOP = 256

# Frequency bands (Hz).
BANDS = {
    "low": (30, 90),  # kick fundamental
    "body": (95, 400),  # snare body, toms
    "mid": (1200, 4500),  # snare wires / noise
    "high": (7000, 16000),  # hi-hat, cymbals
}


@dataclass
class Params:
    # A band is "active" at an onset when its power increase exceeds this
    # fraction of the song's 95th percentile for that band.
    rel_active: float = 0.15
    # Normalized high vs mid: snare if mid*snare_ratio >= high; hi-hat on top of a
    # snare only if high clearly dominates.
    snare_ratio: float = 1.5
    hihat_ratio: float = 2.0
    snare_mid_body: float = 0.25  # snare needs wire noise, not just a low "body"
    kick_low_body: float = 0.8  # kick: low band at least this vs body band
    tom_body_low: float = 1.0
    tom_mid_body: float = 0.5
    tom_hi_hz: float = 210.0
    tom_mid_hz: float = 160.0
    # crash: high-band power (above what was ringing before) still >= ratio * peak
    # between these times after the onset
    sustain_from_s: float = 0.12
    sustain_to_s: float = 0.25
    crash_sustain_ratio: float = 0.12
    crash_rel_level: float = 0.4
    merge_s: float = 0.025  # merge candidate onsets closer than this
    low_merge_s: float = 0.07


def _band_masks(freqs: np.ndarray) -> dict[str, np.ndarray]:
    return {k: (freqs >= lo) & (freqs < hi) for k, (lo, hi) in BANDS.items()}


def _peak_pick(env: np.ndarray, sr: int, delta: float) -> np.ndarray:
    import librosa

    if env.max() <= 0:
        return np.array([], dtype=int)
    e = env / env.max()
    fps = sr / HOP
    return librosa.util.peak_pick(
        e,
        pre_max=max(1, int(0.03 * fps)),
        post_max=max(1, int(0.03 * fps)),
        pre_avg=max(1, int(0.10 * fps)),
        post_avg=max(1, int(0.10 * fps)) + 1,
        delta=delta,
        wait=max(1, int(0.03 * fps)),
    )


def detect_hits(y: np.ndarray, sr: int, params: Params | None = None) -> list[Hit]:
    """y: drum stem, shape (samples,) or (channels, samples)."""
    import librosa

    p = params or Params()
    if y.ndim == 2:
        y = y.mean(0)
    if np.abs(y).max() < 1e-6:
        return []

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    S /= S.max() + 1e-12
    L = np.log1p(1000.0 * S) / np.log1p(1000.0)  # 0..1 log magnitude
    flux = np.maximum(0.0, np.diff(L, axis=1, prepend=L[:, :1]))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    masks = _band_masks(freqs)
    n_frames = L.shape[1]
    fps = sr / HOP

    # --- candidate onsets: union of per-band peaks -------------------------
    band_env = {k: flux[m].mean(0) for k, m in masks.items()}
    full_env = flux.mean(0)
    cands = [_peak_pick(full_env, sr, 0.04)]
    for k in ("body", "mid", "high"):
        cands.append(_peak_pick(band_env[k], sr, 0.06))
    frames = np.unique(np.concatenate(cands))
    merged: list[int] = []
    for f in frames:
        if merged and f - merged[-1] <= p.merge_s * fps:
            continue
        merged.append(int(f))
    # Low-band flux rises slowly and peaks late on a kick's tail, so only accept a
    # low-band peak that is well clear of every other candidate.
    for f in _peak_pick(band_env["low"], sr, 0.06):
        if not merged or np.abs(np.array(merged) - f).min() > p.low_merge_s * fps:
            merged.append(int(f))
    merged.sort()
    if not merged:
        return []

    # --- per-onset features: power increase per band ----------------------
    # Log flux is good for *finding* onsets but treats every bin equally, so a
    # transient click lights up all bands. For *classifying* use linear power.
    P = S**2
    band_pow = {k: P[m].sum(0) for k, m in masks.items()}
    feats = {k: np.zeros(len(merged)) for k in BANDS}
    feat_frames = max(2, int(0.05 * fps))
    # Centred STFT frames: the flux peak comes ~(N_FFT/2 - HOP) samples before the
    # real onset. Measure "after" from the real onset, "before" from the flux peak back.
    lag = (N_FFT / 2 - HOP) / sr
    lag_frames = int(round(lag * fps))
    for i, f in enumerate(merged):
        for k, e in band_pow.items():
            # mean over ~50 ms: a kick's pitch drops fast, so its *tail* is what
            # separates it from a tom, while the first frames are mostly click.
            a0 = min(n_frames - 1, f + lag_frames)
            after = e[a0 : min(n_frames, a0 + feat_frames)].mean()
            before = e[max(0, f - 4) : max(1, f - 1)].mean()
            feats[k][i] = max(0.0, after - before)
    # compare in amplitude-like units so ratios stay moderate
    feats = {k: np.sqrt(v) for k, v in feats.items()}

    scale = {k: max(np.percentile(v, 95), 1e-9) for k, v in feats.items()}
    norm = {k: feats[k] / scale[k] for k in BANDS}
    active = {k: norm[k] > p.rel_active for k in BANDS}

    high_pow = band_pow["high"]
    s0, s1 = int(p.sustain_from_s * fps), int(p.sustain_to_s * fps)
    body_bins = np.where(masks["body"])[0]
    eps = 1e-12

    hits: list[Hit] = []
    for i, f in enumerate(merged):
        t = float(librosa.frames_to_time(f, sr=sr, hop_length=HOP)) + lag
        lo, bo, mi, hi = (feats[k][i] for k in ("low", "body", "mid", "high"))
        n_mi, n_hi = norm["mid"][i], norm["high"][i]
        vel = lambda k: float(np.clip(norm[k][i], 0.05, 1.0))  # noqa: E731

        is_kick = active["low"][i] and lo >= p.kick_low_body * bo
        is_snare = active["mid"][i] and n_mi * p.snare_ratio >= n_hi and mi >= p.snare_mid_body * bo
        is_tom = (
            not is_snare
            and not is_kick
            and active["body"][i]
            and bo >= p.tom_body_low * lo
            and mi <= p.tom_mid_body * bo
        )

        is_crash = False
        is_hihat = False
        if active["high"][i]:
            # Subtract what was already ringing (e.g. a hi-hat right after a crash).
            base = high_pow[max(0, f - 4) : max(1, f - 1)].mean()
            peak = high_pow[f : min(n_frames, f + 4)].max() - base + eps
            tail = high_pow[min(n_frames - 1, f + s0) : min(n_frames, f + s1)] - base
            sustained = len(tail) > 0 and tail.min() / peak >= p.crash_sustain_ratio
            if sustained and n_hi >= p.crash_rel_level:
                is_crash = True
            elif not is_snare or n_hi > p.hihat_ratio * n_mi:
                is_hihat = True

        if is_kick:
            hits.append(Hit(t, KICK, vel("low")))
        if is_snare:
            hits.append(Hit(t, SNARE, vel("mid")))
        if is_tom:
            fs = P[body_bins][:, f : min(n_frames, f + 4)].sum(1)
            centroid = float((freqs[body_bins] * fs).sum() / (fs.sum() + eps))
            inst = TOM_HI if centroid > p.tom_hi_hz else TOM_MID if centroid > p.tom_mid_hz else TOM_LO
            hits.append(Hit(t, inst, vel("body")))
        if is_crash:
            hits.append(Hit(t, CRASH, vel("high")))
        elif is_hihat:
            hits.append(Hit(t, HIHAT, vel("high")))
    return hits
