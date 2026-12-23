"""Isolate the drum stem from a full mix.

Uses Demucs (htdemucs) when available; otherwise falls back to librosa's
harmonic/percussive separation, which is much worse but needs no model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

SR = 44100


def load_audio(path: str | Path, sr: int = SR, mono: bool = False) -> np.ndarray:
    """Load audio as float32, shape (channels, samples). Uses soundfile (wav/flac/ogg/mp3)."""
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=mono)
    if y.ndim == 1:
        y = y[None, :]
    return y.astype(np.float32)


def save_audio(path: str | Path, y: np.ndarray, sr: int = SR) -> None:
    import soundfile as sf

    sf.write(str(path), y.T if y.ndim == 2 else y, sr)


def demucs_available() -> bool:
    try:
        import demucs  # noqa: F401
        import torch  # noqa: F401

        return True
    except Exception:
        return False


_MODEL_CACHE: dict = {}


def separate_drums_demucs(
    y: np.ndarray,
    model_name: str = "htdemucs",
    device: str | None = None,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_name not in _MODEL_CACHE:
        model = get_model(model_name)
        model.eval()
        _MODEL_CACHE[model_name] = model
    model = _MODEL_CACHE[model_name]

    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    wav = torch.from_numpy(y[:2])
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std

    if progress:
        progress(0.05)
    with torch.no_grad():
        sources = apply_model(
            model, wav[None], device=device, shifts=1, split=True, overlap=0.25, progress=False
        )[0]
    sources = sources * std + mean
    drums = sources[model.sources.index("drums")].cpu().numpy()
    if progress:
        progress(1.0)
    return drums.astype(np.float32)


def separate_drums_hpss(y: np.ndarray) -> np.ndarray:
    import librosa

    return np.stack([librosa.effects.percussive(ch, margin=3.0) for ch in y]).astype(np.float32)


def separate_drums(
    y: np.ndarray, method: str = "auto", progress: Callable[[float], None] | None = None
) -> tuple[np.ndarray, str]:
    """Return (drum_stem, method_used). method: auto | demucs | hpss | none."""
    if method == "none":
        return y, "none"
    if method in ("auto", "demucs") and demucs_available():
        try:
            return separate_drums_demucs(y, progress=progress), "demucs"
        except Exception:
            if method == "demucs":
                raise
            log.exception("Demucs failed, falling back to HPSS")
    elif method == "demucs":
        raise RuntimeError("demucs is not installed")
    return separate_drums_hpss(y), "hpss"
