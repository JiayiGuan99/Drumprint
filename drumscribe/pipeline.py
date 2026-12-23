"""End-to-end: audio file -> drum stem -> hits -> quantized full score (expert)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from .model import Score
from .rhythm import fill_hihat_gaps, quantize, track_beats
from .separate import SR, load_audio, save_audio, separate_drums
from .transcribe import detect_hits

Progress = Callable[[str, float], None]


def transcribe_file(
    audio_path: str | Path,
    out_dir: str | Path,
    separation: str = "auto",
    bpm_hint: float | None = None,
    progress: Progress | None = None,
) -> Score:
    """Run the full pipeline. Writes drums.wav, hits.json and score.json into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda stage, frac: None)

    say("loading", 0.0)
    y = load_audio(audio_path, SR)

    say("separating", 0.05)
    drums, method = separate_drums(y, separation, progress=lambda f: say("separating", 0.05 + 0.6 * f))
    save_audio(out / "drums.wav", drums, SR)

    say("detecting", 0.7)
    hits = detect_hits(drums, SR)
    (out / "hits.json").write_text(json.dumps([asdict(h) for h in hits]))

    say("rhythm", 0.85)
    beats = track_beats(drums, SR, bpm_hint)
    score = fill_hihat_gaps(quantize(hits, beats))
    meta = {"separation": method, "n_hits": len(hits)}
    (out / "score.json").write_text(json.dumps({**score.to_dict(), "meta": meta}))
    say("done", 1.0)
    return score


def load_score(out_dir: str | Path) -> Score:
    d = json.loads((Path(out_dir) / "score.json").read_text())
    d.pop("meta", None)
    return Score.from_dict(d)
