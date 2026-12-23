"""CLI: python -m drumscribe song.mp3 -o out/ [--level easy] [--bpm 120]"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .export import to_midi, to_musicxml
from .pipeline import transcribe_file
from .simplify import LEVELS, simplify


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="drumscribe", description="歌曲 -> 鼓谱")
    ap.add_argument("audio", help="音频文件 (wav/mp3/flac/ogg)")
    ap.add_argument("-o", "--out", default="out", help="输出目录")
    ap.add_argument("--level", choices=LEVELS + ["all"], default="all")
    ap.add_argument("--bpm", type=float, default=None, help="已知速度 (可选，提高节拍准确度)")
    ap.add_argument(
        "--separation",
        choices=["auto", "demucs", "hpss", "none"],
        default="auto",
        help="none = 输入已经是纯鼓音轨",
    )
    a = ap.parse_args(argv)

    out = Path(a.out)

    def progress(stage: str, frac: float) -> None:
        print(f"\r[{frac * 100:5.1f}%] {stage:<12}", end="", file=sys.stderr, flush=True)

    score = transcribe_file(a.audio, out, a.separation, a.bpm, progress)
    print(file=sys.stderr)
    title = Path(a.audio).stem
    for level in LEVELS if a.level == "all" else [a.level]:
        s = simplify(score, level)
        (out / f"{level}.musicxml").write_text(to_musicxml(s, f"{title} ({level})"), encoding="utf-8")
        (out / f"{level}.mid").write_bytes(to_midi(s))
        print(f"{level:>6}: {len(s.notes):5d} notes, {s.n_bars} bars, {s.bpm} BPM")
    print(f"输出在 {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
