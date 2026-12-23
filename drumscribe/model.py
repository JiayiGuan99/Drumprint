"""Core data types shared by every pipeline stage."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

# Instrument ids used throughout the project.
KICK = "kick"
SNARE = "snare"
HIHAT = "hihat"
OPEN_HIHAT = "open_hihat"
CRASH = "crash"
RIDE = "ride"
TOM_HI = "tom_hi"
TOM_MID = "tom_mid"
TOM_LO = "tom_lo"  # floor tom

INSTRUMENTS = [KICK, SNARE, HIHAT, OPEN_HIHAT, CRASH, RIDE, TOM_HI, TOM_MID, TOM_LO]
FOOT_INSTRUMENTS = {KICK}
HAND_INSTRUMENTS = set(INSTRUMENTS) - FOOT_INSTRUMENTS

# When more than two hand instruments land on the same tick, keep the most important.
HAND_PRIORITY = [CRASH, SNARE, TOM_HI, TOM_MID, TOM_LO, OPEN_HIHAT, RIDE, HIHAT]


@dataclass
class Hit:
    """A detected drum hit in real time (before quantization)."""

    time: float  # seconds
    inst: str
    vel: float  # 0..1


@dataclass(frozen=True)
class Note:
    """A drum note on the quantized grid."""

    tick: int  # 16th-note index from the start of bar 0
    inst: str
    vel: float = 0.8


@dataclass
class Score:
    bpm: float
    notes: list[Note]
    beats_per_bar: int = 4
    ticks_per_beat: int = 4  # 4 => 16th-note grid
    bar0_time: float = 0.0  # seconds at which bar 0 starts in the audio
    beat_times: list[float] = field(default_factory=list)  # audio time of every beat from bar 0
    level: str = "expert"

    @property
    def ticks_per_bar(self) -> int:
        return self.beats_per_bar * self.ticks_per_beat

    @property
    def n_bars(self) -> int:
        if not self.notes:
            return 1
        return max(n.tick for n in self.notes) // self.ticks_per_bar + 1

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_bars"] = self.n_bars
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Score":
        d = dict(d)
        d.pop("n_bars", None)
        d["notes"] = [Note(**n) for n in d["notes"]]
        return cls(**d)

    def copy_with(self, notes: list[Note], level: str | None = None) -> "Score":
        return Score(
            bpm=self.bpm,
            notes=sorted(notes, key=lambda n: (n.tick, n.inst)),
            beats_per_bar=self.beats_per_bar,
            ticks_per_beat=self.ticks_per_beat,
            bar0_time=self.bar0_time,
            beat_times=list(self.beat_times),
            level=level or self.level,
        )
