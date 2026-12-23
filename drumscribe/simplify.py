"""Difficulty levels: turn a full transcription into something a player at that level can play.

Levels (from hardest to easiest):
  expert  everything detected (only physically impossible combinations removed)
  hard    no ghost notes; open hi-hat becomes closed
  medium  8th-note grid; toms only on 8ths; 16th hi-hats thinned to 8ths;
          fewer kicks; crashes only on beats
  easy    quarter-note grid: hi-hat (or ride) keeps time on every beat, kick/snare
          only on beats, no toms, crash only on beat 1 of a bar

Every level also enforces "two hands, one foot": at most two hand instruments per tick.
"""

from __future__ import annotations

from collections import defaultdict

from .model import (
    CRASH,
    HAND_INSTRUMENTS,
    HAND_PRIORITY,
    HIHAT,
    KICK,
    OPEN_HIHAT,
    RIDE,
    SNARE,
    TOM_HI,
    TOM_LO,
    TOM_MID,
    Note,
    Score,
)

LEVELS = ["expert", "hard", "medium", "easy"]
LEVEL_NAMES = {"expert": "专家", "hard": "困难", "medium": "中等", "easy": "简单"}
TOMS = {TOM_HI, TOM_MID, TOM_LO}
TIMEKEEPERS = {HIHAT, OPEN_HIHAT, RIDE}


def simplify(score: Score, level: str) -> Score:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; choose from {LEVELS}")
    fn = {"expert": _expert, "hard": _hard, "medium": _medium, "easy": _easy}[level]
    notes = fn(score)
    notes = _limit_hands(notes)
    return score.copy_with(notes, level=level)


# --------------------------------------------------------------------------- helpers


def _limit_hands(notes: list[Note], max_hands: int = 2) -> list[Note]:
    by_tick: dict[int, list[Note]] = defaultdict(list)
    for n in notes:
        by_tick[n.tick].append(n)
    out: list[Note] = []
    for _, group in sorted(by_tick.items()):
        feet = [n for n in group if n.inst not in HAND_INSTRUMENTS]
        hands = sorted(
            (n for n in group if n.inst in HAND_INSTRUMENTS),
            key=lambda n: HAND_PRIORITY.index(n.inst),
        )
        out.extend(feet + hands[:max_hands])
    return out


def _dedupe(notes: list[Note]) -> list[Note]:
    best: dict[tuple[int, str], Note] = {}
    for n in notes:
        k = (n.tick, n.inst)
        if k not in best or n.vel > best[k].vel:
            best[k] = n
    return list(best.values())


def _bars(score: Score) -> dict[int, list[Note]]:
    bars: dict[int, list[Note]] = defaultdict(list)
    for n in score.notes:
        bars[n.tick // score.ticks_per_bar].append(n)
    return bars


def _snap(notes: list[Note], step: int, keep_off: set[str] = frozenset(), strong: float = 1.1) -> list[Note]:
    """Move every note onto a multiple of `step`.

    Off-grid notes are dropped, except instruments in `keep_off` whose velocity
    is >= `strong`: those move to the previous grid point if nothing of the
    same instrument is already there (e.g. a syncopated accent kick).
    """
    on = [n for n in notes if n.tick % step == 0]
    taken = {(n.tick, n.inst) for n in on}
    for n in notes:
        if n.tick % step == 0 or n.inst not in keep_off or n.vel < strong:
            continue
        t = n.tick - n.tick % step
        if (t, n.inst) not in taken:
            on.append(Note(t, n.inst, n.vel))
            taken.add((t, n.inst))
    return on


# --------------------------------------------------------------------------- levels


def _expert(score: Score) -> list[Note]:
    return list(score.notes)


def _hard(score: Score) -> list[Note]:
    out = []
    for n in score.notes:
        if n.inst == SNARE and n.vel < 0.3:  # ghost note
            continue
        if n.inst == OPEN_HIHAT:
            n = Note(n.tick, HIHAT, n.vel)
        out.append(n)
    return _dedupe(out)


def _medium(score: Score) -> list[Note]:
    notes = [n for n in _hard(score) if not (n.inst == SNARE and n.vel < 0.45)]
    notes = [Note(n.tick, HIHAT, n.vel) if n.inst == RIDE else n for n in notes]
    # Toms: collapse to two (high / floor) and keep only on 8ths.
    notes = [Note(n.tick, TOM_HI, n.vel) if n.inst == TOM_MID else n for n in notes]
    notes = _snap(notes, step=2, keep_off={KICK, SNARE}, strong=0.75)
    # Crashes only on beats.
    notes = [n for n in notes if n.inst != CRASH or n.tick % score.ticks_per_beat == 0]
    return _dedupe(notes)


def _easy(score: Score) -> list[Note]:
    tpb = score.ticks_per_beat
    tpbar = score.ticks_per_bar
    out: list[Note] = []
    for bar, notes in sorted(_bars(score).items()):
        base = bar * tpbar
        beats = [base + b * tpb for b in range(score.beats_per_bar)]
        insts_at = defaultdict(set)
        for n in notes:
            insts_at[n.tick].add(n.inst)

        def near(beat: int, inst: str) -> bool:
            # Count a hit a 16th before/after the beat as "on" that beat:
            # beginners play the beat, not the syncopation.
            return any(inst in insts_at[t] for t in range(beat - 1, beat + 2))

        keeps_time = sum(n.inst in TIMEKEEPERS for n in notes) >= 2
        has_kick = any(n.inst == KICK for n in notes)
        has_snare = any(n.inst == SNARE for n in notes)
        crash_on_one = any(n.inst == CRASH and n.tick - base < tpb for n in notes)
        is_fill = sum(n.inst in TOMS for n in notes) >= 3

        for i, b in enumerate(beats):
            if i == 0 and crash_on_one:
                out.append(Note(b, CRASH, 0.9))
            elif keeps_time:
                out.append(Note(b, HIHAT, 0.7))
            if has_kick and near(b, KICK):
                out.append(Note(b, KICK, 0.8))
            if has_snare and (near(b, SNARE) or (is_fill and any(near(b, t) for t in TOMS))):
                out.append(Note(b, SNARE, 0.8))

        # Avoid a bar with no kick on beat 1 when the original had a kick pattern.
        if has_kick and not any(n.tick == base and n.inst == KICK for n in out):
            if not any(n.tick == base and n.inst == SNARE for n in out):
                out.append(Note(base, KICK, 0.8))
    return _dedupe(out)
