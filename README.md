# Drum — turn a song into drum sheet music

**English** | [简体中文](README.zh-CN.md)

Upload a song → isolate the drums → detect every hit → snap to the beat grid → simplify to your difficulty level → sheet music (MusicXML) and MIDI.

## Getting started

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --no-deps demucs==4.0.1

# Web app
.venv\Scripts\python -m uvicorn app.server:app --port 8000
# then open http://localhost:8000

# Command line
.venv\Scripts\python -m drumscribe song.mp3 -o out --bpm 120
```

The first separation downloads the Demucs model (~80 MB). Supported formats: wav / mp3 / flac / ogg (convert m4a first).

The web page lets you switch difficulty instantly, play the score back alongside the separated drum track, and download MusicXML (opens in MuseScore), MIDI and the drum stem.

## How it works

| Stage | File | Method |
|---|---|---|
| Drum separation | [drumscribe/separate.py](drumscribe/separate.py) | Demucs `htdemucs` drums stem; falls back to librosa HPSS (much worse) if Demucs isn't installed |
| Hit detection | [drumscribe/transcribe.py](drumscribe/transcribe.py) | Multi-band spectral flux finds onsets → rules on per-band energy increase classify kick / snare / hi-hat / crash / three toms |
| Rhythm | [drumscribe/rhythm.py](drumscribe/rhythm.py) | librosa beat tracking → bar lines from a "kick on 1, snare on 2 & 4" prior → quantize to a 16th-note grid using each beat's real length; restore hi-hats masked by snare hits |
| Difficulty | [drumscribe/simplify.py](drumscribe/simplify.py) | See below |
| Export | [drumscribe/export.py](drumscribe/export.py) | MusicXML in standard drum notation (hands stems up, feet stems down); General MIDI channel 10 |

### Difficulty levels

| Level | Rules |
|---|---|
| Expert | Everything detected |
| Hard | Ghost notes (very soft snare hits) removed; open hi-hat becomes closed |
| Medium | 8th-note grid: 16th hi-hats halved, accented syncopated kicks/snares moved to the previous 8th, toms merged to two, crashes only on beats |
| Easy | Quarter notes only: hi-hat on every beat, kick/snare only on beats, fills become snare hits, crash only on beat 1 of a bar |

Every level guarantees at most two hands at once (priority: crash > snare > toms > hi-hat).

## Status and limitations

- Detection is signal processing plus hand-tuned rules, **not a trained model**. The tests ([tests/](tests/)) use synthesized drums, where almost every hit is right; real recordings will be noticeably worse, especially toms and ride cymbals (currently labelled hi-hat). The biggest accuracy upgrade is replacing `detect_hits` with a trained automatic drum transcription (ADT) model — it only needs to return `list[Hit]`.
- Only 4/4 time on a 16th-note grid; triplets and shuffle feel get forced onto the straight grid.
- Tempo may come out at half or double speed (140 read as 70). Entering the BPM fixes this.
- Web playback uses drums synthesized in the browser; play it together with the separated drum track to compare.

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```
