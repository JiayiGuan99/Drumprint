"""Web app: upload a song, get drum sheet music at a chosen difficulty.

Run:  python -m uvicorn app.server:app --port 8000
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from drumscribe.export import to_midi, to_musicxml
from drumscribe.pipeline import load_score, transcribe_file
from drumscribe.simplify import LEVEL_NAMES, LEVELS, simplify

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "jobs"
DATA.mkdir(parents=True, exist_ok=True)
ALLOWED = {".mp3", ".wav", ".flac", ".ogg", ".aiff", ".aif"}
MAX_BYTES = 100 * 1024 * 1024

log = logging.getLogger("drumscribe.app")
app = FastAPI(title="Drum Transcriber")
# One worker: separation saturates the GPU, parallel jobs would just fight over it.
executor = ThreadPoolExecutor(max_workers=1)
_lock = threading.Lock()


def _job_dir(job_id: str) -> Path:
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(404, "job not found")
    d = DATA / job_id
    if not d.is_dir():
        raise HTTPException(404, "job not found")
    return d


def _write_status(d: Path, **kw) -> None:
    with _lock:
        p = d / "status.json"
        cur = json.loads(p.read_text()) if p.exists() else {}
        cur.update(kw)
        p.write_text(json.dumps(cur, ensure_ascii=False))


def _run(job_id: str, audio: Path, separation: str, bpm: float | None) -> None:
    d = DATA / job_id
    try:
        transcribe_file(
            audio, d, separation, bpm,
            progress=lambda stage, frac: _write_status(d, state="running", stage=stage, progress=frac),
        )
        _write_status(d, state="done", stage="done", progress=1.0)
    except Exception as e:  # surface the error to the UI
        log.exception("job %s failed", job_id)
        _write_status(d, state="error", error=f"{type(e).__name__}: {e}")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (ROOT / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/levels")
def levels() -> list[dict]:
    return [{"id": k, "name": LEVEL_NAMES[k]} for k in LEVELS]


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    separation: str = Form("auto"),
    bpm: float | None = Form(None),
) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED:
        raise HTTPException(400, f"不支持的格式 {ext}，请上传 {', '.join(sorted(ALLOWED))}")
    if separation not in ("auto", "demucs", "hpss", "none"):
        raise HTTPException(400, "bad separation")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "文件太大 (上限 100MB)")

    job_id = str(uuid.uuid4())
    d = DATA / job_id
    d.mkdir(parents=True)
    audio = d / f"input{ext}"
    audio.write_bytes(data)
    _write_status(d, state="queued", stage="queued", progress=0.0, title=Path(file.filename).stem)
    executor.submit(_run, job_id, audio, separation, bpm or None)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    d = _job_dir(job_id)
    st = json.loads((d / "status.json").read_text())
    if st.get("state") == "done":
        meta = json.loads((d / "score.json").read_text()).get("meta", {})
        st["meta"] = meta
    return st


def _level_score(job_id: str, level: str):
    if level not in LEVELS:
        raise HTTPException(400, f"level must be one of {LEVELS}")
    d = _job_dir(job_id)
    if not (d / "score.json").exists():
        raise HTTPException(409, "job not finished")
    title = json.loads((d / "status.json").read_text()).get("title", "Drums")
    return simplify(load_score(d), level), title


@app.get("/api/jobs/{job_id}/score.json")
def score_json(job_id: str, level: str = "expert") -> dict:
    s, _ = _level_score(job_id, level)
    return s.to_dict()


@app.get("/api/jobs/{job_id}/score.musicxml")
def score_xml(job_id: str, level: str = "expert") -> Response:
    s, title = _level_score(job_id, level)
    xml = to_musicxml(s, f"{title} – {LEVEL_NAMES[level]}")
    return Response(
        xml,
        media_type="application/vnd.recordare.musicxml+xml",
        headers={"Content-Disposition": f'attachment; filename="drums-{level}.musicxml"'},
    )


@app.get("/api/jobs/{job_id}/score.mid")
def score_midi(job_id: str, level: str = "expert") -> Response:
    s, _ = _level_score(job_id, level)
    return Response(
        to_midi(s),
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="drums-{level}.mid"'},
    )


@app.get("/api/jobs/{job_id}/drums.wav")
def drums_audio(job_id: str) -> FileResponse:
    p = _job_dir(job_id) / "drums.wav"
    if not p.exists():
        raise HTTPException(409, "job not finished")
    return FileResponse(p, media_type="audio/wav")
