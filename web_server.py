"""Ultra-fast FastAPI web server for PDF/Image/Camera/DOCX/TXT/MD -> Greek MP3.

Serves a lightweight (~18 KB) mobile-first PWA frontend directly over HTTPS with zero
Streamlit bundle overhead, backed by the same BackgroundJobManager, extractor, cleaner,
translator, and Greek TTS pipeline (Athina, Nestoras, offline Joy 22 kHz).
"""

from __future__ import annotations

import io
import os
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from extractor import (
    ALL_SUPPORTED_EXTENSIONS,
    LARGE_SCANNED_PDF_PAGE_WARNING,
    infer_effective_filename,
    inspect_pdf_stream,
)
from job_manager import BackgroundJobManager, JobRequest, JobSnapshot
from ocr_engine import DEFAULT_OCR_DPI, DEFAULT_OCR_LANG, OCR_LANGUAGES
from translator import LANGUAGE_NAMES_EL, PROVIDER_LABELS, get_available_providers
from tts_engine import (
    DEFAULT_CHUNKS_PER_PART,
    DEFAULT_CONCURRENCY,
    DEFAULT_TTS_CHUNK_SIZE,
    DEFAULT_VOICE,
    GREEK_VOICES,
    check_ffmpeg_available,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
WEB_UI_DIR = BASE_DIR / "web_ui"
INDEX_HTML_PATH = WEB_UI_DIR / "index.html"

app = FastAPI(title="PDF σε Ελληνικό MP3", docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=500)


class CachedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = "public, max-age=86400"
        return response


if STATIC_DIR.exists():
    app.mount("/static", CachedStaticFiles(directory=str(STATIC_DIR)), name="static")

_JOB_MANAGER = BackgroundJobManager()


def _server_has_ocr() -> bool:
    return shutil.which("tesseract") is not None and shutil.which("pdftoppm") is not None


def _serialize_snapshot(snap: JobSnapshot) -> dict[str, Any]:
    now = time.time()
    elapsed = max(0, int((snap.finished_at or now) - snap.created_at))
    return {
        "job_id": snap.job_id,
        "title": snap.title,
        "status": snap.status,
        "progress": snap.progress,
        "phase_label": snap.phase_label,
        "created_at": snap.created_at,
        "updated_at": snap.updated_at,
        "finished_at": snap.finished_at,
        "elapsed_seconds": elapsed,
        "error": snap.error,
        "is_zip": snap.is_zip,
        "output_filename": snap.output_filename,
        "mime_type": snap.mime_type,
        "text_filename": snap.text_filename,
        "part_count": snap.part_count,
        "processed_pages": snap.processed_pages,
        "native_pages": snap.native_pages,
        "ocr_pages": snap.ocr_pages,
        "detected_language": snap.detected_language,
        "detected_language_label": LANGUAGE_NAMES_EL.get(
            snap.detected_language, snap.detected_language
        ),
        "was_translated": snap.was_translated,
        "translation_provider": snap.translation_provider,
        "total_tts_chunks": snap.total_tts_chunks,
        "edge_tts_chunks": snap.edge_tts_chunks,
        "gtts_chunks": snap.gtts_chunks,
        "piper_chunks": snap.piper_chunks,
        "text_char_count": snap.text_char_count,
        "text_preview": snap.text_preview,
        "warnings": snap.warnings,
        "audio_ready": bool(snap.status == "completed" and snap.output_path and snap.output_path.exists()),
    }


def _content_disposition_attachment(filename: str) -> str:
    safe_ascii = "".join(c if 32 <= ord(c) < 127 and c not in {'"', "\\"} else "_" for c in filename)
    encoded = quote(filename, safe="")
    return f'attachment; filename="{safe_ascii or "audio.mp3"}"; filename*=UTF-8\'\'{encoded}'


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="UI file missing")
    return HTMLResponse(
        content=INDEX_HTML_PATH.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/manifest.json")
async def serve_manifest() -> JSONResponse:
    manifest = {
        "id": "/",
        "name": "PDF σε Ελληνικό MP3",
        "short_name": "PDF σε MP3",
        "description": "Μετατροπή PDF, εικόνων, κάμερας & εγγράφων σε ελληνικό MP3 με OCR και αυτόματη μετάφραση.",
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "orientation": "portrait-primary",
        "background_color": "#0B1120",
        "theme_color": "#0B1120",
        "lang": "el",
        "icons": [
            {"src": "/static/icon-192x192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
            {"src": "/static/icon-512x512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
            {"src": "/static/icon-maskable-192.png", "sizes": "192x192", "type": "image/png", "purpose": "maskable"},
            {"src": "/static/icon-maskable-512.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
        ],
    }
    return JSONResponse(
        content=manifest,
        media_type="application/manifest+json",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/sw.js")
async def serve_sw() -> Response:
    sw_js = """const CACHE_NAME = "pdf2mp3-fast-v1";
const STATIC_ASSETS = [
  "/manifest.json",
  "/static/app-bg.webp",
  "/static/app-bg.jpg",
  "/static/icon-192x192.png",
  "/static/icon-512x512.png",
  "/static/icon-maskable-192.png",
  "/static/icon-maskable-512.png",
  "/static/apple-touch-icon-opaque.png",
  "/static/favicon.ico"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((c) => c.addAll(STATIC_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/")) return;

  if (url.pathname.startsWith("/static/")) {
    event.respondWith(
      caches.match(event.request).then((cached) =>
        cached || fetch(event.request).then((res) => {
          if (res && res.status === 200) {
            const copy = res.clone();
            caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
          }
          return res;
        })
      )
    );
    return;
  }

  // Network-first for HTML shell so updates land instantly while staying resilient offline
  event.respondWith(
    fetch(event.request)
      .then((res) => {
        if (res && res.status === 200) {
          const copy = res.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, copy));
        }
        return res;
      })
      .catch(() => caches.match(event.request))
  );
});
"""
    return Response(
        content=sw_js,
        media_type="application/javascript; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/favicon.ico")
async def serve_favicon() -> FileResponse:
    ico = STATIC_DIR / "favicon.ico"
    if not ico.exists():
        raise HTTPException(status_code=404)
    return FileResponse(ico, media_type="image/x-icon", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    return {"ok": True}


@app.get("/api/capabilities")
async def api_capabilities() -> dict[str, Any]:
    ffmpeg_ok, ffmpeg_msg = check_ffmpeg_available()
    providers = get_available_providers()
    return {
        "ffmpeg_ok": ffmpeg_ok,
        "ffmpeg_message": ffmpeg_msg,
        "server_ocr": _server_has_ocr(),
        "voices": [
            {"id": vid, "label": label}
            for vid, label in GREEK_VOICES.items()
        ],
        "default_voice": DEFAULT_VOICE,
        "ocr_languages": [
            {"id": lid, "label": label}
            for lid, label in OCR_LANGUAGES.items()
        ],
        "default_ocr_lang": DEFAULT_OCR_LANG,
        "default_ocr_dpi": DEFAULT_OCR_DPI,
        "providers": [
            {"id": pid, "label": PROVIDER_LABELS.get(pid, pid)}
            for pid in providers
        ],
        "default_chunk_size": DEFAULT_TTS_CHUNK_SIZE,
        "default_concurrency": DEFAULT_CONCURRENCY,
        "default_chunks_per_part": DEFAULT_CHUNKS_PER_PART,
        "large_scanned_pdf_warning": LARGE_SCANNED_PDF_PAGE_WARNING,
    }


@app.post("/api/inspect-pdf")
async def api_inspect_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Το αρχείο PDF είναι κενό.")
    try:
        page_count, likely_scanned = inspect_pdf_stream(
            io.BytesIO(raw),
            file_size_bytes=len(raw),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Δεν ήταν δυνατή η ανάγνωση του PDF: {exc}") from exc

    return {
        "page_count": page_count,
        "likely_scanned": likely_scanned,
        "file_size": len(raw),
        "large_scanned_warning": LARGE_SCANNED_PDF_PAGE_WARNING,
    }


@app.post("/api/jobs")
async def api_create_job(
    input_mode: str = Form("doc"),
    files: list[UploadFile] = File(default=[]),
    ocr_text: str = Form(""),
    ocr_title: str = Form("eggrafo"),
    start_page: str = Form(""),
    end_page: str = Form(""),
    ocr_lang: str = Form(DEFAULT_OCR_LANG),
    ocr_dpi: int = Form(DEFAULT_OCR_DPI),
    auto_translate: bool = Form(True),
    translation_provider: str = Form("google"),
    voice: str = Form(DEFAULT_VOICE),
    rate_percent: int = Form(0),
    tts_chunk_size: int = Form(DEFAULT_TTS_CHUNK_SIZE),
    max_concurrency: int = Form(DEFAULT_CONCURRENCY),
    split_into_parts: bool = Form(False),
    chunks_per_part: int = Form(DEFAULT_CHUNKS_PER_PART),
) -> dict[str, Any]:
    items_payload: list[tuple[str, bytes]] = []
    effective_mode = input_mode

    if ocr_text.strip():
        safe_title = Path(ocr_title or "eggrafo").stem or "eggrafo"
        items_payload.append((f"{safe_title}.txt", ocr_text.strip().encode("utf-8")))
        effective_mode = "doc"
    else:
        for upload in files:
            raw = await upload.read()
            if not raw:
                continue
            effective_name = infer_effective_filename(
                filename=upload.filename or "document",
                mime_type=upload.content_type or "",
                header_bytes=raw[:16],
            )
            ext = Path(effective_name).suffix.lower()
            if ext not in ALL_SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Μη υποστηριζόμενος τύπος αρχείου: {upload.filename or effective_name}. "
                        "Επιλέξτε PDF, DOCX, TXT, MD ή εικόνα (JPG, PNG, WEBP)."
                    ),
                )
            items_payload.append((effective_name, raw))

    if not items_payload:
        raise HTTPException(status_code=400, detail="Επιλέξτε τουλάχιστον ένα αρχείο ή φωτογραφία.")

    parsed_start = int(start_page) if start_page.strip().isdigit() else None
    parsed_end = int(end_page) if end_page.strip().isdigit() else None
    if parsed_start is not None and parsed_end is not None and parsed_end < parsed_start:
        parsed_end = parsed_start

    job_req = JobRequest(
        input_mode=effective_mode,
        items=items_payload,
        start_page=parsed_start,
        end_page=parsed_end,
        ocr_lang=ocr_lang if ocr_lang in OCR_LANGUAGES else DEFAULT_OCR_LANG,
        ocr_dpi=max(150, min(300, int(ocr_dpi))),
        auto_translate=bool(auto_translate),
        translation_provider=translation_provider,
        voice=voice if voice in GREEK_VOICES else DEFAULT_VOICE,
        rate_percent=max(-50, min(50, int(rate_percent))),
        tts_chunk_size=max(1500, min(3500, int(tts_chunk_size))),
        max_concurrency=max(1, min(5, int(max_concurrency))),
        split_into_parts=bool(split_into_parts),
        chunks_per_part=max(2, min(20, int(chunks_per_part))),
        secrets=dict(os.environ),
    )
    job_id = _JOB_MANAGER.submit(job_req)
    snap = _JOB_MANAGER.get_job(job_id)
    return {"job_id": job_id, "job": _serialize_snapshot(snap) if snap else None}


class MyJobsRequest(BaseModel):
    job_ids: list[str] = []


@app.post("/api/jobs/mine")
async def api_list_my_jobs(body: MyJobsRequest) -> dict[str, Any]:
    jobs = _JOB_MANAGER.list_jobs_by_ids(body.job_ids[:20], limit=6)
    return {"jobs": [_serialize_snapshot(j) for j in jobs]}


@app.get("/api/jobs/{job_id}")
async def api_get_job(job_id: str) -> dict[str, Any]:
    snap = _JOB_MANAGER.get_job(job_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="Η εργασία δεν βρέθηκε ή έληξε από τον server.")
    return {"job": _serialize_snapshot(snap)}


@app.get("/api/jobs/{job_id}/audio")
async def api_download_audio(job_id: str, download: bool = False) -> FileResponse:
    snap = _JOB_MANAGER.get_job(job_id)
    if snap is None or snap.status != "completed" or not snap.output_path or not snap.output_path.exists():
        raise HTTPException(status_code=404, detail="Το αρχείο ήχου δεν είναι διαθέσιμο.")
    headers: dict[str, str] = {"Cache-Control": "private, max-age=3600"}
    if download:
        headers["Content-Disposition"] = _content_disposition_attachment(snap.output_filename)
    return FileResponse(
        path=snap.output_path,
        media_type=snap.mime_type or "audio/mpeg",
        headers=headers,
    )


@app.get("/api/jobs/{job_id}/text")
async def api_download_text(job_id: str) -> FileResponse:
    snap = _JOB_MANAGER.get_job(job_id)
    if snap is None or snap.status != "completed" or not snap.text_path or not snap.text_path.exists():
        raise HTTPException(status_code=404, detail="Το αρχείο κειμένου δεν είναι διαθέσιμο.")
    return FileResponse(
        path=snap.text_path,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": _content_disposition_attachment(snap.text_filename or "text_el.txt"),
            "Cache-Control": "private, max-age=3600",
        },
    )


if __name__ == "__main__":
    import uvicorn

    host = "0.0.0.0" if os.environ.get("K_SERVICE") else "127.0.0.1"
    port = int(os.environ.get("PORT", "8080"))
    print(f"Starting server at http://localhost:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
