"""Server-side background job manager so conversions survive mobile sleep & browser disconnects.

Jobs execute in daemon threads decoupled from Streamlit's browser WebSocket lifecycle.
Outputs (MP3/ZIP + Greek TXT) are written to a temporary server directory and cleaned up
automatically after TTL expiry or when exceeding MAX_STORED_JOBS.
"""

from __future__ import annotations

import gc
import json
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from cleaner import clean_text
from extractor import ExtractionResult, extract_from_document, extract_from_images
from ocr_engine import SUPPORTED_IMAGE_EXTENSIONS
from translator import translate_to_greek
from tts_engine import generate_greek_audio, sanitize_filename

JOB_TTL_SECONDS = 2 * 60 * 60  # 2 hours
MAX_STORED_JOBS = 10


@dataclass
class JobRequest:
    """Self-contained conversion request copied before launching a background thread."""

    input_mode: str  # "doc", "images", or "camera"
    items: list[tuple[str, bytes]]  # ordered (effective_filename, raw_bytes)
    start_page: int | None = None
    end_page: int | None = None
    ocr_lang: str = "eng+ell"
    ocr_dpi: int = 220
    auto_translate: bool = True
    translation_provider: str = "google"
    voice: str = "el-GR-AthinaNeural"
    rate_percent: int = 0
    tts_chunk_size: int = 2500
    max_concurrency: int = 5
    split_into_parts: bool = False
    chunks_per_part: int = 10
    secrets: dict[str, Any] = field(default_factory=dict)


@dataclass
class JobSnapshot:
    """Immutable-style snapshot of a background job's state for UI rendering."""

    job_id: str
    title: str
    status: str  # "queued", "running", "completed", "failed"
    progress: int = 0
    phase_label: str = "Προετοιμασία..."
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None

    # Output artifacts on disk
    output_path: Path | None = None
    text_path: Path | None = None
    is_zip: bool = False
    output_filename: str = ""
    mime_type: str = "audio/mpeg"
    text_filename: str = ""
    part_count: int = 1

    # Pipeline telemetry
    processed_pages: int = 0
    native_pages: int = 0
    ocr_pages: int = 0
    detected_language: str = "unknown"
    was_translated: bool = False
    translation_provider: str = "none"
    total_tts_chunks: int = 0
    edge_tts_chunks: int = 0
    gtts_chunks: int = 0
    piper_chunks: int = 0
    text_char_count: int = 0
    text_preview: str = ""
    warnings: list[str] = field(default_factory=list)


def _extract_request_items(
    request: JobRequest,
    progress_callback: Any,
) -> tuple[ExtractionResult, str]:
    """Run Phase 1 extraction/OCR on the pre-copied input items."""
    if request.input_mode == "camera":
        res = extract_from_images(
            request.items,
            ocr_lang=request.ocr_lang,
            progress_callback=progress_callback,
        )
        return res, "fotografia_selidas"

    image_files: list[tuple[str, bytes]] = []
    doc_files: list[tuple[str, bytes]] = []

    for effective_name, raw in request.items:
        ext = Path(effective_name).suffix.lower()
        if ext in SUPPORTED_IMAGE_EXTENSIONS:
            image_files.append((effective_name, raw))
        else:
            doc_files.append((effective_name, raw))

    if image_files and not doc_files:
        base_name = sanitize_filename(image_files[0][0], fallback="eikones")
        res = extract_from_images(
            image_files,
            ocr_lang=request.ocr_lang,
            progress_callback=progress_callback,
        )
        return res, base_name

    if len(doc_files) == 1 and not image_files:
        fname, raw = doc_files[0]
        base_name = sanitize_filename(fname, fallback="eggrafo")
        res = extract_from_document(
            filename=fname,
            file_bytes=raw,
            start_page=request.start_page,
            end_page=request.end_page,
            ocr_lang=request.ocr_lang,
            ocr_dpi=request.ocr_dpi,
            enable_ocr=True,
            progress_callback=progress_callback,
        )
        return res, base_name

    all_texts: list[str] = []
    all_warnings: list[str] = []
    total_pages = processed_pages = native_pages = ocr_pages = 0
    is_markdown = False

    total_items = len(request.items)
    base_name = sanitize_filename(request.items[0][0], fallback="arxeia")

    for idx, (fname, raw) in enumerate(request.items, start=1):
        def _item_cb(cur: int, tot: int, msg: str, _idx: int = idx) -> None:
            frac = ((_idx - 1) + (cur / max(1, tot))) / max(1, total_items)
            progress_callback(int(frac * 100), 100, f"[{_idx}/{total_items}] {msg}")

        item_res = extract_from_document(
            filename=fname,
            file_bytes=raw,
            start_page=request.start_page if len(doc_files) == 1 and Path(fname).suffix.lower() == ".pdf" else None,
            end_page=request.end_page if len(doc_files) == 1 and Path(fname).suffix.lower() == ".pdf" else None,
            ocr_lang=request.ocr_lang,
            ocr_dpi=request.ocr_dpi,
            enable_ocr=True,
            progress_callback=_item_cb,
        )
        if item_res.text.strip():
            all_texts.append(item_res.text.strip())
        all_warnings.extend(item_res.warnings)
        total_pages += item_res.total_pages
        processed_pages += item_res.processed_pages
        native_pages += item_res.native_pages
        ocr_pages += item_res.ocr_pages
        is_markdown = is_markdown or item_res.is_markdown
        gc.collect()

    return (
        ExtractionResult(
            text="\n\n".join(all_texts),
            total_pages=total_pages,
            processed_pages=processed_pages,
            native_pages=native_pages,
            ocr_pages=ocr_pages,
            is_markdown=is_markdown,
            warnings=all_warnings,
        ),
        base_name,
    )


class BackgroundJobManager:
    """Thread-safe manager for server-side conversion jobs."""

    def __init__(
        self,
        base_dir: Path | None = None,
        ttl_seconds: int = JOB_TTL_SECONDS,
        max_stored_jobs: int = MAX_STORED_JOBS,
    ) -> None:
        self._base_dir = base_dir or (Path(tempfile.gettempdir()) / "pdf2mp3_jobs")
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._ttl_seconds = ttl_seconds
        self._max_stored_jobs = max(1, int(max_stored_jobs))
        self._lock = threading.Lock()
        self._jobs: dict[str, JobSnapshot] = {}
        self._load_existing_completed_jobs()

    def _meta_path(self, job_id: str) -> Path:
        return self._base_dir / job_id / "meta.json"

    def _persist_meta(self, snap: JobSnapshot) -> None:
        job_dir = self._base_dir / snap.job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "job_id": snap.job_id,
            "title": snap.title,
            "status": snap.status,
            "progress": snap.progress,
            "phase_label": snap.phase_label,
            "created_at": snap.created_at,
            "updated_at": snap.updated_at,
            "finished_at": snap.finished_at,
            "error": snap.error,
            "output_path": str(snap.output_path) if snap.output_path else None,
            "text_path": str(snap.text_path) if snap.text_path else None,
            "is_zip": snap.is_zip,
            "output_filename": snap.output_filename,
            "mime_type": snap.mime_type,
            "text_filename": snap.text_filename,
            "part_count": snap.part_count,
            "processed_pages": snap.processed_pages,
            "native_pages": snap.native_pages,
            "ocr_pages": snap.ocr_pages,
            "detected_language": snap.detected_language,
            "was_translated": snap.was_translated,
            "translation_provider": snap.translation_provider,
            "total_tts_chunks": snap.total_tts_chunks,
            "edge_tts_chunks": snap.edge_tts_chunks,
            "gtts_chunks": snap.gtts_chunks,
            "piper_chunks": snap.piper_chunks,
            "text_char_count": snap.text_char_count,
            "text_preview": snap.text_preview,
            "warnings": snap.warnings,
        }
        tmp_meta = job_dir / "meta.json.tmp"
        tmp_meta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_meta.replace(self._meta_path(snap.job_id))

    def _load_existing_completed_jobs(self) -> None:
        """Reload completed jobs from disk if the Streamlit process restarted cleanly."""
        if not self._base_dir.exists():
            return
        now = time.time()
        for child in self._base_dir.iterdir():
            if not child.is_dir():
                continue
            meta_file = child / "meta.json"
            if not meta_file.exists():
                continue
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                created_at = float(data.get("created_at", 0))
                if now - created_at > self._ttl_seconds:
                    shutil.rmtree(child, ignore_errors=True)
                    continue
                if data.get("status") != "completed":
                    continue
                out_p = Path(data["output_path"]) if data.get("output_path") else None
                txt_p = Path(data["text_path"]) if data.get("text_path") else None
                if not out_p or not out_p.exists():
                    continue
                snap = JobSnapshot(
                    job_id=data["job_id"],
                    title=data.get("title", "audio"),
                    status="completed",
                    progress=100,
                    phase_label=data.get("phase_label", "✅ Ολοκληρώθηκε επιτυχώς!"),
                    created_at=created_at,
                    updated_at=float(data.get("updated_at", created_at)),
                    finished_at=data.get("finished_at"),
                    output_path=out_p,
                    text_path=txt_p if txt_p and txt_p.exists() else None,
                    is_zip=bool(data.get("is_zip", False)),
                    output_filename=data.get("output_filename", out_p.name),
                    mime_type=data.get("mime_type", "audio/mpeg"),
                    text_filename=data.get("text_filename", "text_el.txt"),
                    part_count=int(data.get("part_count", 1)),
                    processed_pages=int(data.get("processed_pages", 0)),
                    native_pages=int(data.get("native_pages", 0)),
                    ocr_pages=int(data.get("ocr_pages", 0)),
                    detected_language=data.get("detected_language", "unknown"),
                    was_translated=bool(data.get("was_translated", False)),
                    translation_provider=data.get("translation_provider", "none"),
                    total_tts_chunks=int(data.get("total_tts_chunks", 0)),
                    edge_tts_chunks=int(data.get("edge_tts_chunks", 0)),
                    gtts_chunks=int(data.get("gtts_chunks", 0)),
                    piper_chunks=int(data.get("piper_chunks", 0)),
                    text_char_count=int(data.get("text_char_count", 0)),
                    text_preview=data.get("text_preview", ""),
                    warnings=list(data.get("warnings") or []),
                )
                self._jobs[snap.job_id] = snap
            except Exception:
                continue

    def cleanup_old_jobs(self) -> None:
        """Prune expired or excess finished jobs to keep RAM and disk tidy."""
        now = time.time()
        to_delete: list[str] = []
        with self._lock:
            finished = sorted(
                (
                    j
                    for j in self._jobs.values()
                    if j.status in {"completed", "failed"}
                ),
                key=lambda x: x.created_at,
                reverse=True,
            )
            for idx, job in enumerate(finished):
                expired = (now - job.created_at) > self._ttl_seconds
                over_limit = idx >= self._max_stored_jobs
                if expired or over_limit:
                    to_delete.append(job.job_id)

            for jid in to_delete:
                self._jobs.pop(jid, None)

        for jid in to_delete:
            shutil.rmtree(self._base_dir / jid, ignore_errors=True)

    def submit(self, request: JobRequest) -> str:
        """Start a new background conversion job and return an unguessable secret job token."""
        self.cleanup_old_jobs()
        job_id = secrets.token_urlsafe(16)
        first_name = request.items[0][0] if request.items else "eggrafo"
        title = sanitize_filename(first_name, fallback="eggrafo")

        snap = JobSnapshot(
            job_id=job_id,
            title=title,
            status="queued",
            progress=1,
            phase_label="Εκκίνηση εργασίας στο παρασκήνιο...",
        )
        with self._lock:
            self._jobs[job_id] = snap
        self._persist_meta(snap)

        worker = threading.Thread(
            target=self._run_job,
            args=(job_id, request),
            name=f"pdf2mp3-{job_id[:8]}",
            daemon=True,
        )
        worker.start()
        return job_id

    def get_job(self, job_id: str | None) -> JobSnapshot | None:
        if not job_id:
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return JobSnapshot(**job.__dict__)

    def list_jobs_by_ids(self, job_ids: Sequence[str], limit: int = 5) -> list[JobSnapshot]:
        """Return snapshots strictly for the caller's own job IDs (per-user privacy isolation)."""
        if not job_ids:
            return []
        unique_ids = set(job_ids)
        with self._lock:
            matched = [
                JobSnapshot(**job.__dict__)
                for jid, job in self._jobs.items()
                if jid in unique_ids
            ]
        matched.sort(key=lambda x: x.created_at, reverse=True)
        return matched[:limit]

    def list_recent_jobs(self, limit: int = 5) -> list[JobSnapshot]:
        with self._lock:
            ordered = sorted(
                self._jobs.values(),
                key=lambda x: x.created_at,
                reverse=True,
            )[:limit]
            return [JobSnapshot(**j.__dict__) for j in ordered]

    def _update_progress(self, job_id: str, pct: float, label: str) -> None:
        clamped = max(0, min(100, int(pct)))
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.status = "running"
            job.progress = clamped
            job.phase_label = label
            job.updated_at = time.time()

    def _run_job(self, job_id: str, request: JobRequest) -> None:
        job_dir = self._base_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Phase 1: Extraction / OCR (0 -> 25%)
            self._update_progress(job_id, 2, "1/4 • Εξαγωγή κειμένου / OCR...")

            def _extract_cb(done: int, total: int, msg: str) -> None:
                ratio = done / max(1, total)
                self._update_progress(job_id, 2 + ratio * 23, f"1/4 • {msg}")

            extraction_res, base_name = _extract_request_items(request, _extract_cb)
            # Release raw uploaded bytes immediately after extraction to save RAM!
            request.items.clear()
            gc.collect()

            if not extraction_res.text.strip():
                raise ValueError(
                    "Δεν εντοπίστηκε αναγνώσιμο κείμενο στο αρχείο ή τη φωτογραφία. "
                    "Δοκιμάστε πιο καθαρή εικόνα ή διαφορετική γλώσσα OCR."
                )

            # Phase 2: Cleaning (25 -> 35%)
            self._update_progress(job_id, 28, "2/4 • Καθαρισμός ακαδημαϊκού κειμένου...")
            cleaned_text = clean_text(
                extraction_res.text,
                strip_markdown=extraction_res.is_markdown,
            )
            if not cleaned_text.strip():
                raise ValueError("Μετά τον καθαρισμό δεν απέμεινε αναγνώσιμο κείμενο.")
            self._update_progress(job_id, 35, "2/4 • Ο καθαρισμός ολοκληρώθηκε.")

            # Phase 3: Language detection & Translation (35 -> 60%)
            self._update_progress(
                job_id, 36, "3/4 • Εντοπισμός γλώσσας & μετάφραση στα ελληνικά..."
            )

            def _translate_cb(done: int, total: int, msg: str) -> None:
                ratio = done / max(1, total)
                self._update_progress(job_id, 36 + ratio * 24, f"3/4 • {msg}")

            translation_res = translate_to_greek(
                text=cleaned_text,
                enabled=request.auto_translate,
                provider=request.translation_provider,
                chunk_size=min(3500, max(1500, request.tts_chunk_size)),
                secrets=request.secrets,
                progress_callback=_translate_cb,
            )
            final_text = clean_text(translation_res.text)
            self._update_progress(job_id, 60, "3/4 • Ετοιμασία ελληνικού κειμένου ολοκληρώθηκε.")

            # Phase 4: Greek TTS & ffmpeg merge (60 -> 100%)
            self._update_progress(job_id, 62, "4/4 • Δημιουργία ελληνικού ήχου (MP3)...")

            def _tts_cb(done: int, total: int, msg: str) -> None:
                ratio = done / max(1, total)
                self._update_progress(job_id, 62 + ratio * 36, f"4/4 • {msg}")

            tts_res = generate_greek_audio(
                text=final_text,
                base_filename=base_name,
                voice=request.voice,
                rate_percent=request.rate_percent,
                chunk_size=request.tts_chunk_size,
                max_concurrency=request.max_concurrency,
                split_into_parts=request.split_into_parts,
                chunks_per_part=request.chunks_per_part,
                progress_callback=_tts_cb,
            )

            output_path = job_dir / tts_res.output_filename
            output_path.write_bytes(tts_res.audio_bytes)

            text_filename = f"{sanitize_filename(base_name)}_el.txt"
            text_path = job_dir / text_filename
            text_path.write_text(final_text, encoding="utf-8")

            combined_warnings = (
                list(extraction_res.warnings)
                + list(translation_res.warnings)
                + list(tts_res.warnings)
            )
            now = time.time()

            with self._lock:
                job = self._jobs[job_id]
                job.title = base_name
                job.status = "completed"
                job.progress = 100
                job.phase_label = "✅ Ολοκληρώθηκε επιτυχώς!"
                job.updated_at = now
                job.finished_at = now
                job.output_path = output_path
                job.text_path = text_path
                job.is_zip = tts_res.is_zip
                job.output_filename = tts_res.output_filename
                job.mime_type = tts_res.mime_type
                job.text_filename = text_filename
                job.part_count = tts_res.part_count
                job.processed_pages = extraction_res.processed_pages
                job.native_pages = extraction_res.native_pages
                job.ocr_pages = extraction_res.ocr_pages
                job.detected_language = translation_res.detected_language
                job.was_translated = translation_res.was_translated
                job.translation_provider = translation_res.provider
                job.total_tts_chunks = tts_res.total_chunks
                job.edge_tts_chunks = tts_res.edge_tts_chunks
                job.gtts_chunks = tts_res.gtts_chunks
                job.piper_chunks = tts_res.piper_chunks
                job.text_char_count = len(final_text)
                job.text_preview = final_text[:12000]
                job.warnings = combined_warnings
                completed_snap = JobSnapshot(**job.__dict__)
                self._persist_meta(completed_snap)

            self.cleanup_old_jobs()
            gc.collect()
        except Exception as exc:
            now = time.time()
            with self._lock:
                job = self._jobs[job_id]
                job.status = "failed"
                job.error = str(exc)
                job.phase_label = "❌ Αποτυχία επεξεργασίας"
                job.updated_at = now
                job.finished_at = now
                failed_snap = JobSnapshot(**job.__dict__)
                self._persist_meta(failed_snap)
            gc.collect()
