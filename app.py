"""Mobile-first Greek Streamlit app: PDF / Image / Camera / DOCX / TXT / MD -> Greek MP3.

Conversions run in server-side background threads via BackgroundJobManager so locking
your phone screen or switching apps never interrupts processing. Reopening the tab
automatically reconnects via the ?job=<id> URL parameter or the Recent Jobs panel.
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

STATIC_DIR = Path(__file__).resolve().parent / "static"
APP_ICON_PATH = STATIC_DIR / "icon-192x192.png"

from extractor import (
    ALL_SUPPORTED_EXTENSIONS,
    LARGE_SCANNED_PDF_PAGE_WARNING,
    infer_effective_filename,
    inspect_pdf_stream,
)
from job_manager import BackgroundJobManager, JobRequest, JobSnapshot
from ocr_engine import (
    DEFAULT_OCR_DPI,
    DEFAULT_OCR_LANG,
    OCR_LANGUAGES,
)
from translator import (
    LANGUAGE_NAMES_EL,
    PROVIDER_LABELS,
    get_available_providers,
)
from tts_engine import (
    DEFAULT_CHUNKS_PER_PART,
    DEFAULT_CONCURRENCY,
    DEFAULT_TTS_CHUNK_SIZE,
    DEFAULT_VOICE,
    GREEK_VOICES,
)


def _stretch_kwargs(widget_fn: Any) -> dict[str, Any]:
    """Return modern width='stretch' on Streamlit >=1.50 or use_container_width on older versions."""
    params = inspect.signature(widget_fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def _render_audio(audio_bytes: bytes, autoplay: bool = False) -> None:
    """Render st.audio with autoplay when supported by the installed Streamlit version."""
    params = inspect.signature(st.audio).parameters
    kwargs: dict[str, Any] = {"format": "audio/mpeg"}
    if "autoplay" in params:
        kwargs["autoplay"] = autoplay
    st.audio(audio_bytes, **kwargs)


def _safe_secrets() -> dict[str, Any]:
    """Read st.secrets safely without crashing if no secrets.toml exists."""
    try:
        return dict(st.secrets)
    except Exception:
        return {}


@st.cache_resource
def _get_job_manager() -> BackgroundJobManager:
    """Process-wide singleton surviving browser disconnects and phone sleep."""
    return BackgroundJobManager()


@st.cache_data(show_spinner=False)
def _get_environment_status() -> tuple[tuple[bool, str], tuple[bool, str]]:
    """Fast PATH check on startup (avoids spawning slow subprocesses before first paint)."""
    import shutil

    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffmpeg_msg = (
        "Το ffmpeg είναι διαθέσιμο."
        if ffmpeg_ok
        else "Δεν βρέθηκε το ffmpeg στο σύστημα (προσθέστε `ffmpeg` στο packages.txt)."
    )
    missing_ocr = [
        pkg
        for bin_name, pkg in (("tesseract", "tesseract-ocr"), ("pdftoppm", "poppler-utils"))
        if shutil.which(bin_name) is None
    ]
    if missing_ocr:
        ocr_status = (False, f"Λείπουν πακέτα συστήματος για OCR: {', '.join(missing_ocr)}.")
    else:
        ocr_status = (True, "Το περιβάλλον OCR είναι έτοιμο.")
    return (ffmpeg_ok, ffmpeg_msg), ocr_status


def _get_header_icon_src() -> str:
    if not APP_ICON_PATH.exists():
        return ""
    return "./app/static/icon-192x192.png"


def _inject_mobile_css() -> None:
    """Apply fixed full-screen background, dark overlay, and glassmorphism mobile-first styling."""
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
        }
        html, body {
            background-color: #0B1120;
            color: #F8FAFC;
        }
        body {
            isolation: isolate;
        }
        /* Fixed full-bleed background layer (stays fixed during scroll on desktop & mobile) */
        body::before {
            content: "";
            position: fixed;
            inset: 0;
            z-index: -2;
            pointer-events: none;
            background-color: #0B1120;
            background-image: url("./app/static/app-bg.jpg");
            background-image: image-set(
                url("./app/static/app-bg.webp") type("image/webp"),
                url("./app/static/app-bg.jpg") type("image/jpeg")
            );
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            transform: translateZ(0);
        }
        /* Subtle dark scrim overlay so content stays crisp and comfortable to read */
        body::after {
            content: "";
            position: fixed;
            inset: 0;
            z-index: -1;
            pointer-events: none;
            background: linear-gradient(
                180deg,
                rgba(7, 11, 26, 0.44) 0%,
                rgba(10, 16, 36, 0.58) 55%,
                rgba(7, 12, 28, 0.72) 100%
            );
        }
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stBottom"] {
            background: transparent !important;
        }
        [data-testid="stHeader"] {
            background: rgba(9, 14, 30, 0.30) !important;
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
        }
        /* Frosted glass main panel */
        .block-container {
            max-width: 720px;
            margin: 1rem auto 2.5rem auto;
            padding: 1.4rem 1.35rem 2.2rem 1.35rem;
            background: rgba(12, 19, 38, 0.56);
            backdrop-filter: blur(10px) saturate(135%);
            -webkit-backdrop-filter: blur(10px) saturate(135%);
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 1.25rem;
            box-shadow: 0 20px 50px rgba(2, 6, 23, 0.52);
        }
        @media (max-width: 640px) {
            .block-container {
                margin: 0.5rem 0.45rem 2rem 0.45rem;
                padding: 1.1rem 0.95rem 1.85rem 0.95rem;
                border-radius: 1rem;
            }
        }
        .stApp,
        .stApp p,
        .stApp label,
        .stApp li,
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp [data-testid="stMarkdownContainer"] {
            color: #F8FAFC;
        }
        .stApp [data-testid="stCaptionContainer"],
        .stApp small {
            color: #CBD5E1;
        }
        /* Glassmorphism buttons with strong contrast */
        .stButton > button,
        .stDownloadButton > button {
            min-height: 3.2rem;
            font-size: 1.05rem;
            font-weight: 600;
            border-radius: 0.85rem;
            background: rgba(30, 41, 59, 0.78);
            color: #F8FAFC;
            border: 1px solid rgba(148, 163, 184, 0.42);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            box-shadow: 0 4px 14px rgba(2, 6, 23, 0.28);
            transition: background 0.18s ease, border-color 0.18s ease, transform 0.12s ease;
        }
        .stButton > button:hover:not(:disabled),
        .stDownloadButton > button:hover:not(:disabled) {
            background: rgba(51, 65, 85, 0.88);
            border-color: rgba(147, 197, 253, 0.7);
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.95) 0%, rgba(29, 78, 216, 0.95) 100%);
            border: 1px solid rgba(147, 197, 253, 0.55);
            color: #FFFFFF;
            box-shadow: 0 8px 22px rgba(37, 99, 235, 0.36);
        }
        .stButton > button[kind="primary"]:hover:not(:disabled),
        .stDownloadButton > button[kind="primary"]:hover:not(:disabled) {
            background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%);
            border-color: #BFDBFE;
        }
        .stButton > button:disabled,
        .stDownloadButton > button:disabled {
            background: rgba(30, 41, 59, 0.48);
            color: #94A3B8;
            border-color: rgba(148, 163, 184, 0.24);
        }
        .stButton > button:focus-visible,
        .stDownloadButton > button:focus-visible {
            outline: 2px solid #93C5FD;
            outline-offset: 2px;
        }
        /* Glass surfaces for uploader, expanders, alerts, inputs */
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stExpander"],
        [data-testid="stAlert"],
        [data-testid="stCameraInput"] > div {
            background: rgba(15, 23, 42, 0.72) !important;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 1px solid rgba(148, 163, 184, 0.34) !important;
            border-radius: 0.9rem !important;
        }
        [data-testid="stSelectbox"] > div > div,
        [data-testid="stNumberInput"] > div > div,
        textarea {
            background: rgba(15, 23, 42, 0.78) !important;
            border-color: rgba(148, 163, 184, 0.38) !important;
            color: #F8FAFC !important;
            border-radius: 0.7rem !important;
        }
        div[data-testid="stRadio"] [role="radiogroup"] {
            gap: 0.6rem;
        }
        div[data-testid="stRadio"] [role="radiogroup"] label {
            background: rgba(15, 23, 42, 0.64);
            border: 1px solid rgba(148, 163, 184, 0.32);
            border-radius: 0.7rem;
            padding: 0.35rem 0.75rem;
        }
        .app-header-card {
            background: linear-gradient(135deg, rgba(30, 41, 82, 0.84) 0%, rgba(37, 99, 235, 0.72) 100%);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(147, 197, 253, 0.34);
            box-shadow: 0 10px 28px rgba(2, 6, 23, 0.35);
            color: #FFFFFF;
            padding: 1.1rem 1.2rem;
            border-radius: 1rem;
            margin-bottom: 1.1rem;
            display: flex;
            align-items: center;
            gap: 0.95rem;
        }
        .app-header-icon {
            width: 64px;
            height: 64px;
            flex-shrink: 0;
            border-radius: 14px;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
        }
        .app-header-text h1 {
            margin: 0 0 0.3rem 0;
            font-size: 1.35rem;
            line-height: 1.25;
            color: #FFFFFF;
        }
        .app-header-text p {
            margin: 0;
            font-size: 0.92rem;
            opacity: 0.95;
            color: #EFF6FF;
        }
        .phase-caption {
            font-size: 0.95rem;
            font-weight: 600;
            margin-bottom: 0.3rem;
            color: #F8FAFC;
        }
        @media (forced-colors: active) {
            body::before,
            body::after {
                display: none;
            }
            .block-container,
            .app-header-card,
            .stButton > button,
            .stDownloadButton > button {
                background: Canvas !important;
                color: CanvasText !important;
                border: 1px solid CanvasText !important;
                backdrop-filter: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _inject_pwa_head_links() -> None:
    """Signal app_ready to top-level PWA wrapper and inject favicon/manifest links when direct."""
    components.html(
        """
        <script>
        (() => {
          try {
            if (window.top && window.top !== window) {
              window.top.postMessage(
                { source: "pdf2mp3", type: "app_ready" },
                "https://drepepaod.github.io"
              );
            }
          } catch (e) {}
          try {
            const doc = window.parent.document;
            if (!doc || !doc.head || doc.head.querySelector('[data-pdf2mp3-pwa="1"]')) return;
            const addTag = (tag, attrs) => {
              const el = doc.createElement(tag);
              el.setAttribute('data-pdf2mp3-pwa', '1');
              for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
              doc.head.appendChild(el);
            };
            addTag('link', { rel: 'manifest', href: '/app/static/manifest.json' });
            addTag('link', { rel: 'apple-touch-icon', sizes: '180x180', href: '/app/static/apple-touch-icon.png' });
            addTag('link', { rel: 'icon', type: 'image/png', sizes: '32x32', href: '/app/static/favicon-32x32.png' });
            addTag('link', { rel: 'icon', type: 'image/png', sizes: '64x64', href: '/app/static/favicon-64x64.png' });
            addTag('link', { rel: 'shortcut icon', href: '/app/static/favicon.ico' });
            addTag('meta', { name: 'theme-color', content: '#0B1120' });
            addTag('meta', { name: 'apple-mobile-web-app-capable', content: 'yes' });
            addTag('meta', { name: 'apple-mobile-web-app-title', content: 'PDF σε MP3' });
          } catch (e) {}
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def _inject_screen_wake_lock() -> None:
    """Best-effort Screen Wake Lock while a job is actively running in foreground."""
    components.html(
        """
        <script>
        (async () => {
          try {
            if ('wakeLock' in navigator && document.visibilityState === 'visible') {
              await navigator.wakeLock.request('screen');
            }
          } catch (e) {}
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def _notify_parent_active_job(job_id: str | None) -> None:
    """Sync active private job token with the top-level GitHub Pages PWA wrapper when embedded."""
    if not job_id:
        return
    payload = json.dumps({"source": "pdf2mp3", "type": "active_job", "jobId": job_id})
    components.html(
        f"""
        <script>
        (() => {{
          try {{
            if (window.top && window.top !== window) {{
              window.top.postMessage({payload}, "https://drepepaod.github.io");
            }}
          }} catch (e) {{}}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def _init_session_state() -> None:
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("active_job_id", None)
    st.session_state.setdefault("my_job_ids", [])
    st.session_state.setdefault("autoplayed_jobs", set())
    st.session_state.setdefault("camera_pages", [])
    st.session_state.setdefault("camera_counter", 0)
    st.session_state.setdefault("pdf_meta_cache", {})


def _register_my_job(job_id: str | None) -> None:
    """Record a job token in this user's own session list (never shared with other visitors)."""
    if not job_id:
        return
    my_ids: list[str] = st.session_state["my_job_ids"]
    if job_id in my_ids:
        my_ids.remove(job_id)
    my_ids.insert(0, job_id)
    del my_ids[10:]


def _render_header() -> None:
    icon_src = _get_header_icon_src()
    icon_html = (
        f'<img src="{icon_src}" alt="PDF σε MP3" class="app-header-icon" width="64" height="64" />'
        if icon_src
        else ""
    )
    st.markdown(
        f"""
        <div class="app-header-card">
            {icon_html}
            <div class="app-header-text">
                <h1>Κείμενο &amp; Εικόνα σε Ελληνικό MP3</h1>
                <p>
                    PDF, φωτογραφίες βιβλίου, κάμερα κινητού, Word ή κείμενο
                    &rarr; OCR &rarr; Καθαρισμός &rarr; Μετάφραση στα ελληνικά &rarr; Ήχος MP3
                    (τρέχει στο παρασκήνιο!)
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_environment_warnings() -> None:
    (ffmpeg_ok, ffmpeg_msg), (ocr_ok, ocr_msg) = _get_environment_status()
    if not ffmpeg_ok:
        st.error(f"⚠️ {ffmpeg_msg}")

    if not ocr_ok:
        st.warning(f"⚠️ {ocr_msg} (Το OCR σε εικόνες/σκαναρισμένα PDF ενδέχεται να μην λειτουργήσει.)")


def _resolve_upload_filename(upload_obj: Any) -> str:
    """Resolve effective filename with extension using name, MIME, and first 16 magic bytes."""
    header = b""
    try:
        upload_obj.seek(0)
        header = upload_obj.read(16) or b""
    except Exception:
        pass
    finally:
        try:
            upload_obj.seek(0)
        except Exception:
            pass
    return infer_effective_filename(
        filename=getattr(upload_obj, "name", "document"),
        mime_type=getattr(upload_obj, "type", "") or "",
        header_bytes=header,
    )


def _format_size_mb(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, size_bytes // 1024)} KB"


def _format_elapsed(seconds: float) -> str:
    secs = max(0, int(seconds))
    mins, rem = divmod(secs, 60)
    if mins > 0:
        return f"{mins}λ {rem:02d}δ"
    return f"{rem}δ"


def _set_active_job(job_id: str | None) -> None:
    st.session_state["active_job_id"] = job_id
    if job_id:
        _register_my_job(job_id)
    try:
        if job_id:
            st.query_params["job"] = job_id
        elif "job" in st.query_params:
            del st.query_params["job"]
    except Exception:
        pass


def _render_result_panel(result: dict[str, Any]) -> None:
    """Display the instant audio player, download buttons, stats, and text preview."""
    st.divider()
    st.subheader("✅ Ο ελληνικός ήχος είναι έτοιμος!")

    autoplay_now = bool(result.get("autoplay_pending", False))
    if autoplay_now:
        result["autoplay_pending"] = False

    if not result["is_zip"]:
        _render_audio(result["audio_bytes"], autoplay=autoplay_now)
    else:
        st.info(
            f"📦 Ο ήχος χωρίστηκε σε **{result['part_count']} μέρη MP3** μέσα σε ένα αρχείο `.zip`."
        )

    download_label = (
        "⬇️ Λήψη MP3" if not result["is_zip"] else f"⬇️ Λήψη ZIP ({result['part_count']} μέρη MP3)"
    )
    st.download_button(
        label=download_label,
        data=result["audio_bytes"],
        file_name=result["output_filename"],
        mime=result["mime_type"],
        type="primary",
        key=f"download_audio_btn_{result.get('job_id', 'session')}",
        **_stretch_kwargs(st.download_button),
    )

    st.download_button(
        label="📄 Λήψη ελληνικού κειμένου (.txt)",
        data=result["final_text_bytes"],
        file_name=result["text_filename"],
        mime="text/plain; charset=utf-8",
        key=f"download_text_btn_{result.get('job_id', 'session')}",
        **_stretch_kwargs(st.download_button),
    )

    detected_code = result["detected_language"]
    detected_label = LANGUAGE_NAMES_EL.get(detected_code, detected_code)
    if result["was_translated"]:
        translation_summary = (
            f"Μεταφράστηκε από **{detected_label}** σε **Ελληνικά** "
            f"(μηχανή: `{result['translation_provider']}`)."
        )
    elif detected_code == "el":
        translation_summary = "Το κείμενο ήταν ήδη στα **Ελληνικά** — η μετάφραση παρακάμφθηκε."
    else:
        translation_summary = f"Γλώσσα: **{detected_label}** (χωρίς μετάφραση)."

    piper_chunks = int(result.get("piper_chunks", 0))
    engine_parts: list[str] = []
    if result["edge_tts_chunks"]:
        engine_parts.append(f"`edge-tts`: **{result['edge_tts_chunks']}**")
    if result["gtts_chunks"]:
        engine_parts.append(f"`gTTS`: **{result['gtts_chunks']}**")
    if piper_chunks:
        engine_parts.append(f"`Joy 22 kHz (offline)`: **{piper_chunks}**")
    engine_summary = ", ".join(engine_parts) if engine_parts else "0"

    st.markdown(
        f"- **Εξαγωγή:** {result['processed_pages']} σελίδες/εικόνες "
        f"(κείμενο: {result['native_pages']}, OCR: {result['ocr_pages']})\n"
        f"- **Γλώσσα:** {translation_summary}\n"
        f"- **Χαρακτήρες τελικού κειμένου:** {result['text_char_count']:,}\n"
        f"- **Μηχανή ήχου:** {engine_summary} (σύνολο: {result['total_tts_chunks']} τμήματα)"
    )

    if result["warnings"]:
        with st.expander(f"⚠️ Προειδοποιήσεις ({len(result['warnings'])})", expanded=False):
            for warn in result["warnings"]:
                st.warning(warn)

    with st.expander("👁️ Προεπισκόπηση τελικού ελληνικού κειμένου", expanded=False):
        preview = result["text_preview"]
        if result["text_char_count"] > len(preview):
            st.caption(
                f"Εμφανίζονται οι πρώτοι {len(preview):,} από τους {result['text_char_count']:,} "
                "χαρακτήρες. Κατεβάστε το αρχείο .txt για το πλήρες κείμενο."
            )
        st.text_area(
            "Ελληνικό κείμενο",
            value=preview,
            height=260,
            label_visibility="collapsed",
        )


def _snapshot_to_result_dict(snap: JobSnapshot) -> dict[str, Any] | None:
    if snap.status != "completed" or not snap.output_path or not snap.output_path.exists():
        return None

    audio_bytes = snap.output_path.read_bytes()
    if snap.text_path and snap.text_path.exists():
        text_bytes = snap.text_path.read_bytes()
    else:
        text_bytes = snap.text_preview.encode("utf-8")

    autoplayed: set[str] = st.session_state["autoplayed_jobs"]
    should_autoplay = snap.job_id not in autoplayed
    if should_autoplay:
        autoplayed.add(snap.job_id)

    return {
        "job_id": snap.job_id,
        "audio_bytes": audio_bytes,
        "is_zip": snap.is_zip,
        "output_filename": snap.output_filename,
        "mime_type": snap.mime_type,
        "part_count": snap.part_count,
        "final_text_bytes": text_bytes,
        "text_preview": snap.text_preview,
        "text_char_count": snap.text_char_count,
        "text_filename": snap.text_filename,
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
        "warnings": snap.warnings,
        "autoplay_pending": should_autoplay,
    }


@st.fragment(run_every=2)
def _render_live_job_monitor(job_id: str) -> None:
    """Poll background job progress every 2s without resetting the rest of the page."""
    manager = _get_job_manager()
    snap = manager.get_job(job_id)
    if snap is None:
        st.warning("Η εργασία δεν βρέθηκε ή έληξε από τη μνήμη του server.")
        return

    if snap.status in {"queued", "running"}:
        elapsed = _format_elapsed(time.time() - snap.created_at)
        st.markdown(
            f"<div class='phase-caption'>⏳ {snap.phase_label} ({snap.progress}% • {elapsed})</div>",
            unsafe_allow_html=True,
        )
        st.progress(snap.progress)
        st.info(
            "🔒 **Εκτέλεση στο παρασκήνιο ενεργή (ιδιωτική συνεδρία):** Μπορείς να κλειδώσεις το κινητό "
            "ή να αλλάξεις εφαρμογή. Η μετατροπή συνεχίζει στον server — μόλις επιστρέψεις σε αυτή τη "
            "σελίδα θα βρεις το έτοιμο MP3 σου."
        )
        return

    # Job transitioned to completed or failed -> trigger full rerun to show player/downloads
    st.rerun()


def _render_recent_jobs_panel(manager: BackgroundJobManager, active_job_id: str | None) -> None:
    """Display ONLY the current user's own jobs (never jobs belonging to other visitors)."""
    my_job_ids: list[str] = list(st.session_state.get("my_job_ids") or [])
    my_jobs = manager.list_jobs_by_ids(my_job_ids, limit=5)
    if not my_jobs:
        return

    with st.expander(f"🕒 Οι εργασίες μου ({len(my_jobs)})", expanded=False):
        st.caption(
            "Εμφανίζονται αποκλειστικά οι δικές σου εργασίες από αυτή τη συνεδρία "
            "(διαγράφονται αυτόματα από τον server μετά από 2 ώρες)."
        )
        for job in my_jobs:
            status_icon = {
                "queued": "⏳",
                "running": "⚙️",
                "completed": "✅",
                "failed": "❌",
            }.get(job.status, "•")
            elapsed = _format_elapsed(
                (job.finished_at or time.time()) - job.created_at
            )
            label = f"{status_icon} {job.title} — {job.progress}% ({elapsed})"
            is_current = job.job_id == active_job_id
            if st.button(
                f"{'📌 ' if is_current else ''}{label}",
                key=f"open_recent_job_{job.job_id}",
                disabled=is_current,
                **_stretch_kwargs(st.button),
            ):
                _set_active_job(job.job_id)
                st.rerun()


def main() -> None:
    page_icon: str = str(APP_ICON_PATH) if APP_ICON_PATH.exists() else "🎧"
    st.set_page_config(
        page_title="PDF & Εικόνα σε Ελληνικό MP3",
        page_icon=page_icon,
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    _inject_mobile_css()
    _inject_pwa_head_links()
    _render_header()
    _render_environment_warnings()

    manager = _get_job_manager()

    # Reconnect automatically via private ?job=<token> (survives mobile sleep or tab refresh)
    query_job_id: str | None = None
    try:
        raw_q = st.query_params.get("job")
        if isinstance(raw_q, str) and raw_q.strip():
            query_job_id = raw_q.strip()
    except Exception:
        query_job_id = None

    if query_job_id:
        if st.session_state["active_job_id"] != query_job_id:
            st.session_state["active_job_id"] = query_job_id
        if manager.get_job(query_job_id) is not None:
            _register_my_job(query_job_id)

    active_job_id: str | None = st.session_state.get("active_job_id")
    active_job = manager.get_job(active_job_id) if active_job_id else None
    if active_job is not None:
        _notify_parent_active_job(active_job.job_id)

    # Show active running job right at the top so unlocking the phone immediately shows progress
    if active_job is not None and active_job.status in {"queued", "running"}:
        _inject_screen_wake_lock()
        _render_live_job_monitor(active_job.job_id)
        _render_recent_jobs_panel(manager, active_job_id)
        return

    # Show failed banner if active job failed
    if active_job is not None and active_job.status == "failed":
        st.error(f"❌ Προέκυψε σφάλμα κατά την επεξεργασία: {active_job.error}")

    # 1. Input source selector (mobile-friendly single column)
    source_labels = {
        "doc": "📄 PDF / Έγγραφο",
        "images": "🖼️ Εικόνες",
        "camera": "📷 Κάμερα",
    }
    source_choice = st.radio(
        "Επιλέξτε πηγή εισόδου:",
        options=["doc", "images", "camera"],
        format_func=lambda x: source_labels[x],
        horizontal=True,
        key="input_mode_radio",
    )

    uploaded_files: list[tuple[str, Any]] = []
    camera_images: list[tuple[str, bytes]] = []
    start_page: int | None = None
    end_page: int | None = None

    if source_choice in {"doc", "images"}:
        if source_choice == "doc":
            single_upload = st.file_uploader(
                "Επιλέξτε PDF, Word (.docx), TXT ή MD",
                type=None,
                accept_multiple_files=False,
                key="single_doc_uploader",
                help="Υποστηρίζονται αρχεία PDF, DOCX, TXT, MD (καθώς και μεμονωμένες εικόνες JPG/PNG/WEBP).",
            )
            raw_list = [single_upload] if single_upload is not None else []
        else:
            multi_uploads = st.file_uploader(
                "Επιλέξτε μία ή περισσότερες εικόνες σελίδων (JPG, PNG, WEBP)",
                type=None,
                accept_multiple_files=True,
                key="multi_img_uploader",
                help="Οι εικόνες διαβάζονται με τη σειρά επιλογής.",
            )
            raw_list = list(multi_uploads) if multi_uploads else []

        unsupported_names: list[str] = []
        for f in raw_list:
            effective_name = _resolve_upload_filename(f)
            ext = Path(effective_name).suffix.lower()
            if ext in ALL_SUPPORTED_EXTENSIONS:
                uploaded_files.append((effective_name, f))
            else:
                unsupported_names.append(getattr(f, "name", effective_name))

        if unsupported_names:
            st.error(
                f"Μη υποστηριζόμενος τύπος αρχείου: {', '.join(unsupported_names)}. "
                "Επιλέξτε PDF, DOCX, TXT, MD ή εικόνα (JPG, PNG, WEBP)."
            )

        if len(uploaded_files) == 1:
            effective_name, upload_obj = uploaded_files[0]
            file_size = getattr(upload_obj, "size", 0) or 0
            st.success(f"✅ Φορτώθηκε: **{upload_obj.name}** ({_format_size_mb(file_size)})")

            if Path(effective_name).suffix.lower() == ".pdf":
                cache_key = f"{upload_obj.name}:{file_size}"
                meta_cache: dict[str, tuple[int, bool]] = st.session_state["pdf_meta_cache"]

                if cache_key in meta_cache:
                    page_count, likely_scanned = meta_cache[cache_key]
                else:
                    try:
                        page_count, likely_scanned = inspect_pdf_stream(
                            upload_obj,
                            file_size_bytes=file_size,
                        )
                        meta_cache.clear()
                        meta_cache[cache_key] = (page_count, likely_scanned)
                    except Exception as exc:
                        st.error(f"Δεν ήταν δυνατή η ανάγνωση του PDF: {exc}")
                        page_count, likely_scanned = 0, False

                if page_count > 1:
                    if likely_scanned and page_count >= LARGE_SCANNED_PDF_PAGE_WARNING:
                        st.warning(
                            f"📄 Το PDF έχει **{page_count} σελίδες** και φαίνεται να περιέχει σκαναρισμένες σελίδες. "
                            "Για σταθερή λειτουργία και εξοικονόμηση μνήμης, προτείνεται επεξεργασία σε μικρότερες "
                            "παρτίδες (π.χ. 15–25 σελίδες τη φορά) ή χρήση του συνοδευτικού Google Colab notebook."
                        )
                    elif page_count >= 100:
                        st.info(
                            f"📄 Το PDF έχει **{page_count} σελίδες**. Μπορείτε να επιλέξετε συγκεκριμένο εύρος σελίδων "
                            "ή να ενεργοποιήσετε τον διαχωρισμό σε μέρη (.zip) στις προχωρημένες ρυθμίσεις."
                        )

                    use_page_range = st.checkbox(
                        f"Επιλογή εύρους σελίδων (σύνολο: {page_count} σελίδες)",
                        value=False,
                        help="Από προεπιλογή επεξεργάζονται όλες οι σελίδες του PDF.",
                    )
                    if use_page_range:
                        col1, col2 = st.columns(2)
                        with col1:
                            start_page = int(
                                st.number_input(
                                    "Από σελίδα",
                                    min_value=1,
                                    max_value=page_count,
                                    value=1,
                                    step=1,
                                )
                            )
                        with col2:
                            end_page = int(
                                st.number_input(
                                    "Έως σελίδα",
                                    min_value=start_page,
                                    max_value=page_count,
                                    value=min(page_count, start_page + 19),
                                    step=1,
                                )
                            )
        elif len(uploaded_files) > 1:
            st.success(
                f"✅ Φορτώθηκαν **{len(uploaded_files)} αρχεία**: "
                + ", ".join(obj.name for _, obj in uploaded_files[:6])
                + ("..." if len(uploaded_files) > 6 else "")
            )
    else:
        st.caption(
            "Φωτογραφίστε καθαρά μια σελίδα σε καλό φωτισμό. "
            "Μπορείτε να μετατρέψετε αμέσως 1 σελίδα ή να αποθηκεύσετε πολλές σελίδες στη σειρά."
        )
        cam_photo = st.camera_input(
            "Φωτογραφία σελίδας",
            key=f"camera_input_{st.session_state['camera_counter']}",
        )
        if cam_photo is not None:
            cam_bytes = cam_photo.getvalue()
            if st.button(
                "➕ Προσθήκη αυτής της σελίδας στη λίστα & λήψη επόμενης",
                key="add_camera_page_btn",
                **_stretch_kwargs(st.button),
            ):
                page_idx = len(st.session_state["camera_pages"]) + 1
                st.session_state["camera_pages"].append((f"selida_{page_idx:02d}.jpg", cam_bytes))
                st.session_state["camera_counter"] += 1
                st.rerun()

        stored_pages: list[tuple[str, bytes]] = list(st.session_state["camera_pages"])
        if stored_pages:
            st.success(f"📸 Έχουν αποθηκευτεί {len(stored_pages)} φωτογραφημένες σελίδες.")
            if st.button(
                "🗑️ Καθαρισμός φωτογραφημένων σελίδων",
                key="clear_camera_pages_btn",
                **_stretch_kwargs(st.button),
            ):
                st.session_state["camera_pages"] = []
                st.session_state["camera_counter"] += 1
                st.rerun()

        camera_images = list(stored_pages)
        if cam_photo is not None:
            cam_bytes = cam_photo.getvalue()
            if not camera_images or camera_images[-1][1] != cam_bytes:
                camera_images.append((f"selida_{len(camera_images) + 1:02d}.jpg", cam_bytes))

    # 2. Core user-friendly settings
    st.markdown("### 🎛️ Βασικές ρυθμίσεις")

    auto_translate = st.toggle(
        "Αυτόματη μετάφραση στα ελληνικά (αν δεν είναι ήδη ελληνικά)",
        value=True,
        help="Εντοπίζει αυτόματα τη γλώσσα. Αν το κείμενο είναι ήδη ελληνικό, η μετάφραση παρακάμπτεται.",
    )

    selected_voice = st.selectbox(
        "Ελληνική φωνή",
        options=list(GREEK_VOICES.keys()),
        index=list(GREEK_VOICES.keys()).index(DEFAULT_VOICE),
        format_func=lambda v: GREEK_VOICES[v],
    )

    rate_percent = st.slider(
        "Ταχύτητα ομιλίας",
        min_value=-50,
        max_value=50,
        value=0,
        step=5,
        format="%+d%%",
    )

    # 3. Advanced settings inside expander
    secrets_map = _safe_secrets()
    available_providers = get_available_providers(secrets_map)

    with st.expander("⚙️ Προχωρημένες ρυθμίσεις (OCR, Μετάφραση, Ήχος)", expanded=False):
        ocr_lang = st.selectbox(
            "Γλώσσα OCR (για εικόνες & σκαναρισμένα PDF)",
            options=list(OCR_LANGUAGES.keys()),
            index=list(OCR_LANGUAGES.keys()).index(DEFAULT_OCR_LANG),
            format_func=lambda k: OCR_LANGUAGES[k],
        )

        ocr_dpi = st.select_slider(
            "Ανάλυση OCR (DPI για σκαναρισμένα PDF)",
            options=[200, 220, 250],
            value=DEFAULT_OCR_DPI,
            help="Υψηλότερο DPI βελτιώνει μικρά γράμματα αλλά χρησιμοποιεί λίγο περισσότερη μνήμη.",
        )

        translation_provider = st.selectbox(
            "Μηχανή μετάφρασης",
            options=available_providers,
            index=0,
            format_func=lambda p: PROVIDER_LABELS.get(p, p),
            help=(
                "Προεπιλογή: Google Translate χωρίς API key. "
                "Αν ορίσετε DEEPL_API_KEY ή GEMINI_API_KEY στα Secrets, εμφανίζονται αυτόματα εδώ."
            ),
        )

        tts_chunk_size = st.slider(
            "Μέγεθος τμήματος ήχου (χαρακτήρες)",
            min_value=2000,
            max_value=3500,
            value=DEFAULT_TTS_CHUNK_SIZE,
            step=250,
        )

        max_concurrency = st.slider(
            "Παράλληλες ροές ήχου",
            min_value=1,
            max_value=5,
            value=DEFAULT_CONCURRENCY,
            step=1,
            help="Μειώστε σε 2–3 αν παρατηρήσετε προσωρινά όρια σύνδεσης.",
        )

        output_mode = st.radio(
            "Μορφή αρχείου εξόδου",
            options=["single", "zip"],
            format_func=lambda m: (
                "Ενιαίο MP3 (Προεπιλογή)"
                if m == "single"
                else "Διαχωρισμός σε μέρη / κεφάλαια (.zip)"
            ),
        )

        chunks_per_part = DEFAULT_CHUNKS_PER_PART
        if output_mode == "zip":
            chunks_per_part = st.slider(
                "Τμήματα κειμένου ανά αρχείο MP3",
                min_value=2,
                max_value=20,
                value=DEFAULT_CHUNKS_PER_PART,
                step=1,
            )

    # 4. Launch Background Job Button
    has_input = bool(uploaded_files) if source_choice in {"doc", "images"} else bool(camera_images)

    convert_clicked = st.button(
        "🎧 Μετατροπή σε Ελληνικό MP3",
        type="primary",
        disabled=not has_input,
        key="convert_main_btn",
        **_stretch_kwargs(st.button),
    )

    if not has_input:
        st.caption("⬆️ Επιλέξτε αρχείο ή φωτογραφίστε μια σελίδα για να ξεκινήσετε.")

    if convert_clicked and has_input:
        if source_choice == "camera":
            items_payload = list(camera_images)
        else:
            items_payload = [(ename, obj.getvalue()) for ename, obj in uploaded_files]

        job_req = JobRequest(
            input_mode=source_choice,
            items=items_payload,
            start_page=start_page,
            end_page=end_page,
            ocr_lang=ocr_lang,
            ocr_dpi=ocr_dpi,
            auto_translate=auto_translate,
            translation_provider=translation_provider,
            voice=selected_voice,
            rate_percent=rate_percent,
            tts_chunk_size=tts_chunk_size,
            max_concurrency=max_concurrency,
            split_into_parts=(output_mode == "zip"),
            chunks_per_part=chunks_per_part,
            secrets=secrets_map,
        )
        new_job_id = manager.submit(job_req)
        _set_active_job(new_job_id)
        st.rerun()

    # 5. Completed job / persistent session_state result panel
    result_to_show: dict[str, Any] | None = None
    if active_job is not None and active_job.status == "completed":
        result_to_show = _snapshot_to_result_dict(active_job)
    elif st.session_state.get("last_result"):
        # Backwards compatibility for direct session_state results
        legacy = st.session_state["last_result"]
        if "final_text_bytes" not in legacy and "final_text" in legacy:
            legacy["final_text_bytes"] = legacy["final_text"].encode("utf-8")
            legacy["text_preview"] = legacy["final_text"][:12000]
            legacy["text_char_count"] = len(legacy["final_text"])
        result_to_show = legacy

    if result_to_show:
        _render_result_panel(result_to_show)

    _render_recent_jobs_panel(manager, active_job_id)


if __name__ == "__main__":
    main()
