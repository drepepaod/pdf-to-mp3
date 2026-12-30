"""Mobile-first Greek Streamlit app: PDF / Image / Camera / DOCX / TXT / MD -> Greek MP3."""

from __future__ import annotations

import gc
import inspect
from pathlib import Path
from typing import Any

import streamlit as st

from cleaner import clean_text
from extractor import (
    ALL_SUPPORTED_EXTENSIONS,
    LARGE_SCANNED_PDF_PAGE_WARNING,
    ExtractionResult,
    extract_from_document,
    extract_from_images,
    infer_effective_filename,
    inspect_pdf_stream,
)
from ocr_engine import (
    DEFAULT_OCR_DPI,
    DEFAULT_OCR_LANG,
    OCR_LANGUAGES,
    SUPPORTED_IMAGE_EXTENSIONS,
    check_ocr_environment,
)
from translator import (
    LANGUAGE_NAMES_EL,
    PROVIDER_LABELS,
    get_available_providers,
    translate_to_greek,
)
from tts_engine import (
    DEFAULT_CHUNKS_PER_PART,
    DEFAULT_CONCURRENCY,
    DEFAULT_TTS_CHUNK_SIZE,
    DEFAULT_VOICE,
    GREEK_VOICES,
    check_ffmpeg_available,
    generate_greek_audio,
    sanitize_filename,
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


def _inject_mobile_css() -> None:
    """Apply clean, touch-friendly mobile-first styling."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 720px;
            padding-top: 1.25rem;
            padding-bottom: 3rem;
        }
        /* Larger touch targets for mobile buttons */
        .stButton > button,
        .stDownloadButton > button {
            min-height: 3.2rem;
            font-size: 1.05rem;
            font-weight: 600;
            border-radius: 0.75rem;
        }
        div[data-testid="stRadio"] > div {
            gap: 0.6rem;
        }
        .app-header-card {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.15rem 1.25rem;
            border-radius: 1rem;
            margin-bottom: 1.1rem;
        }
        .app-header-card h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.45rem;
            line-height: 1.25;
            color: #FFFFFF;
        }
        .app-header-card p {
            margin: 0;
            font-size: 0.95rem;
            opacity: 0.94;
            color: #EFF6FF;
        }
        .phase-caption {
            font-size: 0.92rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("camera_pages", [])
    st.session_state.setdefault("camera_counter", 0)
    st.session_state.setdefault("last_camera_digest", None)
    st.session_state.setdefault("pdf_meta_cache", {})


def _render_header() -> None:
    st.markdown(
        """
        <div class="app-header-card">
            <h1>🎧 Κείμενο &amp; Εικόνα σε Ελληνικό MP3</h1>
            <p>
                PDF, φωτογραφίες βιβλίου, κάμερα κινητού, Word ή κείμενο
                &rarr; OCR &rarr; Καθαρισμός &rarr; Αυτόματη μετάφραση στα ελληνικά &rarr; Ήχος MP3
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _get_environment_status() -> tuple[tuple[bool, str], tuple[bool, str]]:
    return check_ffmpeg_available(), check_ocr_environment()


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


def _extract_uploaded_items(
    input_mode: str,
    uploaded_files: list[tuple[str, Any]],
    camera_images: list[tuple[str, bytes]],
    start_page: int | None,
    end_page: int | None,
    ocr_lang: str,
    ocr_dpi: int,
    progress_callback: Any,
) -> tuple[ExtractionResult, str]:
    """Run Phase 1 (Extraction / OCR) across either file uploads or camera captures."""
    if input_mode == "camera":
        result = extract_from_images(
            camera_images,
            ocr_lang=ocr_lang,
            progress_callback=progress_callback,
        )
        return result, "fotografia_selidas"

    image_files: list[tuple[str, bytes]] = []
    doc_files: list[tuple[str, bytes]] = []

    for effective_name, f in uploaded_files:
        raw = f.getvalue()
        ext = Path(effective_name).suffix.lower()
        if ext in SUPPORTED_IMAGE_EXTENSIONS:
            image_files.append((effective_name, raw))
        else:
            doc_files.append((effective_name, raw))

    # Case A: only images uploaded (processed in exact order)
    if image_files and not doc_files:
        base_name = sanitize_filename(image_files[0][0], fallback="eikones")
        result = extract_from_images(
            image_files,
            ocr_lang=ocr_lang,
            progress_callback=progress_callback,
        )
        return result, base_name

    # Case B: single document uploaded (supports PDF page range)
    if len(doc_files) == 1 and not image_files:
        filename, raw = doc_files[0]
        base_name = sanitize_filename(filename, fallback="eggrafo")
        result = extract_from_document(
            filename=filename,
            file_bytes=raw,
            start_page=start_page,
            end_page=end_page,
            ocr_lang=ocr_lang,
            ocr_dpi=ocr_dpi,
            enable_ocr=True,
            progress_callback=progress_callback,
        )
        return result, base_name

    # Case C: multiple documents or mixed documents + images, processed in upload order
    all_texts: list[str] = []
    all_warnings: list[str] = []
    total_pages = 0
    processed_pages = 0
    native_pages = 0
    ocr_pages = 0
    is_markdown = False

    ordered_items = [(ename, f.getvalue()) for ename, f in uploaded_files]
    total_items = len(ordered_items)
    base_name = sanitize_filename(ordered_items[0][0], fallback="arxeia")

    for idx, (fname, raw) in enumerate(ordered_items, start=1):
        def _item_cb(cur: int, tot: int, msg: str, _idx: int = idx) -> None:
            frac = ((_idx - 1) + (cur / max(1, tot))) / max(1, total_items)
            progress_callback(int(frac * 100), 100, f"[{_idx}/{total_items}] {msg}")

        item_res = extract_from_document(
            filename=fname,
            file_bytes=raw,
            start_page=start_page if len(doc_files) == 1 and Path(fname).suffix.lower() == ".pdf" else None,
            end_page=end_page if len(doc_files) == 1 and Path(fname).suffix.lower() == ".pdf" else None,
            ocr_lang=ocr_lang,
            ocr_dpi=ocr_dpi,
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


def _render_result_panel(result: dict[str, Any]) -> None:
    """Display the instant audio player, download buttons, stats, and text preview."""
    st.divider()
    st.subheader("✅ Ο ελληνικός ήχος είναι έτοιμος!")

    autoplay_now = bool(result.get("autoplay_pending", False))
    if autoplay_now:
        # Only auto-play immediately after generation; don't restart on download clicks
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
        key="download_audio_btn",
        **_stretch_kwargs(st.download_button),
    )

    st.download_button(
        label="📄 Λήψη ελληνικού κειμένου (.txt)",
        data=result["final_text"].encode("utf-8"),
        file_name=result["text_filename"],
        mime="text/plain; charset=utf-8",
        key="download_text_btn",
        **_stretch_kwargs(st.download_button),
    )

    # Clear summary of pipeline stages & TTS engines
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

    st.markdown(
        f"- **Εξαγωγή:** {result['processed_pages']} σελίδες/εικόνες "
        f"(κείμενο: {result['native_pages']}, OCR: {result['ocr_pages']})\n"
        f"- **Γλώσσα:** {translation_summary}\n"
        f"- **Χαρακτήρες τελικού κειμένου:** {len(result['final_text']):,}\n"
        f"- **Μηχανή ήχου:** `edge-tts`: **{result['edge_tts_chunks']}** τμήματα, "
        f"`gTTS` (fallback): **{result['gtts_chunks']}** τμήματα "
        f"(σύνολο: {result['total_tts_chunks']})"
    )

    if result["warnings"]:
        with st.expander(f"⚠️ Προειδοποιήσεις ({len(result['warnings'])})", expanded=False):
            for warn in result["warnings"]:
                st.warning(warn)

    with st.expander("👁️ Προεπισκόπηση τελικού ελληνικού κειμένου", expanded=False):
        preview = result["final_text"]
        if len(preview) > 12000:
            st.caption(
                f"Εμφανίζονται οι πρώτοι 12.000 από τους {len(preview):,} χαρακτήρες. "
                "Κατεβάστε το αρχείο .txt για το πλήρες κείμενο."
            )
            st.text_area(
                "Ελληνικό κείμενο",
                value=preview[:12000],
                height=260,
                label_visibility="collapsed",
            )
        else:
            st.text_area(
                "Ελληνικό κείμενο",
                value=preview,
                height=260,
                label_visibility="collapsed",
            )


def main() -> None:
    st.set_page_config(
        page_title="PDF & Εικόνα σε Ελληνικό MP3",
        page_icon="🎧",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _init_session_state()
    _inject_mobile_css()
    _render_header()
    _render_environment_warnings()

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
            # Omit browser-side `type=` filter and use single-file picker so Android/Samsung
            # file managers never silently drop PDFs with generic MIME types.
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

            # Single PDF page range controls + memory-friendly batch warning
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

    # 2. Core user-friendly settings (always visible in single column)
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

    # 3. Advanced settings inside expander so mobile screen stays clean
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

    # 4. Primary Action Button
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
        phase_status = st.empty()
        progress_bar = st.progress(0)

        def _update_phase(overall_pct: float, label: str) -> None:
            clamped = max(0, min(100, int(overall_pct)))
            progress_bar.progress(clamped)
            phase_status.markdown(f"<div class='phase-caption'>{label}</div>", unsafe_allow_html=True)

        try:
            # PHASE 1: Extraction / OCR (0% -> 25%)
            _update_phase(2, "1/4 • Εξαγωγή κειμένου / OCR...")

            def _extract_progress(done: int, total: int, msg: str) -> None:
                ratio = done / max(1, total)
                _update_phase(2 + ratio * 23, f"1/4 • {msg}")

            extraction_res, base_name = _extract_uploaded_items(
                input_mode=source_choice,
                uploaded_files=uploaded_files,
                camera_images=camera_images,
                start_page=start_page,
                end_page=end_page,
                ocr_lang=ocr_lang,
                ocr_dpi=ocr_dpi,
                progress_callback=_extract_progress,
            )

            if not extraction_res.text.strip():
                progress_bar.empty()
                phase_status.empty()
                st.error(
                    "Δεν εντοπίστηκε αναγνώσιμο κείμενο στο αρχείο ή τη φωτογραφία. "
                    "Δοκιμάστε πιο καθαρή εικόνα ή διαφορετική γλώσσα OCR."
                )
                return

            # PHASE 2: Cleaning (25% -> 35%)
            _update_phase(28, "2/4 • Καθαρισμός ακαδημαϊκού κειμένου...")
            cleaned_text = clean_text(
                extraction_res.text,
                strip_markdown=extraction_res.is_markdown,
            )
            if not cleaned_text.strip():
                progress_bar.empty()
                phase_status.empty()
                st.error("Μετά τον καθαρισμό δεν απέμεινε αναγνώσιμο κείμενο.")
                return
            _update_phase(35, "2/4 • Ο καθαρισμός ολοκληρώθηκε.")

            # PHASE 3: Language detection & Translation (35% -> 60%)
            _update_phase(36, "3/4 • Εντοπισμός γλώσσας & μετάφραση στα ελληνικά...")

            def _translate_progress(done: int, total: int, msg: str) -> None:
                ratio = done / max(1, total)
                _update_phase(36 + ratio * 24, f"3/4 • {msg}")

            translation_res = translate_to_greek(
                text=cleaned_text,
                enabled=auto_translate,
                provider=translation_provider,
                chunk_size=min(3500, max(1500, tts_chunk_size)),
                secrets=secrets_map,
                progress_callback=_translate_progress,
            )

            final_text = clean_text(translation_res.text)
            _update_phase(60, "3/4 • Ετοιμασία ελληνικού κειμένου ολοκληρώθηκε.")

            # PHASE 4: Greek TTS & ffmpeg merge (60% -> 100%)
            _update_phase(62, "4/4 • Δημιουργία ελληνικού ήχου (MP3)...")

            def _tts_progress(done: int, total: int, msg: str) -> None:
                ratio = done / max(1, total)
                _update_phase(62 + ratio * 36, f"4/4 • {msg}")

            tts_res = generate_greek_audio(
                text=final_text,
                base_filename=base_name,
                voice=selected_voice,
                rate_percent=rate_percent,
                chunk_size=tts_chunk_size,
                max_concurrency=max_concurrency,
                split_into_parts=(output_mode == "zip"),
                chunks_per_part=chunks_per_part,
                progress_callback=_tts_progress,
            )

            _update_phase(100, "✅ Ολοκληρώθηκε επιτυχώς!")

            combined_warnings = (
                list(extraction_res.warnings)
                + list(translation_res.warnings)
                + list(tts_res.warnings)
            )

            st.session_state["last_result"] = {
                "audio_bytes": tts_res.audio_bytes,
                "is_zip": tts_res.is_zip,
                "output_filename": tts_res.output_filename,
                "mime_type": tts_res.mime_type,
                "part_count": tts_res.part_count,
                "final_text": final_text,
                "text_filename": f"{sanitize_filename(base_name)}_el.txt",
                "processed_pages": extraction_res.processed_pages,
                "native_pages": extraction_res.native_pages,
                "ocr_pages": extraction_res.ocr_pages,
                "detected_language": translation_res.detected_language,
                "was_translated": translation_res.was_translated,
                "translation_provider": translation_res.provider,
                "total_tts_chunks": tts_res.total_chunks,
                "edge_tts_chunks": tts_res.edge_tts_chunks,
                "gtts_chunks": tts_res.gtts_chunks,
                "warnings": combined_warnings,
                "autoplay_pending": True,
            }
            gc.collect()
        except Exception as exc:
            progress_bar.empty()
            phase_status.empty()
            st.error(f"❌ Προέκυψε σφάλμα κατά την επεξεργασία: {exc}")

    # 5. Persistent result section (survives download clicks & tab/widget reruns)
    if st.session_state.get("last_result"):
        _render_result_panel(st.session_state["last_result"])


if __name__ == "__main__":
    main()
