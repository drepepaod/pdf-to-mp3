"""Automated end-to-end tests for pdf-to-mp3 modules, OCR, translation, TTS fallback, ffmpeg, and UI."""

from __future__ import annotations

import io
import json
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from docx import Document
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from cleaner import chunk_text, clean_text
from extractor import (
    count_useful_chars,
    extract_from_document,
    extract_from_docx,
    extract_from_images,
    extract_from_pdf,
    extract_from_text_file,
    get_pdf_page_count,
)
from ocr_engine import check_ocr_environment, ocr_image_bytes, preprocess_image
from translator import (
    detect_language,
    get_available_providers,
    translate_to_greek,
)
from tts_engine import (
    check_ffmpeg_available,
    format_rate,
    generate_greek_audio,
    merge_mp3_files,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers to synthesize non-sensitive test fixtures on the fly
# ---------------------------------------------------------------------------


def _load_unicode_font(size: int = 34) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _render_text_image(lines: list[str], size: tuple[int, int] = (1200, 500)) -> Image.Image:
    img = Image.new("RGB", size, color="white")
    draw = ImageDraw.Draw(img)
    font = _load_unicode_font(36)
    y = 60
    for line in lines:
        draw.text((60, y), line, fill="black", font=font)
        y += 65
    return img


def _image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _image_to_scanned_pdf_bytes(images: list[Image.Image]) -> bytes:
    buf = io.BytesIO()
    rgb_images = [im.convert("RGB") for im in images]
    rgb_images[0].save(
        buf,
        format="PDF",
        resolution=200.0,
        save_all=True,
        append_images=rgb_images[1:],
    )
    return buf.getvalue()


def _build_native_text_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a valid PDF with real extractable native text (ASCII/Latin) using pypdf."""
    writer = PdfWriter()
    for text in pages_text:
        page = writer.add_blank_page(width=595, height=842)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        resources = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        page[NameObject("/Resources")] = resources

        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 14 Tf 50 750 Td ({escaped}) Tj ET".encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _generate_real_mp3_tone(path: Path, freq: int = 440, duration: float = 0.4) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:duration={duration}",
            "-c:a",
            "libmp3lame",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-b:a",
            "96k",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


# ---------------------------------------------------------------------------
# 1. Native PDF, TXT, MD, DOCX extraction & page range tests
# ---------------------------------------------------------------------------


def test_extract_greek_and_english_txt_and_md() -> None:
    greek_txt = "Καλημέρα σας! Αυτό είναι ένα δοκιμαστικό ελληνικό κείμενο με τόνους."
    res_el = extract_from_text_file(greek_txt.encode("utf-8"))
    assert "Καλημέρα" in res_el.text
    assert res_el.native_pages == 1

    english_md = "# Chapter One\n\nThis is **important** [documentation](https://example.com)."
    res_md = extract_from_document("notes.md", english_md.encode("utf-8"))
    assert res_md.is_markdown is True
    cleaned = clean_text(res_md.text, strip_markdown=True)
    assert "Chapter One" in cleaned
    assert "important documentation." in cleaned
    assert "**" not in cleaned
    assert "https://" not in cleaned


def test_extract_docx_paragraphs_and_table() -> None:
    doc = Document()
    doc.add_paragraph("Εισαγωγή στην ακαδημαϊκή έρευνα.")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Κεφάλαιο 1"
    table.cell(0, 1).text = "Βασικές έννοιες"
    buf = io.BytesIO()
    doc.save(buf)

    res = extract_from_docx(buf.getvalue())
    assert "Εισαγωγή στην ακαδημαϊκή έρευνα." in res.text
    assert "Κεφάλαιο 1" in res.text
    assert "Βασικές έννοιες" in res.text


def test_extract_native_english_pdf_and_page_range() -> None:
    pdf_bytes = _build_native_text_pdf_bytes(
        [
            "Page one introduces academic methods and structured reading pipelines for university students.",
            "Page two covers experimental verification and reproducible audio generation workflows.",
            "Page three concludes with deployment guidance for cloud and mobile web usage.",
        ]
    )
    assert get_pdf_page_count(pdf_bytes) == 3

    res_all = extract_from_pdf(pdf_bytes, enable_ocr=False)
    assert res_all.processed_pages == 3
    assert res_all.native_pages == 3
    assert res_all.ocr_pages == 0
    assert "Page one introduces" in res_all.text
    assert "Page three concludes" in res_all.text

    res_slice = extract_from_pdf(pdf_bytes, start_page=2, end_page=2, enable_ocr=False)
    assert res_slice.processed_pages == 1
    assert "Page two covers" in res_slice.text
    assert "Page one introduces" not in res_slice.text


# ---------------------------------------------------------------------------
# 2. OCR path: images (English & Greek), EXIF orientation, and scanned/hybrid PDF
# ---------------------------------------------------------------------------


def test_ocr_environment_ready() -> None:
    ok, msg = check_ocr_environment()
    assert ok, msg


def test_ocr_english_and_greek_images() -> None:
    eng_img = _render_text_image(
        ["Artificial intelligence helps students listen to", "academic articles on mobile phones."]
    )
    ell_img = _render_text_image(
        ["Η τεχνολογία μετατρέπει κείμενα σε καθαρό", "ελληνικό ήχο για εύκολη ακρόαση."]
    )

    eng_text = ocr_image_bytes(_image_to_bytes(eng_img), lang="eng")
    assert "Artificial" in eng_text
    assert "mobile" in eng_text.lower()

    ell_text = ocr_image_bytes(_image_to_bytes(ell_img), lang="ell")
    assert "τεχνολογία" in ell_text or "κείμενα" in ell_text
    assert count_useful_chars(ell_text) >= 25

    batch_res = extract_from_images(
        [
            ("page1.png", _image_to_bytes(eng_img)),
            ("page2.png", _image_to_bytes(ell_img)),
        ],
        ocr_lang="eng+ell",
    )
    assert batch_res.ocr_pages == 2
    assert "Artificial" in batch_res.text


def test_preprocess_image_handles_exif_orientation() -> None:
    img = Image.new("RGB", (200, 100), color="white")
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 degrees CW (270 CCW)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    with Image.open(io.BytesIO(buf.getvalue())) as loaded:
        processed = preprocess_image(loaded)
        assert processed.mode == "L"
        # After 90-degree rotation, width and height swap
        assert processed.size == (100, 200)
        processed.close()


def test_hybrid_and_scanned_pdf_ocr() -> None:
    # Build a 2-page hybrid PDF: page 1 native English text, page 2 scanned Greek image
    native_pdf_bytes = _build_native_text_pdf_bytes(
        [
            "This first page contains native digital text with more than fifty useful alphanumeric characters."
        ]
    )
    scanned_greek_img = _render_text_image(
        ["Αυτή είναι η δεύτερη σκαναρισμένη σελίδα", "με ελληνικό κείμενο για δοκιμή OCR."]
    )
    scanned_pdf_bytes = _image_to_scanned_pdf_bytes([scanned_greek_img])

    # Merge into one hybrid PDF
    from pypdf import PdfReader

    writer = PdfWriter()
    writer.add_page(PdfReader(io.BytesIO(native_pdf_bytes)).pages[0])
    writer.add_page(PdfReader(io.BytesIO(scanned_pdf_bytes)).pages[0])
    hybrid_buf = io.BytesIO()
    writer.write(hybrid_buf)

    res = extract_from_pdf(
        hybrid_buf.getvalue(),
        ocr_lang="eng+ell",
        ocr_dpi=220,
        enable_ocr=True,
    )
    assert res.total_pages == 2
    assert res.native_pages == 1
    assert res.ocr_pages == 1
    assert "native digital text" in res.text
    assert count_useful_chars(res.text) > 80


# ---------------------------------------------------------------------------
# 3. Cleaner & boundary-aware chunking
# ---------------------------------------------------------------------------


def test_clean_academic_text_and_chunking() -> None:
    raw = (
        "Πανεπιστημιακές Σημειώσεις\n"
        "12\n"
        "Αυτή είναι μια ακαδη-\nμαϊκή παράγραφος με σπασμένη λέξη και   πολλά κενά.\n"
        "Page 12 of 50\n"
        "=====\n"
        "Πανεπιστημιακές Σημειώσεις\n"
        "\n"
        "Δεύτερη παράγραφος με ελληνικούς τόνους: άέήίόύώ και ερωτηματικό;\n"
        "Πανεπιστημιακές Σημειώσεις\n"
        "- 13 -\n"
    )
    cleaned = clean_text(raw)
    assert "ακαδημαϊκή" in cleaned
    assert "Page 12 of 50" not in cleaned
    assert "=====" not in cleaned
    assert "Πανεπιστημιακές Σημειώσεις" not in cleaned
    assert "άέήίόύώ" in cleaned
    assert "\n\n" in cleaned

    # Chunking respects max_chars and sentence/paragraph boundaries
    long_text = "\n\n".join(
        [
            f"Πρόταση {i}. Αυτό είναι ένα καθαρό δοκιμαστικό κείμενο για έλεγχο τεμαχισμού."
            for i in range(1, 35)
        ]
    )
    chunks = chunk_text(long_text, max_chars=450)
    assert len(chunks) >= 4
    assert all(len(c) <= 450 for c in chunks)
    assert all(c.endswith(".") for c in chunks)


# ---------------------------------------------------------------------------
# 4. Language detection & translation (skip Greek, translate English, retries)
# ---------------------------------------------------------------------------


def test_language_detection_and_greek_bypass() -> None:
    greek_text = (
        "Η ελληνική γλώσσα διαθέτει πλούσιο λεξιλόγιο και μακρά ιστορία. "
        "Αυτό το κείμενο είναι ήδη γραμμένο στα ελληνικά και δεν χρειάζεται μετάφραση."
    )
    det_el = detect_language(greek_text)
    assert det_el.is_greek is True
    assert det_el.language == "el"
    assert det_el.greek_ratio > 0.8

    tr_el = translate_to_greek(greek_text, enabled=True)
    assert tr_el.was_translated is False
    assert tr_el.provider == "none"
    assert tr_el.text == greek_text


def test_english_translation_with_mock_and_retry_backoff() -> None:
    english_text = (
        "Machine learning systems analyze large academic texts and summarize key concepts. "
        "This paragraph is written in English and should be translated into natural Greek."
    )
    det_en = detect_language(english_text)
    assert det_en.is_greek is False
    assert det_en.language == "en"

    calls = {"count": 0}

    def flaky_google(chunk: str) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("Simulated temporary 429 rate limit")
        return "Τα συστήματα μηχανικής μάθησης αναλύουν μεγάλα ακαδημαϊκά κείμενα."

    with patch("translator._translate_chunk_google", side_effect=flaky_google):
        res = translate_to_greek(
            english_text,
            enabled=True,
            provider="google",
            max_retries=3,
            base_backoff=0.01,
            inter_chunk_delay=0.0,
        )

    assert calls["count"] == 2
    assert res.was_translated is True
    assert res.provider == "google"
    assert res.failed_chunks == []
    assert "μηχανικής μάθησης" in res.text


def test_optional_translation_providers_from_secrets() -> None:
    assert get_available_providers({}) == ["google"]
    assert get_available_providers({"DEEPL_API_KEY": "test:fx"}) == ["google", "deepl"]
    assert get_available_providers({"GEMINI_API_KEY": "test-key"}) == ["google", "gemini"]


# ---------------------------------------------------------------------------
# 5. TTS chunking, mock fallback edge-tts -> gTTS, ffmpeg merge & ZIP parts
# ---------------------------------------------------------------------------


def test_ffmpeg_merge_real_mp3_chunks(tmp_path: Path) -> None:
    ok, msg = check_ffmpeg_available()
    assert ok, msg

    c1 = _generate_real_mp3_tone(tmp_path / "c1.mp3", freq=440, duration=0.35)
    c2 = _generate_real_mp3_tone(tmp_path / "c2.mp3", freq=550, duration=0.35)
    merged = merge_mp3_files([c1, c2], tmp_path / "merged.mp3")

    assert merged.exists()
    assert merged.stat().st_size > 1000

    # Verify duration via ffprobe (~0.7s)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(merged),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(probe.stdout.strip())
    assert 0.5 <= duration <= 1.2


def test_tts_edge_to_gtts_fallback_and_zip_split() -> None:
    assert format_rate(0) == "+0%"
    assert format_rate(-25) == "-25%"
    assert format_rate(80) == "+50%"

    # Build text long enough to produce 3 chunks at chunk_size=1500
    paragraph = (
        "Αυτό είναι ένα εκτενές ελληνικό ακαδημαϊκό απόσπασμα για τη δοκιμή του τεμαχισμού "
        "και της παράλληλης σύνθεσης φωνής με ασφαλή εναλλαγή μηχανής ήχου. "
    )
    long_greek = "\n\n".join([paragraph * 9 for _ in range(3)])

    async def fake_edge(text: str, output_path: Path, voice: str, rate_str: str) -> None:
        # Fail on chunk 1 (index 1 -> chunk_00001.mp3) to force gTTS fallback
        if output_path.name == "chunk_00001.mp3":
            raise RuntimeError("Simulated edge-tts timeout")
        _generate_real_mp3_tone(output_path, freq=440, duration=0.25)

    async def fake_gtts(text: str, output_path: Path, slow: bool = False) -> None:
        _generate_real_mp3_tone(output_path, freq=660, duration=0.25)

    with (
        patch("tts_engine._synthesize_chunk_edge", side_effect=fake_edge),
        patch("tts_engine._synthesize_chunk_gtts", side_effect=fake_gtts),
    ):
        # Single merged MP3
        res_single = generate_greek_audio(
            text=long_greek,
            base_filename="dokimi_book",
            voice="el-GR-AthinaNeural",
            rate_percent=10,
            chunk_size=1500,
            max_concurrency=3,
            max_retries=2,
            base_backoff=0.01,
            split_into_parts=False,
        )
        assert res_single.is_zip is False
        assert res_single.output_filename == "dokimi_book_el.mp3"
        assert res_single.total_chunks >= 3
        assert res_single.edge_tts_chunks == res_single.total_chunks - 1
        assert res_single.gtts_chunks == 1
        assert len(res_single.audio_bytes) > 1000

        # Split into ZIP parts (1 chunk per part -> >= 3 MP3 files inside ZIP)
        res_zip = generate_greek_audio(
            text=long_greek,
            base_filename="dokimi_book",
            voice="el-GR-NestorasNeural",
            rate_percent=0,
            chunk_size=1500,
            max_concurrency=3,
            max_retries=2,
            base_backoff=0.01,
            split_into_parts=True,
            chunks_per_part=1,
        )
        assert res_zip.is_zip is True
        assert res_zip.output_filename.endswith(".zip")
        assert res_zip.part_count == res_zip.total_chunks
        with zipfile.ZipFile(io.BytesIO(res_zip.audio_bytes), "r") as zf:
            names = zf.namelist()
            assert len(names) == res_zip.part_count
            assert all(name.endswith(".mp3") for name in names)


# ---------------------------------------------------------------------------
# 6. Colab notebook validity & Streamlit AppTest startup check
# ---------------------------------------------------------------------------


def test_colab_notebook_valid_json_and_python_syntax() -> None:
    nb_path = REPO_ROOT / "colab_mp3_to_drive.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        # Strip Colab shell magic lines (!apt-get ...) before syntax check
        py_lines = [
            line for line in cell["source"] if not line.lstrip().startswith("!")
        ]
        compile("".join(py_lines), "<colab_cell>", "exec")


def test_infer_effective_filename_android_quirks() -> None:
    from extractor import infer_effective_filename

    assert infer_effective_filename("book.pdf") == "book.pdf"
    assert infer_effective_filename("document_123", "", b"%PDF-1.7\n...") == "document_123.pdf"
    assert (
        infer_effective_filename("download", "application/pdf", b"")
        == "download.pdf"
    )
    assert infer_effective_filename("photo", "", b"\xff\xd8\xff\xe0...") == "photo.jpg"
    assert infer_effective_filename("scan", "", b"\x89PNG\r\n\x1a\n...") == "scan.png"


def test_streamlit_app_renders_without_errors() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.button) >= 1
    assert len(at.toggle) >= 1
    assert at.toggle[0].value is True  # Auto-translate enabled by default

    # Switch to images and camera modes and verify clean reruns
    at.radio[0].set_value("images").run()
    assert not at.exception, f"Images mode raised exception: {at.exception}"

    at.radio[0].set_value("camera").run()
    assert not at.exception, f"Camera mode raised exception: {at.exception}"

    # Populate session_state result and verify player + download buttons render cleanly
    at.session_state["last_result"] = {
        "audio_bytes": b"ID3\x03\x00\x00\x00\x00\x00\x00",
        "is_zip": False,
        "output_filename": "dokimi_el.mp3",
        "mime_type": "audio/mpeg",
        "part_count": 1,
        "final_text": "Δοκιμαστικό ελληνικό κείμενο για προεπισκόπηση.",
        "text_filename": "dokimi_el.txt",
        "processed_pages": 2,
        "native_pages": 1,
        "ocr_pages": 1,
        "detected_language": "en",
        "was_translated": True,
        "translation_provider": "google",
        "total_tts_chunks": 2,
        "edge_tts_chunks": 1,
        "gtts_chunks": 1,
        "warnings": ["Δοκιμαστική προειδοποίηση"],
        "autoplay_pending": True,
    }
    at.run()
    assert not at.exception, f"Result panel raised exception: {at.exception}"
    assert at.session_state["last_result"]["autoplay_pending"] is False


def test_background_job_manager_and_disk_recovery(tmp_path: Path) -> None:
    import time

    from job_manager import BackgroundJobManager, JobRequest

    async def fake_edge(text: str, output_path: Path, voice: str, rate_str: str) -> None:
        _generate_real_mp3_tone(output_path, freq=440, duration=0.25)

    with patch("tts_engine._synthesize_chunk_edge", side_effect=fake_edge):
        manager = BackgroundJobManager(base_dir=tmp_path / "jobs")
        greek_doc = "Καλημέρα! Αυτό είναι ένα δοκιμαστικό κείμενο για εκτέλεση στο παρασκήνιο."
        job_id = manager.submit(
            JobRequest(
                input_mode="doc",
                items=[("notes_el.txt", greek_doc.encode("utf-8"))],
                auto_translate=True,
                max_concurrency=2,
            )
        )

        # Wait for background daemon thread to finish
        snap = None
        for _ in range(100):
            snap = manager.get_job(job_id)
            if snap and snap.status in {"completed", "failed"}:
                break
            time.sleep(0.1)

        assert snap is not None
        assert snap.status == "completed", f"Background job failed: {snap.error}"
        assert snap.output_path is not None and snap.output_path.exists()
        assert snap.text_path is not None and snap.text_path.exists()
        assert snap.was_translated is False

        # Simulate process/page reconnect: new manager reloads completed job from disk
        reloaded_manager = BackgroundJobManager(base_dir=tmp_path / "jobs")
        reloaded = reloaded_manager.get_job(job_id)
        assert reloaded is not None
        assert reloaded.status == "completed"
        assert reloaded.output_filename.endswith(".mp3")
        assert len(reloaded_manager.list_recent_jobs()) == 1


def test_run_cli_pipeline_end_to_end(tmp_path: Path) -> None:
    from run_pipeline import run_cli_pipeline

    sample_txt = tmp_path / "greek_sample.txt"
    sample_txt.write_text(
        "Η αυτόματη ροή μετατρέπει ελληνικά κείμενα σε καθαρό αρχείο MP3.",
        encoding="utf-8",
    )

    async def fake_edge(text: str, output_path: Path, voice: str, rate_str: str) -> None:
        _generate_real_mp3_tone(output_path, freq=500, duration=0.25)

    with patch("tts_engine._synthesize_chunk_edge", side_effect=fake_edge):
        summary = run_cli_pipeline(
            input_paths=[sample_txt],
            output_dir=tmp_path / "out",
            auto_translate=True,
        )

    assert Path(str(summary["audio_path"])).exists()
    assert Path(str(summary["text_path"])).exists()
    assert summary["detected_language"] == "el"
    assert summary["edge_tts_chunks"] == 1


def test_clean_text_strips_raw_urls() -> None:
    raw = (
        "Αναφορά άρθρου (https://www.theatlantic.com/magazine/archive/2016/09/test) "
        "και http://crr.bc.edu/briefs/sample-link καθώς και www.example.org/docs.\n\n"
        "Κανονική ελληνική πρόταση που πρέπει να διατηρηθεί."
    )
    cleaned = clean_text(raw)
    assert "http://" not in cleaned
    assert "https://" not in cleaned
    assert "www.example.org" not in cleaned
    assert "()" not in cleaned
    assert "Κανονική ελληνική πρόταση που πρέπει να διατηρηθεί." in cleaned


def test_piper_joy_voice_and_third_tier_fallback() -> None:
    from tts_engine import GREEK_VOICES, PIPER_JOY_VOICE_ID

    assert PIPER_JOY_VOICE_ID in GREEK_VOICES

    # 1. Direct Joy (22 kHz) synthesis using real local model if cached, or mocked if absent
    res_joy = generate_greek_audio(
        text="Καλημέρα! Δοκιμή της ελληνικής φωνής Τζόι σε καθαρή ποιότητα.",
        base_filename="joy_test",
        voice=PIPER_JOY_VOICE_ID,
        rate_percent=10,
        max_concurrency=2,
    )
    assert res_joy.piper_chunks == 1
    assert res_joy.edge_tts_chunks == 0
    assert res_joy.gtts_chunks == 0
    assert len(res_joy.audio_bytes) > 2000

    # 2. Automatic 3rd-tier fallback: edge-tts fails AND gTTS fails -> Joy succeeds
    async def fail_edge(*args, **kwargs):
        raise RuntimeError("Simulated edge 1006")

    async def fail_gtts(*args, **kwargs):
        raise RuntimeError("Simulated gTTS 429")

    with (
        patch("tts_engine._synthesize_chunk_edge", side_effect=fail_edge),
        patch("tts_engine._synthesize_chunk_gtts", side_effect=fail_gtts),
    ):
        res_fb = generate_greek_audio(
            text="Εφεδρική σύνθεση με την ελληνική φωνή Τζόι.",
            base_filename="joy_fallback",
            voice="el-GR-AthinaNeural",
            max_retries=1,
            base_backoff=0.01,
        )
    assert res_fb.piper_chunks == 1
    assert len(res_fb.audio_bytes) > 2000


def test_per_user_job_privacy_isolation(tmp_path: Path) -> None:
    import time

    from job_manager import BackgroundJobManager, JobRequest

    async def fake_edge(text: str, output_path: Path, voice: str, rate_str: str) -> None:
        _generate_real_mp3_tone(output_path, freq=440, duration=0.2)

    with patch("tts_engine._synthesize_chunk_edge", side_effect=fake_edge):
        mgr = BackgroundJobManager(base_dir=tmp_path / "isolated_jobs")
        job_a = mgr.submit(
            JobRequest(
                input_mode="doc",
                items=[("user_a_notes.txt", "Σημειώσεις χρήστη Α.".encode("utf-8"))],
                auto_translate=False,
            )
        )
        job_b = mgr.submit(
            JobRequest(
                input_mode="doc",
                items=[("user_b_notes.txt", "Σημειώσεις χρήστη Β.".encode("utf-8"))],
                auto_translate=False,
            )
        )

        # Unguessable token length >= 16 chars
        assert len(job_a) >= 16 and len(job_b) >= 16 and job_a != job_b

        for _ in range(80):
            sa, sb = mgr.get_job(job_a), mgr.get_job(job_b)
            if sa and sb and sa.status == "completed" and sb.status == "completed":
                break
            time.sleep(0.1)

        user_a_visible = mgr.list_jobs_by_ids([job_a])
        assert [j.job_id for j in user_a_visible] == [job_a]
        assert all(j.job_id != job_b for j in user_a_visible)
        assert mgr.list_jobs_by_ids([]) == []


def test_app_icons_and_pwa_manifest() -> None:
    static_dir = REPO_ROOT / "static"
    expected_pngs = {
        "app-icon.png": (512, 512),
        "icon-512x512.png": (512, 512),
        "icon-192x192.png": (192, 192),
        "apple-touch-icon.png": (180, 180),
        "favicon-64x64.png": (64, 64),
        "favicon-32x32.png": (32, 32),
    }
    for fname, dims in expected_pngs.items():
        path = static_dir / fname
        assert path.exists(), f"Missing icon: {path}"
        with Image.open(path) as im:
            assert im.size == dims
            assert im.mode == "RGBA"
            # Corner pixel must be transparent (no white margin)
            assert im.getpixel((0, 0))[3] == 0

    assert (static_dir / "favicon.ico").exists()
    manifest = json.loads((static_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["display"] == "standalone"
    assert len(manifest["icons"]) >= 4

    for bg_name in ("app-bg.jpg", "app-bg.webp"):
        bg_path = static_dir / bg_name
        assert bg_path.exists(), f"Missing background image: {bg_path}"
        with Image.open(bg_path) as bg_im:
            assert bg_im.width >= 600 and bg_im.height >= 1000

    # Verify GitHub Pages standalone PWA shell in docs/
    docs_dir = REPO_ROOT / "docs"
    assert (docs_dir / ".nojekyll").exists()
    assert (docs_dir / "sw.js").exists()
    index_html = (docs_dir / "index.html").read_text(encoding="utf-8")
    assert "drepepaod-pdf-to-mp3-app-s4fcb1.streamlit.app" in index_html
    assert 'rel="manifest"' in index_html
    assert 'rel="apple-touch-icon"' in index_html

    docs_manifest = json.loads((docs_dir / "manifest.json").read_text(encoding="utf-8"))
    assert docs_manifest["display"] == "standalone"
    purposes = {icon.get("purpose") for icon in docs_manifest["icons"]}
    assert "any" in purposes and "maskable" in purposes
    for icon_entry in docs_manifest["icons"]:
        icon_file = docs_dir / icon_entry["src"].lstrip("./")
        assert icon_file.exists(), f"Missing PWA icon referenced in docs/manifest.json: {icon_file}"


def test_fastapi_web_server_end_to_end(tmp_path: Path) -> None:
    import time
    from fastapi.testclient import TestClient

    import web_server
    from job_manager import BackgroundJobManager

    async def fake_edge(text: str, output_path: Path, voice: str, rate_str: str) -> None:
        _generate_real_mp3_tone(output_path, freq=440, duration=0.2)

    isolated_mgr = BackgroundJobManager(base_dir=tmp_path / "web_jobs")
    with (
        patch.object(web_server, "_JOB_MANAGER", isolated_mgr),
        patch("tts_engine._synthesize_chunk_edge", side_effect=fake_edge),
    ):
        client = TestClient(web_server.app)

        # HTML shell, manifest, service worker, static icons, capabilities
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Κείμενο &amp; Εικόνα σε Ελληνικό MP3" in r_home.text
        assert len(r_home.content) < 80_000

        r_manifest = client.get("/manifest.json")
        assert r_manifest.status_code == 200
        assert r_manifest.json()["display"] == "standalone"

        r_sw = client.get("/sw.js")
        assert r_sw.status_code == 200

        r_cap = client.get("/api/capabilities")
        assert r_cap.status_code == 200
        assert r_cap.json()["ffmpeg_ok"] is True

        # Submit a Greek TXT conversion job
        greek_bytes = "Καλημέρα! Αυτό είναι δοκιμαστικό κείμενο για τη γρήγορη web εφαρμογή.".encode("utf-8")
        r_post = client.post(
            "/api/jobs",
            data={"input_mode": "doc", "auto_translate": "true", "voice": "el-GR-AthinaNeural"},
            files=[("files", ("demo.txt", greek_bytes, "text/plain"))],
        )
        assert r_post.status_code == 200
        job_id = r_post.json()["job_id"]
        assert len(job_id) >= 16

        # Poll until completed
        snap = None
        for _ in range(80):
            r_job = client.get(f"/api/jobs/{job_id}")
            assert r_job.status_code == 200
            snap = r_job.json()["job"]
            if snap["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)

        assert snap is not None and snap["status"] == "completed", snap
        assert snap["audio_ready"] is True

        # Stream MP3 and download TXT
        r_audio = client.get(f"/api/jobs/{job_id}/audio")
        assert r_audio.status_code == 200
        assert len(r_audio.content) > 500

        r_txt = client.get(f"/api/jobs/{job_id}/text")
        assert r_txt.status_code == 200
        assert "Καλημέρα" in r_txt.text

        # Private per-user listing
        r_mine = client.post("/api/jobs/mine", json={"job_ids": [job_id]})
        assert r_mine.status_code == 200
        assert [j["job_id"] for j in r_mine.json()["jobs"]] == [job_id]
