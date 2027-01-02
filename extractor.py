"""Document text extraction for PDF (native & hybrid/scanned), DOCX, TXT, MD, and images."""

from __future__ import annotations

import gc
import io
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from ocr_engine import (
    DEFAULT_OCR_DPI,
    DEFAULT_OCR_LANG,
    SUPPORTED_IMAGE_EXTENSIONS,
    ocr_images_batch,
    ocr_pdf_page,
)

SUPPORTED_DOC_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})
ALL_SUPPORTED_EXTENSIONS: frozenset[str] = SUPPORTED_DOC_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS

MIN_USEFUL_CHARS_PER_PAGE = 50
LARGE_SCANNED_PDF_PAGE_WARNING = 25

ProgressCallback = Callable[[int, int, str], None]


@dataclass
class ExtractionResult:
    """Structured output of content extraction across all supported input types."""

    text: str
    total_pages: int = 0
    processed_pages: int = 0
    native_pages: int = 0
    ocr_pages: int = 0
    is_markdown: bool = False
    warnings: list[str] = field(default_factory=list)


def count_useful_chars(text: str) -> int:
    """Count alphanumeric characters (excluding whitespace and punctuation)."""
    return sum(1 for ch in text if ch.isalnum())


def infer_effective_filename(
    filename: str,
    mime_type: str = "",
    header_bytes: bytes = b"",
) -> str:
    """Return filename with a reliable supported extension using name, MIME, and magic bytes.

    Mobile file pickers (especially Android Samsung My Files / Drive / WhatsApp)
    sometimes omit or alter extensions on PDFs and images.
    """
    raw_name = (filename or "document").strip()
    ext = Path(raw_name).suffix.lower()
    if ext in ALL_SUPPORTED_EXTENSIONS:
        return raw_name

    mime = (mime_type or "").lower()
    if header_bytes.startswith(b"%PDF") or "pdf" in mime:
        return f"{raw_name}.pdf"
    if header_bytes.startswith(b"\xff\xd8\xff") or "jpeg" in mime or "jpg" in mime:
        return f"{raw_name}.jpg"
    if header_bytes.startswith(b"\x89PNG\r\n\x1a\n") or "png" in mime:
        return f"{raw_name}.png"
    if (
        len(header_bytes) >= 12
        and header_bytes[:4] == b"RIFF"
        and header_bytes[8:12] == b"WEBP"
    ) or "webp" in mime:
        return f"{raw_name}.webp"
    if "wordprocessingml" in mime or mime.endswith(".docx"):
        return f"{raw_name}.docx"
    if "markdown" in mime:
        return f"{raw_name}.md"
    if "text/plain" in mime:
        return f"{raw_name}.txt"

    return raw_name


def get_pdf_page_count(pdf_bytes: bytes) -> int:
    """Return the total page count of a PDF without extracting full text."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    return len(reader.pages)


def estimate_pdf_needs_ocr(pdf_bytes: bytes, sample_pages: int = 3) -> bool:
    """Quickly sample the first few pages to guess whether a PDF is likely scanned."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        total = len(reader.pages)
        if total == 0:
            return False
        checked = min(total, sample_pages)
        low_text_pages = 0
        for idx in range(checked):
            page_text = reader.pages[idx].extract_text() or ""
            if count_useful_chars(page_text) < MIN_USEFUL_CHARS_PER_PAGE:
                low_text_pages += 1
        return low_text_pages > 0
    except Exception:
        return False


def inspect_pdf_stream(
    stream: io.BufferedIOBase | io.BytesIO,
    file_size_bytes: int = 0,
    sample_pages: int = 2,
) -> tuple[int, bool]:
    """Inspect a PDF stream in a single pass with minimal RAM usage.

    Returns (page_count, likely_scanned). Avoids duplicating file bytes and
    skips heavy text sampling for very large PDFs (> 40 MB) during upload UI render.
    """
    try:
        from pypdf import PdfReader

        stream.seek(0)
        reader = PdfReader(stream)
        total = len(reader.pages)
        likely_scanned = False
        if total > 0 and file_size_bytes <= 40 * 1024 * 1024:
            checked = min(total, sample_pages)
            for idx in range(checked):
                page_text = reader.pages[idx].extract_text() or ""
                if count_useful_chars(page_text) < MIN_USEFUL_CHARS_PER_PAGE:
                    likely_scanned = True
                    break
        del reader
        return total, likely_scanned
    finally:
        try:
            stream.seek(0)
        except Exception:
            pass
        gc.collect()


def extract_from_pdf(
    pdf_bytes: bytes,
    start_page: int | None = None,
    end_page: int | None = None,
    ocr_lang: str = DEFAULT_OCR_LANG,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    enable_ocr: bool = True,
    min_chars_for_native: int = MIN_USEFUL_CHARS_PER_PAGE,
    progress_callback: ProgressCallback | None = None,
) -> ExtractionResult:
    """Extract text from a PDF with automatic per-page OCR fallback for scanned pages."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)
    if total_pages == 0:
        return ExtractionResult(
            text="",
            total_pages=0,
            warnings=["Το PDF δεν περιέχει καμία σελίδα."],
        )

    effective_start = 1 if start_page is None else max(1, min(int(start_page), total_pages))
    effective_end = (
        total_pages
        if end_page is None
        else max(effective_start, min(int(end_page), total_pages))
    )
    pages_to_process = effective_end - effective_start + 1

    extracted_pages: list[str] = []
    warnings: list[str] = []
    native_pages = 0
    ocr_pages = 0

    with tempfile.TemporaryDirectory(prefix="pdf2mp3_extract_") as tmp_dir:
        tmp_pdf_path = Path(tmp_dir) / "input.pdf"
        tmp_pdf_path.write_bytes(pdf_bytes)

        for offset, page_num in enumerate(range(effective_start, effective_end + 1), start=1):
            if progress_callback:
                progress_callback(
                    offset - 1,
                    pages_to_process,
                    f"Ανάγνωση σελίδας PDF {page_num}/{effective_end}...",
                )

            native_text = ""
            try:
                native_text = (reader.pages[page_num - 1].extract_text() or "").strip()
            except Exception as exc:
                warnings.append(
                    f"Σφάλμα ανάγνωσης κειμένου στη σελίδα {page_num}: {exc}"
                )

            if count_useful_chars(native_text) >= min_chars_for_native:
                extracted_pages.append(native_text)
                native_pages += 1
            elif enable_ocr:
                if progress_callback:
                    progress_callback(
                        offset - 1,
                        pages_to_process,
                        f"Σκαναρισμένη σελίδα {page_num}/{effective_end} — εκτέλεση OCR...",
                    )
                try:
                    ocr_text = ocr_pdf_page(
                        tmp_pdf_path,
                        page_number=page_num,
                        lang=ocr_lang,
                        dpi=ocr_dpi,
                    )
                    if ocr_text:
                        extracted_pages.append(ocr_text)
                        ocr_pages += 1
                    elif native_text:
                        extracted_pages.append(native_text)
                        native_pages += 1
                    else:
                        warnings.append(
                            f"Η σελίδα {page_num} δεν περιείχε αναγνώσιμο κείμενο ούτε μετά το OCR."
                        )
                except Exception as exc:
                    warnings.append(f"Αποτυχία OCR στη σελίδα {page_num}: {exc}")
                    if native_text:
                        extracted_pages.append(native_text)
                finally:
                    gc.collect()
            else:
                if native_text:
                    extracted_pages.append(native_text)
                    native_pages += 1
                else:
                    warnings.append(
                        f"Η σελίδα {page_num} έχει ελάχιστο κείμενο και το OCR είναι απενεργοποιημένο."
                    )

            if progress_callback:
                progress_callback(
                    offset,
                    pages_to_process,
                    f"Ολοκληρώθηκε η σελίδα {page_num}/{effective_end}",
                )

    return ExtractionResult(
        text="\n\n".join(part for part in extracted_pages if part.strip()),
        total_pages=total_pages,
        processed_pages=pages_to_process,
        native_pages=native_pages,
        ocr_pages=ocr_pages,
        warnings=warnings,
    )


def extract_from_docx(docx_bytes: bytes) -> ExtractionResult:
    """Extract paragraph and table text from a .docx file."""
    from docx import Document

    doc = Document(io.BytesIO(docx_bytes))
    blocks: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            blocks.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_cells: list[str] = []
            seen_cells: set[int] = set()
            for cell in row.cells:
                cell_id = id(cell._tc)
                if cell_id in seen_cells:
                    continue
                seen_cells.add(cell_id)
                cell_text = " ".join(
                    p.text.strip() for p in cell.paragraphs if p.text.strip()
                )
                if cell_text:
                    row_cells.append(cell_text)
            if row_cells:
                blocks.append(" — ".join(row_cells))

    return ExtractionResult(
        text="\n\n".join(blocks),
        total_pages=1,
        processed_pages=1,
        native_pages=1,
    )


def extract_from_text_file(
    file_bytes: bytes,
    is_markdown: bool = False,
) -> ExtractionResult:
    """Decode a .txt or .md file with UTF-8 and Greek encoding fallbacks."""
    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1253", "iso-8859-7", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        decoded = file_bytes.decode("utf-8", errors="replace")

    return ExtractionResult(
        text=decoded.strip(),
        total_pages=1,
        processed_pages=1,
        native_pages=1,
        is_markdown=is_markdown,
    )


def extract_from_images(
    images: Sequence[tuple[str, bytes]],
    ocr_lang: str = DEFAULT_OCR_LANG,
    progress_callback: ProgressCallback | None = None,
) -> ExtractionResult:
    """Extract text from one or more uploaded images or camera captures via OCR."""
    text, warnings = ocr_images_batch(
        images,
        lang=ocr_lang,
        progress_callback=progress_callback,
    )
    count = len(images)
    return ExtractionResult(
        text=text,
        total_pages=count,
        processed_pages=count,
        ocr_pages=count,
        warnings=warnings,
    )


def extract_from_document(
    filename: str,
    file_bytes: bytes,
    start_page: int | None = None,
    end_page: int | None = None,
    ocr_lang: str = DEFAULT_OCR_LANG,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    enable_ocr: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> ExtractionResult:
    """Dispatch extraction based on file extension."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return extract_from_pdf(
            pdf_bytes=file_bytes,
            start_page=start_page,
            end_page=end_page,
            ocr_lang=ocr_lang,
            ocr_dpi=ocr_dpi,
            enable_ocr=enable_ocr,
            progress_callback=progress_callback,
        )
    if ext == ".docx":
        if progress_callback:
            progress_callback(1, 1, f"Ανάγνωση αρχείου Word: {filename}")
        return extract_from_docx(file_bytes)
    if ext in {".txt", ".md"}:
        if progress_callback:
            progress_callback(1, 1, f"Ανάγνωση αρχείου κειμένου: {filename}")
        return extract_from_text_file(file_bytes, is_markdown=(ext == ".md"))
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return extract_from_images(
            [(filename, file_bytes)],
            ocr_lang=ocr_lang,
            progress_callback=progress_callback,
        )

    raise ValueError(
        f"Μη υποστηριζόμενος τύπος αρχείου: «{ext or filename}». "
        "Υποστηρίζονται PDF, DOCX, TXT, MD και εικόνες JPG/PNG/WEBP."
    )
