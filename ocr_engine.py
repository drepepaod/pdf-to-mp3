"""OCR engine for images, camera captures, and scanned PDF pages.

Optimized for low-memory environments (~1 GB RAM, such as Streamlit Community Cloud):
- Processes scanned PDF pages strictly one at a time via pdf2image (first_page/last_page)
- Fixes EXIF orientation for mobile camera photos
- Applies light grayscale + auto-contrast preprocessing with Pillow
- Explicitly closes images and triggers garbage collection after every page/image
"""

from __future__ import annotations

import gc
import io
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:
    from PIL import Image

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})

OCR_LANGUAGES: dict[str, str] = {
    "eng+ell": "Αγγλικά + Ελληνικά (Προεπιλογή)",
    "eng": "Αγγλικά (eng)",
    "ell": "Ελληνικά (ell)",
}

DEFAULT_OCR_LANG = "eng+ell"
DEFAULT_OCR_DPI = 220
MAX_IMAGE_DIMENSION = 2600

ProgressCallback = Callable[[int, int, str], None]


def check_ocr_environment() -> tuple[bool, str]:
    """Verify that Tesseract (with eng/ell data) and Poppler (pdftoppm) are installed."""
    missing: list[str] = []
    if shutil.which("tesseract") is None:
        missing.append("tesseract-ocr")
    if shutil.which("pdftoppm") is None:
        missing.append("poppler-utils")

    if missing:
        return (
            False,
            f"Λείπουν απαραίτητα εργαλεία συστήματος για OCR: {', '.join(missing)}.",
        )

    try:
        proc = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        available = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
        needed_langs = [lang for lang in ("eng", "ell") if lang not in available]
        if needed_langs:
            return (
                False,
                f"Λείπουν πακέτα γλωσσών Tesseract: {', '.join(needed_langs)}.",
            )
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"Αποτυχία ελέγχου Tesseract: {exc}"

    return True, "Το περιβάλλον OCR (Tesseract eng+ell & Poppler) είναι έτοιμο."


def preprocess_image(
    image: Image.Image,
    max_dimension: int = MAX_IMAGE_DIMENSION,
) -> Image.Image:
    """Apply EXIF orientation fix, optional downscaling, grayscale, and auto-contrast."""
    from PIL import Image, ImageOps

    oriented = ImageOps.exif_transpose(image)
    try:
        width, height = oriented.size
        longest_side = max(width, height)
        if longest_side > max_dimension:
            scale = max_dimension / float(longest_side)
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            resized = oriented.resize(new_size, Image.Resampling.LANCZOS)
        else:
            resized = oriented.copy()
    finally:
        if oriented is not image:
            oriented.close()

    try:
        gray = resized.convert("L")
    finally:
        resized.close()

    try:
        enhanced = ImageOps.autocontrast(gray, cutoff=1)
    finally:
        gray.close()

    return enhanced


def ocr_image(
    image: Image.Image,
    lang: str = DEFAULT_OCR_LANG,
    psm: int = 3,
) -> str:
    """Run Tesseract OCR on a PIL Image after lightweight preprocessing."""
    import pytesseract

    valid_lang = lang if lang in OCR_LANGUAGES else DEFAULT_OCR_LANG
    processed = preprocess_image(image)
    try:
        config = f"--oem 3 --psm {psm}"
        text = pytesseract.image_to_string(processed, lang=valid_lang, config=config)
        return text.strip()
    finally:
        processed.close()
        del processed
        gc.collect()


def ocr_image_bytes(
    image_bytes: bytes,
    lang: str = DEFAULT_OCR_LANG,
    psm: int = 3,
) -> str:
    """Run OCR directly on raw image bytes (upload or st.camera_input)."""
    if not image_bytes:
        return ""

    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        text = ocr_image(img, lang=lang, psm=psm)

    gc.collect()
    return text


def ocr_images_batch(
    images: Sequence[tuple[str, bytes]],
    lang: str = DEFAULT_OCR_LANG,
    progress_callback: ProgressCallback | None = None,
) -> tuple[str, list[str]]:
    """Run OCR sequentially over an ordered sequence of (filename, bytes) images."""
    extracted_parts: list[str] = []
    warnings: list[str] = []
    total = len(images)

    for idx, (name, raw_bytes) in enumerate(images, start=1):
        if progress_callback:
            progress_callback(idx - 1, total, f"OCR εικόνας {idx}/{total}: {name}")

        try:
            page_text = ocr_image_bytes(raw_bytes, lang=lang)
            if page_text:
                extracted_parts.append(page_text)
            else:
                warnings.append(
                    f"Δεν εντοπίστηκε αναγνώσιμο κείμενο στην εικόνα «{name}»."
                )
        except Exception as exc:
            warnings.append(f"Αποτυχία OCR στην εικόνα «{name}»: {exc}")
        finally:
            gc.collect()

        if progress_callback:
            progress_callback(idx, total, f"Ολοκληρώθηκε OCR εικόνας {idx}/{total}")

    return "\n\n".join(extracted_parts), warnings


def ocr_pdf_page(
    pdf_path: str | Path,
    page_number: int,
    lang: str = DEFAULT_OCR_LANG,
    dpi: int = DEFAULT_OCR_DPI,
) -> str:
    """Render and OCR a single 1-indexed PDF page, releasing RAM immediately after."""
    from pdf2image import convert_from_path

    clamped_dpi = max(150, min(300, int(dpi)))
    rendered_pages: list[Image.Image] = []
    try:
        rendered_pages = convert_from_path(
            str(pdf_path),
            dpi=clamped_dpi,
            first_page=page_number,
            last_page=page_number,
            thread_count=1,
            fmt="png",
        )
        if not rendered_pages:
            return ""
        page_img = rendered_pages[0]
        return ocr_image(page_img, lang=lang)
    finally:
        for img in rendered_pages:
            try:
                img.close()
            except Exception:
                pass
        rendered_pages.clear()
        del rendered_pages
        gc.collect()
