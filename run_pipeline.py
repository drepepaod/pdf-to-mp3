"""Headless CLI runner for pdf-to-mp3: Document/Images -> OCR -> Clean -> Greek Translation -> MP3 + TXT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cleaner import clean_text
from extractor import extract_from_document, extract_from_images, infer_effective_filename
from ocr_engine import DEFAULT_OCR_DPI, DEFAULT_OCR_LANG, SUPPORTED_IMAGE_EXTENSIONS
from translator import translate_to_greek
from tts_engine import (
    DEFAULT_CHUNKS_PER_PART,
    DEFAULT_CONCURRENCY,
    DEFAULT_TTS_CHUNK_SIZE,
    DEFAULT_VOICE,
    generate_greek_audio,
    sanitize_filename,
)


def _log_progress(done: int, total: int, msg: str) -> None:
    pct = int((done / max(1, total)) * 100)
    print(f"[{pct:3d}%] {msg}", flush=True)


def run_cli_pipeline(
    input_paths: list[Path],
    output_dir: Path,
    start_page: int | None = None,
    end_page: int | None = None,
    ocr_lang: str = DEFAULT_OCR_LANG,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    auto_translate: bool = True,
    translation_provider: str = "google",
    voice: str = DEFAULT_VOICE,
    rate_percent: int = 0,
    chunk_size: int = DEFAULT_TTS_CHUNK_SIZE,
    concurrency: int = DEFAULT_CONCURRENCY,
    split_into_parts: bool = False,
    chunks_per_part: int = DEFAULT_CHUNKS_PER_PART,
    output_name: str | None = None,
) -> dict[str, object]:
    """Execute the full pipeline locally and save MP3/ZIP + Greek TXT into output_dir."""
    if not input_paths:
        raise ValueError("Δεν δόθηκε κανένα αρχείο εισόδου.")

    output_dir.mkdir(parents=True, exist_ok=True)
    loaded_items: list[tuple[str, bytes]] = []
    for p in input_paths:
        raw = p.read_bytes()
        eff_name = infer_effective_filename(p.name, header_bytes=raw[:16])
        loaded_items.append((eff_name, raw))

    all_images = all(Path(name).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS for name, _ in loaded_items)
    if all_images:
        ext_res = extract_from_images(loaded_items, ocr_lang=ocr_lang, progress_callback=_log_progress)
    elif len(loaded_items) == 1:
        fname, raw = loaded_items[0]
        ext_res = extract_from_document(
            filename=fname,
            file_bytes=raw,
            start_page=start_page,
            end_page=end_page,
            ocr_lang=ocr_lang,
            ocr_dpi=ocr_dpi,
            enable_ocr=True,
            progress_callback=_log_progress,
        )
    else:
        texts: list[str] = []
        warnings: list[str] = []
        total_pages = processed_pages = native_pages = ocr_pages = 0
        is_md = False
        for fname, raw in loaded_items:
            r = extract_from_document(
                filename=fname,
                file_bytes=raw,
                ocr_lang=ocr_lang,
                ocr_dpi=ocr_dpi,
                enable_ocr=True,
                progress_callback=_log_progress,
            )
            if r.text.strip():
                texts.append(r.text.strip())
            warnings.extend(r.warnings)
            total_pages += r.total_pages
            processed_pages += r.processed_pages
            native_pages += r.native_pages
            ocr_pages += r.ocr_pages
            is_md = is_md or r.is_markdown
        from extractor import ExtractionResult

        ext_res = ExtractionResult(
            text="\n\n".join(texts),
            total_pages=total_pages,
            processed_pages=processed_pages,
            native_pages=native_pages,
            ocr_pages=ocr_pages,
            is_markdown=is_md,
            warnings=warnings,
        )

    cleaned = clean_text(ext_res.text, strip_markdown=ext_res.is_markdown)
    if not cleaned:
        raise RuntimeError("Δεν εντοπίστηκε αναγνώσιμο κείμενο.")

    tr_res = translate_to_greek(
        text=cleaned,
        enabled=auto_translate,
        provider=translation_provider,
        chunk_size=min(3500, max(1500, chunk_size)),
        progress_callback=_log_progress,
    )
    final_text = clean_text(tr_res.text)

    base_name = sanitize_filename(output_name or loaded_items[0][0], fallback="greek_audio")
    txt_path = output_dir / f"{base_name}_el.txt"
    txt_path.write_text(final_text, encoding="utf-8")

    tts_res = generate_greek_audio(
        text=final_text,
        base_filename=base_name,
        voice=voice,
        rate_percent=rate_percent,
        chunk_size=chunk_size,
        max_concurrency=concurrency,
        split_into_parts=split_into_parts,
        chunks_per_part=chunks_per_part,
        progress_callback=_log_progress,
    )
    audio_path = output_dir / tts_res.output_filename
    audio_path.write_bytes(tts_res.audio_bytes)

    return {
        "audio_path": str(audio_path),
        "text_path": str(txt_path),
        "is_zip": tts_res.is_zip,
        "processed_pages": ext_res.processed_pages,
        "native_pages": ext_res.native_pages,
        "ocr_pages": ext_res.ocr_pages,
        "detected_language": tr_res.detected_language,
        "was_translated": tr_res.was_translated,
        "translation_provider": tr_res.provider,
        "total_chunks": tts_res.total_chunks,
        "edge_tts_chunks": tts_res.edge_tts_chunks,
        "gtts_chunks": tts_res.gtts_chunks,
        "piper_chunks": tts_res.piper_chunks,
        "warnings": ext_res.warnings + tr_res.warnings + tts_res.warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Μετατροπή PDF/Εικόνων/DOCX/TXT/MD σε Ελληνικό MP3 + TXT."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Αρχεία εισόδου")
    parser.add_argument("--out-dir", type=Path, default=Path("./output"), help="Φάκελος εξόδου")
    parser.add_argument("--name", type=str, default=None, help="Βασικό όνομα εξόδου")
    parser.add_argument("--start-page", type=int, default=None)
    parser.add_argument("--end-page", type=int, default=None)
    parser.add_argument("--ocr-lang", default=DEFAULT_OCR_LANG, choices=["eng+ell", "eng", "ell"])
    parser.add_argument("--ocr-dpi", type=int, default=DEFAULT_OCR_DPI)
    parser.add_argument("--no-translate", action="store_true")
    parser.add_argument("--provider", default="google", choices=["google", "deepl", "gemini"])
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--rate", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_TTS_CHUNK_SIZE)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--split-zip", action="store_true")
    parser.add_argument("--chunks-per-part", type=int, default=DEFAULT_CHUNKS_PER_PART)
    args = parser.parse_args()

    summary = run_cli_pipeline(
        input_paths=args.inputs,
        output_dir=args.out_dir,
        start_page=args.start_page,
        end_page=args.end_page,
        ocr_lang=args.ocr_lang,
        ocr_dpi=args.ocr_dpi,
        auto_translate=not args.no_translate,
        translation_provider=args.provider,
        voice=args.voice,
        rate_percent=args.rate,
        chunk_size=args.chunk_size,
        concurrency=args.concurrency,
        split_into_parts=args.split_zip,
        chunks_per_part=args.chunks_per_part,
        output_name=args.name,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
