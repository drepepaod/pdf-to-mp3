"""Async Greek text-to-speech engine: edge-tts, gTTS fallback, offline Piper Joy (22 kHz) & ffmpeg merge."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import re
import shutil
import subprocess
import tempfile
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from cleaner import chunk_text

logger = logging.getLogger(__name__)

PIPER_JOY_VOICE_ID = "piper:el_GR-joy-medium"
_PIPER_JOY_BASE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/el/el_GR/joy/medium"
)
_PIPER_MODEL_DIR = Path(tempfile.gettempdir()) / "pdf2mp3_piper_models"
_PIPER_LOAD_LOCK = threading.Lock()
_PIPER_INFER_LOCK = threading.Lock()
_CACHED_PIPER_VOICE = None

GREEK_VOICES: dict[str, str] = {
    "el-GR-AthinaNeural": "Αθηνά (Γυναικεία - Φυσική, edge-tts)",
    "el-GR-NestorasNeural": "Νέστορας (Ανδρική - Φυσική, edge-tts)",
    PIPER_JOY_VOICE_ID: "Joy (Γυναικεία 22 kHz - Offline, χωρίς όρια)",
}

DEFAULT_VOICE = "el-GR-AthinaNeural"
DEFAULT_TTS_CHUNK_SIZE = 2500
DEFAULT_CONCURRENCY = 5
DEFAULT_CHUNKS_PER_PART = 10

ProgressCallback = Callable[[int, int, str], None]


@dataclass
class TTSResult:
    """Structured output of Greek audio synthesis."""

    audio_bytes: bytes
    is_zip: bool
    output_filename: str
    mime_type: str
    total_chunks: int
    edge_tts_chunks: int
    gtts_chunks: int
    piper_chunks: int = 0
    part_count: int = 1
    failed_chunks: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _resolve_ffmpeg_bin() -> str | None:
    """Locate system ffmpeg on PATH, falling back to bundled imageio-ffmpeg if available."""
    system_bin = shutil.which("ffmpeg")
    if system_bin:
        return system_bin
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return str(bundled)
    except Exception:
        pass
    return None


def check_ffmpeg_available() -> tuple[bool, str]:
    """Verify ffmpeg is available on PATH or via imageio-ffmpeg."""
    if _resolve_ffmpeg_bin() is None:
        return False, "Δεν βρέθηκε το ffmpeg στο σύστημα για την ένωση των MP3."
    return True, "Το ffmpeg είναι διαθέσιμο."


def format_rate(rate_percent: int) -> str:
    """Format speech rate integer [-50..+50] into edge-tts rate string (e.g. '+0%', '-15%')."""
    clamped = max(-50, min(50, int(rate_percent)))
    return f"{clamped:+d}%"


def sanitize_filename(name: str, fallback: str = "greek_audio") -> str:
    """Create a clean, safe base filename without extension."""
    stem = Path(name).stem if name else fallback
    cleaned = re.sub(r"[^\w\-. \u0370-\u03FF\u1F00-\u1FFF]+", "_", stem).strip(" ._")
    return cleaned[:80] or fallback


def _download_file_atomic(url: str, dest: Path) -> None:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for block in resp.iter_content(chunk_size=1024 * 256):
                if block:
                    fh.write(block)
    tmp_path.replace(dest)


def _ensure_piper_joy_model() -> Path:
    """Ensure the Greek Joy (22 kHz medium) ONNX voice model is present on disk."""
    # Reuse pre-downloaded path if available in /tmp/piper_joy
    existing_alt = Path(tempfile.gettempdir()) / "piper_joy" / "el_GR-joy-medium.onnx"
    if existing_alt.exists() and existing_alt.with_suffix(".onnx.json").exists():
        return existing_alt

    onnx_path = _PIPER_MODEL_DIR / "el_GR-joy-medium.onnx"
    cfg_path = _PIPER_MODEL_DIR / "el_GR-joy-medium.onnx.json"
    with _PIPER_LOAD_LOCK:
        if not onnx_path.exists() or onnx_path.stat().st_size < 1_000_000:
            _download_file_atomic(
                f"{_PIPER_JOY_BASE_URL}/el_GR-joy-medium.onnx",
                onnx_path,
            )
        if not cfg_path.exists() or cfg_path.stat().st_size < 100:
            _download_file_atomic(
                f"{_PIPER_JOY_BASE_URL}/el_GR-joy-medium.onnx.json",
                cfg_path,
            )
    return onnx_path


def _get_piper_joy_voice():
    """Load and cache the singleton Piper Joy voice (low RAM footprint)."""
    global _CACHED_PIPER_VOICE
    with _PIPER_LOAD_LOCK:
        if _CACHED_PIPER_VOICE is not None:
            return _CACHED_PIPER_VOICE
        try:
            from piper_tts import PiperVoice
        except ImportError:
            from piper import PiperVoice  # type: ignore[no-redef]

        model_path = _ensure_piper_joy_model()
        _CACHED_PIPER_VOICE = PiperVoice.load(str(model_path))
        return _CACHED_PIPER_VOICE


def _build_piper_synthesis_config(rate_percent: int):
    """Map UI rate_percent [-50..+50] to Piper SynthesisConfig(length_scale=...)."""
    try:
        from piper_tts import SynthesisConfig
    except ImportError:
        try:
            from piper import SynthesisConfig  # type: ignore[no-redef]
        except ImportError:
            return None

    clamped = max(-50, min(50, int(rate_percent)))
    speed_factor = max(0.5, min(1.5, 1.0 + clamped / 100.0))
    length_scale = round(1.0 / speed_factor, 3)
    return SynthesisConfig(length_scale=length_scale)


def _split_piper_segments(text: str, max_len: int = 350) -> list[str]:
    """Split text into safe <=350-char sentences so ONNX inference stays fast and O(N)."""
    cleaned = re.sub(r"(?:https?://|www\.)\S+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return [" "]

    segments: list[str] = []
    for sent in re.split(r"(?<=[.!?;·…])\s+", cleaned):
        sent = sent.strip()
        if not sent:
            continue
        while len(sent) > max_len:
            cut = sent.rfind(" ", 0, max_len)
            if cut < 50:
                cut = max_len
            segments.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            segments.append(sent)
    return segments or [" "]


def _synthesize_chunk_piper_sync(
    text: str,
    output_path: Path,
    rate_percent: int = 0,
) -> None:
    ffmpeg_bin = _resolve_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise RuntimeError("Δεν βρέθηκε το ffmpeg για την κωδικοποίηση ήχου Joy.")

    voice = _get_piper_joy_voice()
    syn_cfg = _build_piper_synthesis_config(rate_percent)
    sample_rate = int(voice.config.sample_rate)
    segments = _split_piper_segments(text)
    para_pause_pcm = b"\x00\x00" * int(sample_rate * 0.35)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "libmp3lame",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-b:a",
        "96k",
        str(output_path),
    ]

    with _PIPER_INFER_LOCK:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            assert proc.stdin is not None
            try:
                for seg in segments:
                    iterator = (
                        voice.synthesize(seg, syn_config=syn_cfg)
                        if syn_cfg is not None
                        else voice.synthesize(seg)
                    )
                    for audio_chunk in iterator:
                        proc.stdin.write(audio_chunk.audio_int16_bytes)
                proc.stdin.write(para_pause_pcm)
            finally:
                proc.stdin.close()

            stderr_bytes = proc.stderr.read() if proc.stderr else b""
            ret = proc.wait()

    if ret != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        err_tail = stderr_bytes.decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(f"Αποτυχία Piper Joy TTS (ffmpeg {ret}): {err_tail}")


async def _synthesize_chunk_piper(
    text: str,
    output_path: Path,
    rate_percent: int = 0,
) -> None:
    await asyncio.to_thread(_synthesize_chunk_piper_sync, text, output_path, rate_percent)


async def _synthesize_chunk_edge(
    text: str,
    output_path: Path,
    voice: str,
    rate_str: str,
) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str)
    await communicate.save(str(output_path))
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Το edge-tts παρήγαγε κενό αρχείο ήχου.")


async def _synthesize_chunk_gtts(
    text: str,
    output_path: Path,
    slow: bool = False,
) -> None:
    def _run_sync() -> None:
        from gtts import gTTS

        tts = gTTS(text=text, lang="el", slow=slow)
        tts.save(str(output_path))

    await asyncio.to_thread(_run_sync)
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Το gTTS παρήγαγε κενό αρχείο ήχου.")


async def _synthesize_chunk_with_fallback(
    chunk_index: int,
    text: str,
    output_path: Path,
    voice: str,
    rate_percent: int,
    max_retries: int = 3,
    base_backoff: float = 1.0,
    skip_edge: bool = False,
    skip_gtts: bool = False,
) -> tuple[int, Path, str, str | None]:
    """Synthesize a single chunk using selected voice with automatic fallbacks."""
    # Direct offline Joy (22 kHz) voice path
    if voice == PIPER_JOY_VOICE_ID:
        try:
            await _synthesize_chunk_piper(text, output_path, rate_percent=rate_percent)
            return chunk_index, output_path, "piper-joy", None
        except Exception as piper_exc:
            logger.warning("Piper Joy failed on chunk %d: %s; trying gTTS.", chunk_index + 1, piper_exc)
            if output_path.exists():
                output_path.unlink(missing_ok=True)
            await _synthesize_chunk_gtts(text, output_path, slow=(rate_percent <= -25))
            return (
                chunk_index,
                output_path,
                "gTTS",
                f"Το τμήμα {chunk_index + 1} δημιουργήθηκε με gTTS (αποτυχία Joy: {piper_exc}).",
            )

    rate_str = format_rate(rate_percent)
    edge_error: Exception | None = None

    if not skip_edge:
        for attempt in range(max(1, int(max_retries))):
            try:
                await _synthesize_chunk_edge(text, output_path, voice=voice, rate_str=rate_str)
                return chunk_index, output_path, "edge-tts", None
            except Exception as exc:
                edge_error = exc
                logger.warning(
                    "edge-tts failed on chunk %d (attempt %d/%d): %s",
                    chunk_index + 1,
                    attempt + 1,
                    max_retries,
                    exc,
                )
                if output_path.exists():
                    output_path.unlink(missing_ok=True)
                if attempt + 1 < max_retries:
                    await asyncio.sleep(base_backoff * (2**attempt))

    # Fallback 1: gTTS (lang="el")
    gtts_error: Exception | None = None
    if not skip_gtts:
        slow_mode = rate_percent <= -25
        for attempt in range(2):
            try:
                await _synthesize_chunk_gtts(text, output_path, slow=slow_mode)
                warning = None
                if not skip_edge:
                    warning = (
                        f"Το τμήμα {chunk_index + 1} δημιουργήθηκε με εναλλακτική μηχανή gTTS "
                        f"(το edge-tts απέτυχε: {edge_error})."
                    )
                return chunk_index, output_path, "gTTS", warning
            except Exception as exc:
                gtts_error = exc
                logger.warning(
                    "gTTS fallback failed on chunk %d (attempt %d/2): %s",
                    chunk_index + 1,
                    attempt + 1,
                    exc,
                )
                if output_path.exists():
                    output_path.unlink(missing_ok=True)
                if attempt == 0:
                    await asyncio.sleep(base_backoff)

    # Fallback 2: offline Piper Joy (22 kHz) — zero rate limits!
    try:
        await _synthesize_chunk_piper(text, output_path, rate_percent=rate_percent)
        warning = None
        if not skip_gtts:
            warning = (
                f"Το τμήμα {chunk_index + 1} ολοκληρώθηκε με την offline φωνή Joy (22 kHz) "
                f"επειδή τόσο το edge-tts όσο και το gTTS παρουσίασαν όριο/σφάλμα."
            )
        return chunk_index, output_path, "piper-joy", warning
    except Exception as piper_exc:
        raise RuntimeError(
            f"Αποτυχία σύνθεσης ήχου στο τμήμα {chunk_index + 1} "
            f"(edge-tts: {edge_error} | gTTS: {gtts_error} | Joy: {piper_exc})."
        ) from piper_exc


def merge_mp3_files(
    mp3_paths: Sequence[Path],
    output_path: Path,
    sample_rate: int = 24000,
    bitrate: str = "96k",
) -> Path:
    """Safely concatenate & re-encode MP3 chunks with ffmpeg for uniform playback/duration."""
    if not mp3_paths:
        raise ValueError("Δεν υπάρχουν τμήματα MP3 προς ένωση.")

    ffmpeg_bin = _resolve_ffmpeg_bin()
    if ffmpeg_bin is None:
        raise RuntimeError(
            "Δεν βρέθηκε το ffmpeg. Εγκαταστήστε το πακέτο ffmpeg για ένωση MP3."
        )

    concat_list_path = output_path.parent / f"{output_path.stem}_concat.txt"
    lines: list[str] = []
    for path in mp3_paths:
        resolved = path.resolve()
        if not resolved.exists() or resolved.stat().st_size == 0:
            raise FileNotFoundError(f"Λείπει ή είναι κενό το τμήμα ήχου: {resolved}")
        escaped = str(resolved).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")

    concat_list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-vn",
        "-c:a",
        "libmp3lame",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-b:a",
        bitrate,
        str(output_path),
    ]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    concat_list_path.unlink(missing_ok=True)

    if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        stderr_tail = (proc.stderr or "").strip()[-600:]
        raise RuntimeError(f"Σφάλμα ffmpeg κατά την ένωση MP3: {stderr_tail}")

    return output_path


def _create_zip_from_parts(parts: Sequence[tuple[str, Path]], zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, file_path in parts:
            zf.write(file_path, arcname=arcname)
    return zip_path


async def _synthesize_all_chunks_async(
    chunks: Sequence[str],
    work_dir: Path,
    voice: str,
    rate_percent: int,
    max_concurrency: int,
    max_retries: int,
    base_backoff: float,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[Path], int, int, int, list[int], list[str]]:
    effective_conc = 1 if voice == PIPER_JOY_VOICE_ID else max(1, min(5, int(max_concurrency)))
    semaphore = asyncio.Semaphore(effective_conc)
    total = len(chunks)
    completed = 0
    results: dict[int, tuple[Path, str]] = {}
    failed_chunks: list[int] = []
    warnings: list[str] = []
    consecutive_edge_failures = 0
    consecutive_gtts_failures = 0
    edge_circuit_open = False
    gtts_circuit_open = False
    edge_circuit_warned = False
    gtts_circuit_warned = False

    async def worker(idx: int, chunk_content: str) -> None:
        nonlocal completed, consecutive_edge_failures, consecutive_gtts_failures
        nonlocal edge_circuit_open, gtts_circuit_open, edge_circuit_warned, gtts_circuit_warned
        chunk_path = work_dir / f"chunk_{idx:05d}.mp3"
        async with semaphore:
            try:
                use_skip_edge = edge_circuit_open
                use_skip_gtts = gtts_circuit_open
                _, out_path, engine, warn = await _synthesize_chunk_with_fallback(
                    chunk_index=idx,
                    text=chunk_content,
                    output_path=chunk_path,
                    voice=voice,
                    rate_percent=rate_percent,
                    max_retries=max_retries,
                    base_backoff=base_backoff,
                    skip_edge=use_skip_edge,
                    skip_gtts=use_skip_gtts,
                )
                results[idx] = (out_path, engine)
                if voice != PIPER_JOY_VOICE_ID:
                    if engine == "edge-tts":
                        consecutive_edge_failures = 0
                    elif not use_skip_edge:
                        consecutive_edge_failures += 1
                        if consecutive_edge_failures >= 3:
                            edge_circuit_open = True
                            if not edge_circuit_warned:
                                edge_circuit_warned = True
                                warnings.append(
                                    "Το edge-tts παρουσίασε συνεχόμενες απορρίψεις (όριο IP/δικτύου)· "
                                    "έγινε αυτόματη εναλλαγή σε εναλλακτική μηχανή ήχου."
                                )
                    if engine == "gTTS":
                        consecutive_gtts_failures = 0
                    elif engine == "piper-joy" and not use_skip_gtts:
                        consecutive_gtts_failures += 1
                        if consecutive_gtts_failures >= 2:
                            gtts_circuit_open = True
                            if not gtts_circuit_warned:
                                gtts_circuit_warned = True
                                warnings.append(
                                    "Και το gTTS παρουσίασε όριο αιτημάτων· τα υπόλοιπα τμήματα "
                                    "ολοκληρώθηκαν με την offline ελληνική φωνή Joy (22 kHz)."
                                )
                if warn and len(warnings) < 10:
                    warnings.append(warn)
            except Exception as exc:
                failed_chunks.append(idx + 1)
                warnings.append(str(exc))
            finally:
                completed += 1
                if progress_callback:
                    progress_callback(
                        completed,
                        total,
                        f"Δημιουργία ελληνικού ήχου: τμήμα {completed}/{total}",
                    )

    tasks = [asyncio.create_task(worker(idx, content)) for idx, content in enumerate(chunks)]
    await asyncio.gather(*tasks)

    ordered_paths: list[Path] = []
    edge_count = 0
    gtts_count = 0
    piper_count = 0
    for idx in range(total):
        if idx in results:
            path, engine = results[idx]
            ordered_paths.append(path)
            if engine == "edge-tts":
                edge_count += 1
            elif engine == "gTTS":
                gtts_count += 1
            else:
                piper_count += 1

    failed_chunks.sort()
    return ordered_paths, edge_count, gtts_count, piper_count, failed_chunks, warnings


def _run_coroutine_safely(coro):
    """Run an async coroutine cleanly whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def generate_greek_audio(
    text: str,
    base_filename: str = "greek_audio",
    voice: str = DEFAULT_VOICE,
    rate_percent: int = 0,
    chunk_size: int = DEFAULT_TTS_CHUNK_SIZE,
    max_concurrency: int = DEFAULT_CONCURRENCY,
    max_retries: int = 3,
    base_backoff: float = 1.0,
    split_into_parts: bool = False,
    chunks_per_part: int = DEFAULT_CHUNKS_PER_PART,
    progress_callback: ProgressCallback | None = None,
) -> TTSResult:
    """Chunk Greek text, synthesize with edge-tts / gTTS / offline Piper Joy, and merge via ffmpeg."""
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Δεν υπάρχει κείμενο για μετατροπή σε ήχο.")

    valid_voice = voice if voice in GREEK_VOICES else DEFAULT_VOICE
    effective_chunk_size = max(1500, min(3500, int(chunk_size)))
    chunks = chunk_text(cleaned_text, max_chars=effective_chunk_size)
    if not chunks:
        raise ValueError("Δεν προέκυψαν έγκυρα τμήματα κειμένου για ήχο.")

    safe_base = sanitize_filename(base_filename)

    with tempfile.TemporaryDirectory(prefix="pdf2mp3_tts_") as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        ordered_paths, edge_count, gtts_count, piper_count, failed_chunks, warnings = (
            _run_coroutine_safely(
                _synthesize_all_chunks_async(
                    chunks=chunks,
                    work_dir=work_dir,
                    voice=valid_voice,
                    rate_percent=rate_percent,
                    max_concurrency=max_concurrency,
                    max_retries=max_retries,
                    base_backoff=base_backoff,
                    progress_callback=progress_callback,
                )
            )
        )

        if not ordered_paths:
            raise RuntimeError(
                "Απέτυχε η δημιουργία όλων των τμημάτων ήχου. "
                "Ελέγξτε τη σύνδεση δικτύου και δοκιμάστε ξανά."
            )

        effective_chunks_per_part = max(1, int(chunks_per_part))
        should_split = split_into_parts and len(ordered_paths) > effective_chunks_per_part

        if should_split:
            part_entries: list[tuple[str, Path]] = []
            for part_idx, start in enumerate(
                range(0, len(ordered_paths), effective_chunks_per_part), start=1
            ):
                group = ordered_paths[start : start + effective_chunks_per_part]
                part_name = f"{safe_base}_meros_{part_idx:02d}.mp3"
                part_path = work_dir / part_name
                if progress_callback:
                    progress_callback(
                        len(chunks),
                        len(chunks),
                        f"Ένωση μέρους {part_idx} με ffmpeg...",
                    )
                merge_mp3_files(group, part_path)
                part_entries.append((part_name, part_path))

            zip_filename = f"{safe_base}_el_parts.zip"
            zip_path = work_dir / zip_filename
            _create_zip_from_parts(part_entries, zip_path)
            audio_bytes = zip_path.read_bytes()

            return TTSResult(
                audio_bytes=audio_bytes,
                is_zip=True,
                output_filename=zip_filename,
                mime_type="application/zip",
                total_chunks=len(chunks),
                edge_tts_chunks=edge_count,
                gtts_chunks=gtts_count,
                piper_chunks=piper_count,
                part_count=len(part_entries),
                failed_chunks=failed_chunks,
                warnings=warnings,
            )

        if progress_callback:
            progress_callback(
                len(chunks),
                len(chunks),
                "Ένωση και επανακωδικοποίηση τελικού MP3 με ffmpeg...",
            )

        final_filename = f"{safe_base}_el.mp3"
        final_mp3_path = work_dir / final_filename
        merge_mp3_files(ordered_paths, final_mp3_path)
        audio_bytes = final_mp3_path.read_bytes()

        return TTSResult(
            audio_bytes=audio_bytes,
            is_zip=False,
            output_filename=final_filename,
            mime_type="audio/mpeg",
            total_chunks=len(chunks),
            edge_tts_chunks=edge_count,
            gtts_chunks=gtts_count,
            piper_chunks=piper_count,
            part_count=1,
            failed_chunks=failed_chunks,
            warnings=warnings,
        )
