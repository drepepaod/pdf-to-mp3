"""Language detection (Unicode Greek ratio + langdetect) and chunked Greek translation.

Default provider requires zero API keys (deep-translator GoogleTranslator).
Optional providers (DeepL, Gemini) activate ONLY when API keys are supplied via
Streamlit secrets or environment variables.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping

from cleaner import chunk_text

logger = logging.getLogger(__name__)
_LANGDETECT_SEEDED = False

DEFAULT_TRANSLATION_CHUNK_SIZE = 2500
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

PROVIDER_LABELS: dict[str, str] = {
    "google": "Google Translate (Δωρεάν - Χωρίς API key)",
    "deepl": "DeepL API (από Secrets/Env)",
    "gemini": "Google Gemini API (από Secrets/Env)",
}

LANGUAGE_NAMES_EL: dict[str, str] = {
    "el": "Ελληνικά",
    "en": "Αγγλικά",
    "fr": "Γαλλικά",
    "de": "Γερμανικά",
    "es": "Ισπανικά",
    "it": "Ιταλικά",
    "pt": "Πορτογαλικά",
    "ru": "Ρωσικά",
    "nl": "Ολλανδικά",
    "tr": "Τουρκικά",
    "ar": "Αραβικά",
    "zh-cn": "Κινεζικά",
    "ja": "Ιαπωνικά",
    "ko": "Κορεατικά",
    "pl": "Πολωνικά",
    "ro": "Ρουμανικά",
    "bg": "Βουλγαρικά",
    "la": "Λατινικά",
    "unknown": "Άγνωστη γλώσσα",
}

ProgressCallback = Callable[[int, int, str], None]


@dataclass
class LanguageDetectionResult:
    """Result of combined Unicode-ratio + langdetect language detection."""

    language: str
    is_greek: bool
    greek_ratio: float
    confidence_note: str


@dataclass
class TranslationResult:
    """Structured output of translation to Greek."""

    text: str
    was_translated: bool
    detected_language: str
    greek_ratio: float
    provider: str
    total_chunks: int = 0
    translated_chunks: int = 0
    failed_chunks: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_greek_letter(ch: str) -> bool:
    code = ord(ch)
    return (0x0370 <= code <= 0x03FF) or (0x1F00 <= code <= 0x1FFF)


def compute_greek_char_ratio(text: str) -> float:
    """Return fraction of alphabetic characters that belong to Greek Unicode blocks."""
    alpha_count = 0
    greek_count = 0
    for ch in text:
        if ch.isalpha():
            alpha_count += 1
            if _is_greek_letter(ch):
                greek_count += 1
    if alpha_count == 0:
        return 0.0
    return greek_count / float(alpha_count)


def _build_detection_sample(text: str, max_sample_chars: int = 4500) -> str:
    """Take a balanced sample (start, middle, end) for robust language detection."""
    stripped = text.strip()
    if len(stripped) <= max_sample_chars:
        return stripped
    part = max_sample_chars // 3
    mid_start = max(0, (len(stripped) - part) // 2)
    return (
        stripped[:part]
        + "\n"
        + stripped[mid_start : mid_start + part]
        + "\n"
        + stripped[-part:]
    )


def detect_language(text: str) -> LanguageDetectionResult:
    """Detect language combining Greek Unicode ratio and langdetect."""
    stripped = text.strip()
    if not stripped:
        return LanguageDetectionResult(
            language="unknown",
            is_greek=False,
            greek_ratio=0.0,
            confidence_note="Κενό κείμενο.",
        )

    greek_ratio = compute_greek_char_ratio(stripped)
    sample = _build_detection_sample(stripped)

    detected_lang = "unknown"
    top_prob = 0.0
    global _LANGDETECT_SEEDED
    from langdetect import DetectorFactory, LangDetectException, detect_langs

    if not _LANGDETECT_SEEDED:
        DetectorFactory.seed = 0
        _LANGDETECT_SEEDED = True
    try:
        candidates = detect_langs(sample)
        if candidates:
            detected_lang = candidates[0].lang
            top_prob = float(candidates[0].prob)
    except LangDetectException:
        detected_lang = "el" if greek_ratio >= 0.5 else "unknown"

    # Strong Unicode signal: predominantly Greek letters
    if greek_ratio >= 0.55:
        return LanguageDetectionResult(
            language="el",
            is_greek=True,
            greek_ratio=greek_ratio,
            confidence_note=(
                f"Εντοπίστηκαν Ελληνικά ({greek_ratio * 100:.0f}% ελληνικοί χαρακτήρες)."
            ),
        )

    # Mixed academic Greek text with foreign citations/terms
    if greek_ratio >= 0.35 and detected_lang == "el":
        return LanguageDetectionResult(
            language="el",
            is_greek=True,
            greek_ratio=greek_ratio,
            confidence_note=(
                f"Εντοπίστηκαν κυρίως Ελληνικά ({greek_ratio * 100:.0f}% ελληνικοί χαρακτήρες)."
            ),
        )

    # Predominantly non-Greek text
    if greek_ratio < 0.25:
        lang_code = detected_lang if detected_lang != "el" else "unknown"
        lang_label = LANGUAGE_NAMES_EL.get(lang_code, lang_code)
        return LanguageDetectionResult(
            language=lang_code,
            is_greek=False,
            greek_ratio=greek_ratio,
            confidence_note=(
                f"Εντοπίστηκε γλώσσα: {lang_label} "
                f"(ελληνικοί χαρακτήρες: {greek_ratio * 100:.0f}%, βεβαιότητα: {top_prob * 100:.0f}%)."
            ),
        )

    is_greek = detected_lang == "el"
    lang_label = LANGUAGE_NAMES_EL.get(detected_lang, detected_lang)
    return LanguageDetectionResult(
        language=detected_lang,
        is_greek=is_greek,
        greek_ratio=greek_ratio,
        confidence_note=(
            f"Εντοπίστηκε γλώσσα: {lang_label} "
            f"(ελληνικοί χαρακτήρες: {greek_ratio * 100:.0f}%)."
        ),
    )


def _get_secret(key: str, secrets: Mapping[str, object] | None = None) -> str:
    """Safely look up an API key from optional Streamlit secrets or environment variables."""
    if secrets is not None:
        try:
            val = secrets.get(key)  # type: ignore[union-attr]
            if isinstance(val, str) and val.strip():
                return val.strip()
        except Exception:
            pass
    env_val = os.environ.get(key, "")
    return env_val.strip() if env_val else ""


def get_available_providers(secrets: Mapping[str, object] | None = None) -> list[str]:
    """Return available translation providers based on configured secrets/env vars."""
    providers = ["google"]
    if _get_secret("DEEPL_API_KEY", secrets):
        providers.append("deepl")
    if _get_secret("GEMINI_API_KEY", secrets):
        providers.append("gemini")
    return providers


def _translate_chunk_google_gtx(chunk: str) -> str:
    """Fallback to Google's public gtx endpoint via POST (more resilient on cloud IPs)."""
    import requests

    response = requests.post(
        "https://translate.googleapis.com/translate_a/single",
        params={"client": "gtx", "sl": "auto", "tl": "el", "dt": "t"},
        data={"q": chunk},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload or not isinstance(payload, list) or not payload[0]:
        raise RuntimeError("Το Google Translate (gtx) επέστρεψε κενή απόκριση.")
    translated = "".join(
        str(segment[0]) for segment in payload[0] if segment and segment[0]
    ).strip()
    if not translated:
        raise RuntimeError("Το Google Translate (gtx) επέστρεψε κενό αποτέλεσμα.")
    return translated


_DEEP_TRANSLATOR_DEGRADED = False


def _translate_chunk_google(chunk: str) -> str:
    global _DEEP_TRANSLATOR_DEGRADED
    if not _DEEP_TRANSLATOR_DEGRADED:
        try:
            from deep_translator import GoogleTranslator

            translated = GoogleTranslator(source="auto", target="el").translate(chunk)
            if translated is not None and str(translated).strip():
                return str(translated).strip()
        except Exception as primary_exc:
            _DEEP_TRANSLATOR_DEGRADED = True
            logger.warning(
                "deep-translator GoogleTranslator failed (%s); switching to gtx POST endpoint.",
                primary_exc,
            )
    return _translate_chunk_google_gtx(chunk)


def _translate_chunk_deepl(chunk: str, api_key: str) -> str:
    import requests

    base_url = (
        "https://api-free.deepl.com/v2/translate"
        if api_key.endswith(":fx")
        else "https://api.deepl.com/v2/translate"
    )
    response = requests.post(
        base_url,
        headers={"Authorization": f"DeepL-Auth-Key {api_key}"},
        data={"text": chunk, "target_lang": "EL"},
        timeout=45,
    )
    response.raise_for_status()
    payload = response.json()
    translations = payload.get("translations") or []
    if not translations or not translations[0].get("text"):
        raise RuntimeError("Το DeepL API επέστρεψε κενή απόκριση.")
    return str(translations[0]["text"]).strip()


def _translate_chunk_gemini(chunk: str, api_key: str, model: str) -> str:
    import requests

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    prompt = (
        "Μετάφρασε το παρακάτω κείμενο σε φυσικά, ακριβή, ακαδημαϊκά Ελληνικά, "
        "κατάλληλα για ανάγνωση σε audiobook. "
        "Διατήρησε τις παραγράφους και μην προσθέσεις σχόλια, εισαγωγές ή επεξηγήσεις. "
        "Επίστρεψε μόνο το μεταφρασμένο ελληνικό κείμενο:\n\n"
        f"{chunk}"
    )
    response = requests.post(
        url,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        json={
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2},
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    candidates = payload.get("candidates") or []
    if not candidates:
        raise RuntimeError("Το Gemini API δεν επέστρεψε υποψήφια μετάφραση.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(str(p.get("text", "")) for p in parts).strip()
    if not text:
        raise RuntimeError("Το Gemini API επέστρεψε κενό κείμενο.")
    return text


def _translate_single_chunk(
    chunk: str,
    provider: str,
    secrets: Mapping[str, object] | None = None,
) -> str:
    if provider == "deepl":
        api_key = _get_secret("DEEPL_API_KEY", secrets)
        if not api_key:
            raise RuntimeError("Δεν βρέθηκε DEEPL_API_KEY στα Secrets/Environment.")
        return _translate_chunk_deepl(chunk, api_key)

    if provider == "gemini":
        api_key = _get_secret("GEMINI_API_KEY", secrets)
        if not api_key:
            raise RuntimeError("Δεν βρέθηκε GEMINI_API_KEY στα Secrets/Environment.")
        model = _get_secret("GEMINI_MODEL", secrets) or DEFAULT_GEMINI_MODEL
        return _translate_chunk_gemini(chunk, api_key, model)

    return _translate_chunk_google(chunk)


def translate_to_greek(
    text: str,
    enabled: bool = True,
    provider: str = "google",
    chunk_size: int = DEFAULT_TRANSLATION_CHUNK_SIZE,
    max_retries: int = 3,
    base_backoff: float = 1.5,
    inter_chunk_delay: float = 0.35,
    secrets: Mapping[str, object] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> TranslationResult:
    """Detect language and translate non-Greek text to Greek in chunks with retries."""
    detection = detect_language(text)

    if not text.strip():
        return TranslationResult(
            text="",
            was_translated=False,
            detected_language="unknown",
            greek_ratio=0.0,
            provider="none",
        )

    if not enabled:
        if progress_callback:
            progress_callback(1, 1, "Η αυτόματη μετάφραση είναι απενεργοποιημένη.")
        return TranslationResult(
            text=text,
            was_translated=False,
            detected_language=detection.language,
            greek_ratio=detection.greek_ratio,
            provider="none",
        )

    if detection.is_greek:
        if progress_callback:
            progress_callback(
                1,
                1,
                "Το κείμενο είναι ήδη στα ελληνικά — παράκαμψη μετάφρασης.",
            )
        return TranslationResult(
            text=text,
            was_translated=False,
            detected_language="el",
            greek_ratio=detection.greek_ratio,
            provider="none",
        )

    # Validate selected provider; fall back to google if key is absent
    available = get_available_providers(secrets)
    active_provider = provider if provider in available else "google"
    warnings: list[str] = []
    if provider != active_provider:
        warnings.append(
            f"Η επιλεγμένη μηχανή μετάφρασης «{provider}» δεν διαθέτει API key· "
            "έγινε αυτόματη χρήση του Google Translate."
        )

    effective_chunk_size = max(1500, min(3500, int(chunk_size)))
    chunks = chunk_text(text, max_chars=effective_chunk_size)
    total = len(chunks)

    translated_parts: list[str] = []
    failed_chunks: list[int] = []
    translated_count = 0

    for idx, chunk in enumerate(chunks, start=1):
        if progress_callback:
            progress_callback(
                idx - 1,
                total,
                f"Μετάφραση τμήματος {idx}/{total} στα ελληνικά ({active_provider})...",
            )

        last_error: Exception | None = None
        translated_chunk: str | None = None

        for attempt in range(max(1, int(max_retries))):
            try:
                translated_chunk = _translate_single_chunk(
                    chunk,
                    provider=active_provider,
                    secrets=secrets,
                )
                break
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Translation chunk %d/%d failed on attempt %d (%s): %s",
                    idx,
                    total,
                    attempt + 1,
                    active_provider,
                    exc,
                )
                if attempt + 1 < max_retries:
                    sleep_seconds = base_backoff * (2**attempt)
                    time.sleep(sleep_seconds)

        if translated_chunk is not None:
            translated_parts.append(translated_chunk)
            translated_count += 1
        else:
            failed_chunks.append(idx)
            warnings.append(
                f"Αποτυχία μετάφρασης στο τμήμα {idx}/{total} μετά από {max_retries} "
                f"προσπάθειες ({last_error}). Διατηρήθηκε το αρχικό κείμενο για αυτό το τμήμα."
            )
            translated_parts.append(chunk)

        if progress_callback:
            progress_callback(
                idx,
                total,
                f"Ολοκληρώθηκε μετάφραση {idx}/{total}",
            )

        if idx < total and inter_chunk_delay > 0:
            time.sleep(inter_chunk_delay)

    return TranslationResult(
        text="\n\n".join(translated_parts),
        was_translated=translated_count > 0,
        detected_language=detection.language,
        greek_ratio=detection.greek_ratio,
        provider=active_provider,
        total_chunks=total,
        translated_chunks=translated_count,
        failed_chunks=failed_chunks,
        warnings=warnings,
    )
