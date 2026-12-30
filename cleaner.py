"""Academic text cleaning and boundary-aware chunking for translation & TTS."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Unicode letter classes covering Latin + Greek (monotonic & polytonic)
_WORD_CHAR = r"A-Za-zÀ-ÖØ-öø-ÿ\u0370-\u03FF\u1F00-\u1FFF"
_LOWER_CHAR = r"a-zà-öø-ÿ\u03AC-\u03CE\u1F00-\u1F07\u1F10-\u1F15\u1F20-\u1F27\u1F30-\u1F37\u1F40-\u1F45\u1F50-\u1F57\u1F60-\u1F67\u1F70-\u1F7D"

_HYPHEN_LINEBREAK_RE = re.compile(
    rf"([{_WORD_CHAR}]{{2,}})[-\u2010\u2011]\s*\n\s*([{_LOWER_CHAR}]{{2,}})"
)

_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:"
    r"[-–—•·|]?\s*\d{1,5}\s*[-–—•·|]?"
    r"|(?:page|p\.|pp\.|σελ\.?|σελίδα)\s*\d{1,5}(?:\s*(?:of|/|από)\s*\d{1,5})?"
    r"|\d{1,5}\s*/\s*\d{1,5}"
    r"|[ivxlcdmIVXLCDM]{1,7}"
    r")\s*$",
    re.IGNORECASE,
)

_DECORATIVE_LINE_RE = re.compile(r"^\s*[-=_*~•·.…+|\\/#]{3,}\s*$")
_TOC_DOTS_RE = re.compile(r"\.{4,}\s*\d*\s*$")
_REPEATED_SYMBOLS_RE = re.compile(r"([=_*~•|#@\\])\1{2,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
_RAW_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\)\]]+", re.IGNORECASE)
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*\)|\[\s*\]")

# Sentence-ending punctuation including Greek question mark (;) and ano teleia (·)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;·…])\s+")


def _strip_markdown_syntax(text: str) -> str:
    """Convert common Markdown constructs into clean spoken prose."""
    # Remove fenced code markers while preserving any inner text
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text)
    # Remove images ![alt](url) -> alt
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    # Replace links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove heading prefixes (#, ##, ...)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
    # Remove blockquote prefixes
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    # Remove bold/italic/inline code markers
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Remove horizontal rules
    text = re.sub(r"(?m)^\s*(?:[-*_]\s*){3,}$", "", text)
    return text


def _remove_repeated_headers_footers(lines: list[str]) -> list[str]:
    """Drop short header/footer lines that repeat identically across pages."""
    normalized_counts: Counter[str] = Counter()
    for line in lines:
        stripped = line.strip()
        if 3 <= len(stripped) <= 90 and not stripped.endswith((".", "!", "?", ";")):
            normalized_counts[stripped] += 1

    repeated = {
        line_text
        for line_text, count in normalized_counts.items()
        if count >= 3
    }
    if not repeated:
        return lines

    return [line for line in lines if line.strip() not in repeated]


def _reflow_paragraphs(lines: list[str]) -> str:
    """Merge hard-wrapped lines within paragraphs while preserving real paragraph breaks."""
    paragraphs: list[str] = []
    current_lines: list[str] = []

    def flush() -> None:
        if current_lines:
            joined = " ".join(part.strip() for part in current_lines if part.strip())
            joined = re.sub(r"[ \t]{2,}", " ", joined).strip()
            if joined:
                paragraphs.append(joined)
            current_lines.clear()

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            flush()
            continue

        # Treat bullet/numbered list items as starting a fresh line/paragraph
        is_list_item = bool(re.match(r"^(?:[-•●▪*]|\d+[.)]|[α-ωΑ-Ωa-zA-Z][.)])\s+", stripped))
        if is_list_item and current_lines:
            flush()

        current_lines.append(stripped)

    flush()
    return "\n\n".join(paragraphs)


def clean_text(text: str, strip_markdown: bool = False) -> str:
    """Clean extracted/OCR academic text while preserving Greek accents and paragraphs."""
    if not text:
        return ""

    # 1. Normalize Unicode (NFC preserves Greek accented characters cleanly)
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u00ad", "")  # soft hyphen
    cleaned = cleaned.replace("\ufeff", "")  # BOM
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)

    if strip_markdown:
        cleaned = _strip_markdown_syntax(cleaned)

    # 2. Rejoin words broken across lines with a hyphen
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)

    # 3. Line-level filtering (page numbers, decorative separators, repeated headers)
    raw_lines = cleaned.split("\n")
    filtered_lines: list[str] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            filtered_lines.append("")
            continue
        if _DECORATIVE_LINE_RE.match(stripped):
            continue
        if _PAGE_NUMBER_LINE_RE.match(stripped):
            continue
        line_no_toc = _TOC_DOTS_RE.sub("", stripped)
        line_no_urls = _RAW_URL_RE.sub(" ", line_no_toc)
        line_no_urls = _EMPTY_BRACKETS_RE.sub("", line_no_urls)
        line_no_syms = _REPEATED_SYMBOLS_RE.sub(" ", line_no_urls).strip()
        if line_no_syms:
            filtered_lines.append(line_no_syms)

    filtered_lines = _remove_repeated_headers_footers(filtered_lines)

    # 4. Reflow broken line wraps inside paragraphs, keeping paragraph boundaries
    cleaned = _reflow_paragraphs(filtered_lines)

    # 5. Final whitespace polish
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" +([,.;:!?·])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def _split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split a single sentence longer than max_chars on clause or word boundaries."""
    if len(sentence) <= max_chars:
        return [sentence]

    parts: list[str] = []
    remaining = sentence.strip()
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        # Prefer splitting at a clause boundary (, : — – -)
        split_idx = -1
        for sep in (", ", ": ", " — ", " – ", " - ", " "):
            candidate = window.rfind(sep)
            if candidate >= max_chars // 3:
                split_idx = candidate + len(sep)
                break
        if split_idx <= 0:
            # Hard split as last resort if a single token exceeds max_chars
            split_idx = max_chars
        chunk = remaining[:split_idx].strip()
        if chunk:
            parts.append(chunk)
        remaining = remaining[split_idx:].strip()

    if remaining:
        parts.append(remaining)
    return parts


def chunk_text(text: str, max_chars: int = 2500) -> list[str]:
    """Split text into chunks <= max_chars respecting paragraph and sentence boundaries."""
    normalized = text.strip()
    if not normalized:
        return []

    limit = max(200, int(max_chars))
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]

    chunks: list[str] = []
    current = ""

    def commit_current() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
            current = ""

    for para in paragraphs:
        if len(para) <= limit:
            if not current:
                current = para
            elif len(current) + 2 + len(para) <= limit:
                current = f"{current}\n\n{para}"
            else:
                commit_current()
                current = para
            continue

        # Paragraph exceeds limit: split into sentences first
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        for sentence in sentences:
            sub_parts = _split_oversized_sentence(sentence, limit)
            for part in sub_parts:
                if not current:
                    current = part
                elif len(current) + 1 + len(part) <= limit:
                    sep = "\n\n" if current.endswith("\n") else " "
                    current = f"{current}{sep}{part}"
                else:
                    commit_current()
                    current = part
        # Keep paragraph separation after a long paragraph
        if current:
            commit_current()

    commit_current()
    return chunks
