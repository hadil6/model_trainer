import re
import unicodedata
from typing import Any

import chardet


WHITESPACE_PATTERN = re.compile(r"\s+")


def decode_text_bytes(raw: bytes) -> tuple[str, str]:
    detected = chardet.detect(raw) or {}
    encoding = (detected.get("encoding") or "utf-8").lower()
    try:
        decoded = raw.decode(encoding)
    except (LookupError, UnicodeDecodeError):
        encoding = "utf-8"
        decoded = raw.decode("utf-8", errors="replace")
    return decoded, encoding


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return WHITESPACE_PATTERN.sub(" ", normalized).strip()


def compute_text_quality_signals(text: str) -> dict[str, Any]:
    if not text:
        return {
            "garbled_ratio": 1.0,
            "boilerplate_ratio": 0.0,
            "suspected_noise": ["empty_text"],
        }

    total_chars = len(text)
    replacement_chars = text.count("\ufffd")
    non_printable = sum(1 for ch in text if not ch.isprintable() and ch not in "\n\t")
    garbled_ratio = (replacement_chars + non_printable) / max(total_chars, 1)

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    freq: dict[str, int] = {}
    for line in lines:
        freq[line] = freq.get(line, 0) + 1

    repeated_lines = sum(count for count in freq.values() if count > 1)
    boilerplate_ratio = repeated_lines / max(len(lines), 1)

    suspected_noise: list[str] = []
    if garbled_ratio > 0.1:
        suspected_noise.append("high_garbled_ratio")
    if boilerplate_ratio > 0.3:
        suspected_noise.append("high_boilerplate")

    return {
        "garbled_ratio": round(garbled_ratio, 4),
        "boilerplate_ratio": round(boilerplate_ratio, 4),
        "suspected_noise": suspected_noise,
    }


def detect_structure_hints(text: str) -> list[str]:
    hints: list[str] = []
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    heading_like = 0
    for line in lines[:300]:
        if len(line) < 120 and (
            line.isupper() or re.match(r"^\d+(\.\d+)*\s+", line) or line.endswith(":")):
            heading_like += 1

    if heading_like >= 3:
        hints.append("contains_heading_like_structure")
    if any("table of contents" in line.lower() for line in lines[:60]):
        hints.append("possible_table_of_contents")
    if not hints:
        hints.append("unstructured_or_light_structure")

    return hints
