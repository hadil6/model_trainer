from __future__ import annotations

import io
from typing import Any

from pypdf import PdfReader

from app.domain.profilers.base import BaseProfiler
from app.utils.text_utils import compute_text_quality_signals, decode_text_bytes, detect_structure_hints, normalize_text


class PdfProfiler(BaseProfiler):
    def _extract_text(self, content: bytes) -> tuple[str, list[str]]:
        warnings: list[str] = []
        text_chunks: list[str] = []

        try:
            reader = PdfReader(io.BytesIO(content))
            for page in reader.pages:
                extracted = page.extract_text() or ""
                if extracted.strip():
                    text_chunks.append(extracted)
        except Exception as exc:
            warnings.append(f"pypdf_extraction_failed:{exc}")

        merged = "\n".join(text_chunks).strip()
        if merged:
            return merged, warnings

        fallback_text, encoding = decode_text_bytes(content)
        warnings.append(f"pdf_text_fallback_used:{encoding}")
        return fallback_text, warnings

    def profile(self, filename: str, content: bytes) -> dict[str, Any]:
        raw_text, warnings = self._extract_text(content)
        text = normalize_text(raw_text)

        words = text.split()
        lines = [line for line in raw_text.split("\n") if line.strip()]

        quality = compute_text_quality_signals(raw_text)
        structure = detect_structure_hints(raw_text)

        snippets = {
            "head": text[:400],
            "middle": text[max(0, len(text) // 2 - 200): max(0, len(text) // 2 + 200)],
            "tail": text[-400:],
        }

        risk_flags: list[str] = []
        if quality["garbled_ratio"] > 0.2:
            risk_flags.append("high_garbled_text")

        return {
            "file_kind": "pdf",
            "metadata": {
                "filename": filename,
                "size_bytes": len(content),
                "character_count": len(text),
                "word_count": len(words),
                "line_count": len(lines),
            },
            "quality_checks": {
                **quality,
                "structure_hints": structure,
            },
            "samples": snippets,
            "warnings": warnings,
            "risk_flags": risk_flags,
        }
