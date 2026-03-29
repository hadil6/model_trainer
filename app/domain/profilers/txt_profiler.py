from __future__ import annotations

from typing import Any

from app.domain.profilers.base import BaseProfiler
from app.utils.text_utils import compute_text_quality_signals, decode_text_bytes, detect_structure_hints, normalize_text


class TxtProfiler(BaseProfiler):
    def profile(self, filename: str, content: bytes) -> dict[str, Any]:
        decoded, encoding = decode_text_bytes(content)
        text = normalize_text(decoded)

        words = text.split()
        lines = [line for line in decoded.split("\n") if line.strip()]

        quality = compute_text_quality_signals(decoded)
        structure = detect_structure_hints(decoded)

        snippets = {
            "head": text[:400],
            "middle": text[max(0, len(text) // 2 - 200): max(0, len(text) // 2 + 200)],
            "tail": text[-400:],
        }

        risk_flags: list[str] = []
        if quality["garbled_ratio"] > 0.2:
            risk_flags.append("high_garbled_text")

        return {
            "file_kind": "txt",
            "metadata": {
                "filename": filename,
                "size_bytes": len(content),
                "encoding": encoding,
                "character_count": len(text),
                "word_count": len(words),
                "line_count": len(lines),
            },
            "quality_checks": {
                **quality,
                "structure_hints": structure,
            },
            "samples": snippets,
            "warnings": [],
            "risk_flags": risk_flags,
        }
