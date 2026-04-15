from __future__ import annotations

import gc
import io
import logging
import re
from typing import Any

from pypdf import PdfReader

from app.domain.profilers.base import BaseProfiler
from app.utils.text_utils import (
    compute_text_quality_signals,
    compute_training_readiness,
    decode_text_bytes,
    detect_structure_hints,
    normalize_text,
)

logger = logging.getLogger(__name__)

# Lazy-loaded OCR reader (heavy import, only load when needed)
_ocr_reader = None


def _get_ocr_reader(languages: list[str] | None = None) -> Any:
    """Load easyocr reader once (singleton). First call downloads models (~100MB)."""
    global _ocr_reader
    if _ocr_reader is None:
        try:
            import easyocr
            langs = languages or ["en"]
            logger.info("Loading easyocr with languages: %s (first load downloads models)", langs)
            _ocr_reader = easyocr.Reader(langs, gpu=False, verbose=False)
            logger.info("easyocr loaded successfully")
        except ImportError:
            logger.warning("easyocr not installed — OCR disabled")
            return None
    return _ocr_reader


class PdfProfiler(BaseProfiler):

    # ── OCR: specific pages ────────────────────────────────────────────────────

    def _ocr_specific_pages(self, content: bytes, page_indices: list[int]) -> dict[int, str]:
        """OCR a specific set of pages. Returns {page_idx (0-based): extracted_text}."""
        results: dict[int, str] = {}

        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.warning("PyMuPDF not installed — cannot OCR image pages")
            return results

        reader = _get_ocr_reader()
        if reader is None:
            logger.warning("easyocr not available — cannot OCR image pages")
            return results

        try:
            doc = fitz.open(stream=content, filetype="pdf")
            total_pages = len(doc)
            logger.info(
                "OCR: processing %d image page(s) out of %d total",
                len(page_indices), total_pages,
            )

            for page_idx in page_indices:
                if page_idx >= total_pages:
                    continue
                try:
                    page = doc[page_idx]
                    pix = page.get_pixmap(dpi=100)  # 100 DPI: balance accuracy vs memory
                    img_bytes = pix.tobytes("png")
                    ocr_results = reader.readtext(img_bytes, detail=0, paragraph=True)
                    page_text = "\n".join(ocr_results).strip()
                    if page_text:
                        results[page_idx] = page_text
                    logger.info(
                        "OCR page %d/%d: %d chars extracted",
                        page_idx + 1, total_pages, len(page_text),
                    )
                except Exception as exc:
                    logger.warning("OCR failed for page %d: %s", page_idx + 1, exc)
                finally:
                    # Free memory after each page
                    del pix, img_bytes, ocr_results
                    gc.collect()

            doc.close()

        except Exception as exc:
            logger.error("OCR session failed: %s", exc)

        return results

    # ── OCR: all pages fallback (fully scanned PDFs) ──────────────────────────

    def _ocr_all_pages(self, content: bytes, max_pages: int = 50) -> tuple[str, list[str]]:
        """OCR all pages when pypdf yields almost no text (fully scanned PDF)."""
        warnings: list[str] = []

        try:
            import fitz
        except ImportError:
            warnings.append("ocr_skipped:pymupdf_not_installed")
            return "", warnings

        reader = _get_ocr_reader()
        if reader is None:
            warnings.append("ocr_skipped:easyocr_not_installed")
            return "", warnings

        ocr_texts: list[str] = []
        try:
            doc = fitz.open(stream=content, filetype="pdf")
            total_pages = len(doc)
            pages_to_process = min(total_pages, max_pages)
            logger.info("Full OCR fallback: %d pages (max %d)", pages_to_process, max_pages)

            for page_idx in range(pages_to_process):
                try:
                    page = doc[page_idx]
                    pix = page.get_pixmap(dpi=100)  # 100 DPI: balance accuracy vs memory
                    img_bytes = pix.tobytes("png")
                    results = reader.readtext(img_bytes, detail=0, paragraph=True)
                    page_text = "\n".join(results).strip()
                    if page_text:
                        ocr_texts.append(page_text)
                    logger.info(
                        "OCR page %d/%d: %d chars extracted",
                        page_idx + 1, pages_to_process, len(page_text),
                    )
                except Exception as exc:
                    logger.warning("OCR failed for page %d: %s", page_idx + 1, exc)
                finally:
                    # Free memory after each page
                    del pix, img_bytes, results
                    gc.collect()

            if pages_to_process < total_pages:
                warnings.append(f"ocr_truncated:processed_{pages_to_process}_of_{total_pages}_pages")

            doc.close()

        except Exception as exc:
            warnings.append(f"ocr_failed:{exc}")
            logger.error("Full OCR failed: %s", exc)

        merged = "\n\n".join(ocr_texts).strip()
        if merged:
            logger.info("Full OCR total: %d chars from %d pages", len(merged), len(ocr_texts))
        return merged, warnings

    # ── Main extraction ────────────────────────────────────────────────────────

    def _extract_text_and_meta(self, content: bytes) -> tuple[str, dict[str, Any], list[str]]:
        """Extract ALL text from PDF: text layer (pypdf) + image text (OCR).

        Strategy per page:
        1. Extract text layer via pypdf
        2. Detect pages that contain images
        3. OCR every image-containing page to extract text embedded in images
        4. Combine: text layer + image-extracted text per page
        5. Fallback: if pypdf found almost nothing AND no images detected,
           run full OCR (fully scanned PDF)
        """
        warnings: list[str] = []
        page_count = 0
        total_images = 0
        pages_with_images: list[int] = []   # 1-based for metadata
        image_page_indices: list[int] = []  # 0-based for OCR
        pages_with_tables: list[int] = []
        ocr_used = False

        # {page_idx: {"pypdf": str, "ocr": str}}
        page_data: dict[int, dict[str, str]] = {}

        # ── Step 1: pypdf text extraction per page ────────────────────────────
        try:
            reader = PdfReader(io.BytesIO(content))
            page_count = len(reader.pages)

            for page_idx, page in enumerate(reader.pages):
                extracted = page.extract_text() or ""
                page_data[page_idx] = {"pypdf": extracted.strip(), "ocr": ""}

                # Heuristic table detection
                if extracted.strip():
                    table_lines = [
                        ln for ln in extracted.split("\n")
                        if ln.count("|") >= 2
                        or ln.count("\t") >= 2
                        or (len(re.findall(r"\s{3,}", ln)) >= 2 and len(ln.split()) >= 3)
                    ]
                    if len(table_lines) >= 3:
                        pages_with_tables.append(page_idx + 1)

        except Exception as exc:
            warnings.append(f"pypdf_extraction_failed:{exc}")

        # ── Step 1b: detect image pages via PyMuPDF (far more reliable than pypdf) ──
        # Also flag pages where pypdf extracted very little text (likely image-based)
        try:
            import fitz
            fitz_doc = fitz.open(stream=content, filetype="pdf")
            for page_idx in range(len(fitz_doc)):
                page = fitz_doc[page_idx]
                fitz_images = page.get_images(full=False)  # reliable image detection
                pypdf_text = page_data.get(page_idx, {}).get("pypdf", "")
                sparse_text = len(pypdf_text.strip()) < 80  # page has barely any text

                if fitz_images or sparse_text:
                    img_count = len(fitz_images)
                    total_images += img_count
                    if page_idx + 1 not in pages_with_images:
                        pages_with_images.append(page_idx + 1)
                    if page_idx not in image_page_indices:
                        image_page_indices.append(page_idx)
                    logger.info(
                        "Page %d: %d image(s) detected by PyMuPDF, pypdf_text=%d chars → will OCR",
                        page_idx + 1, img_count, len(pypdf_text),
                    )
            fitz_doc.close()
        except ImportError:
            # PyMuPDF not available — fall back to pypdf image detection
            warnings.append("pymupdf_not_available:using_pypdf_image_detection")
            for page_idx, page in enumerate(PdfReader(io.BytesIO(content)).pages):
                try:
                    page_images = getattr(page, "images", [])
                    if page_images:
                        total_images += len(page_images)
                        pages_with_images.append(page_idx + 1)
                        image_page_indices.append(page_idx)
                except Exception:
                    pass
        except Exception as exc:
            warnings.append(f"fitz_image_detection_failed:{exc}")

        pypdf_combined = "\n".join(
            d["pypdf"] for d in page_data.values() if d["pypdf"]
        ).strip()
        text_ratio = len(pypdf_combined) / max(1, len(content))

        # ── Step 2: OCR image pages (always, not just fallback) ──────────────
        if image_page_indices:
            # Cap OCR to max 50 pages — high enough for most real documents
            # (increase further if you have enough RAM; each page ≈30-80 MB peak)
            ocr_page_limit = 50
            pages_to_ocr = image_page_indices[:ocr_page_limit]
            logger.info(
                "Found %d page(s) with images — running OCR on %d page(s) to extract image text",
                len(image_page_indices), len(pages_to_ocr),
            )
            ocr_page_texts = self._ocr_specific_pages(content, pages_to_ocr)

            for page_idx, ocr_text in ocr_page_texts.items():
                if page_idx in page_data:
                    page_data[page_idx]["ocr"] = ocr_text
                else:
                    page_data[page_idx] = {"pypdf": "", "ocr": ocr_text}

            if ocr_page_texts:
                ocr_used = True
                warnings.append(f"ocr_used:image_pages_{len(ocr_page_texts)}_pages")
                logger.info("Image OCR complete: %d page(s) yielded text", len(ocr_page_texts))

        # ── Step 3: Full OCR fallback for fully scanned PDFs ─────────────────
        elif text_ratio < 0.05 and page_count > 0:
            logger.info(
                "Low text ratio (%.3f) and no images detected — running full OCR fallback",
                text_ratio,
            )
            ocr_text, ocr_warnings = self._ocr_all_pages(content)
            warnings.extend(ocr_warnings)

            if ocr_text and len(ocr_text) > len(pypdf_combined):
                page_data = {0: {"pypdf": "", "ocr": ocr_text}}
                ocr_used = True
                warnings.append("ocr_used:full_fallback")
                logger.info("Full OCR fallback produced %d chars", len(ocr_text))

        # ── Step 4: Combine per-page text (pypdf layer + OCR) ─────────────────
        combined_pages: list[str] = []
        for page_idx in sorted(page_data.keys()):
            pypdf_t = page_data[page_idx]["pypdf"]
            ocr_t = page_data[page_idx]["ocr"]

            if pypdf_t and ocr_t:
                # Both sources: OCR re-reads the whole page including text layer.
                # Keep only OCR sentences that are NOT already in pypdf text.
                pypdf_lower = pypdf_t.lower()
                ocr_sentences = [s.strip() for s in ocr_t.split("\n") if s.strip()]
                novel_ocr = [
                    s for s in ocr_sentences
                    if len(s) > 15 and s.lower() not in pypdf_lower
                ]
                if novel_ocr:
                    combined = pypdf_t + "\n" + "\n".join(novel_ocr)
                else:
                    combined = pypdf_t  # OCR added nothing new
            elif ocr_t:
                combined = ocr_t
            else:
                combined = pypdf_t

            if combined.strip():
                combined_pages.append(combined.strip())

        final_text = "\n\n".join(combined_pages).strip()

        # Recompute ratio on final combined text
        text_ratio = len(final_text) / max(1, len(content))
        has_images = total_images > 0
        has_tables = len(pages_with_tables) > 0

        # ── Content structure classification ──────────────────────────────────
        if ocr_used and has_images and pypdf_combined:
            content_structure = "mixed_text_and_images"
        elif ocr_used and has_images:
            content_structure = "image_only_ocr"
        elif ocr_used:
            content_structure = "ocr_extracted"
        elif has_tables and has_images:
            content_structure = "mixed"
        elif has_tables:
            content_structure = "tabular"
        elif text_ratio > 0.1:
            content_structure = "prose"
        else:
            content_structure = "sparse_text"

        pdf_meta = {
            "page_count": page_count,
            "has_images": has_images,
            "total_images": total_images,
            "pages_with_images": pages_with_images[:20],
            "has_tables": has_tables,
            "pages_with_tables": pages_with_tables[:20],
            "content_structure": content_structure,
            "text_extraction_ratio": round(text_ratio, 4),
            "ocr_used": ocr_used,
        }

        if final_text:
            return final_text, pdf_meta, warnings

        fallback_text, encoding = decode_text_bytes(content)
        warnings.append(f"pdf_text_fallback_used:{encoding}")
        return fallback_text, pdf_meta, warnings

    def profile(self, filename: str, content: bytes) -> dict[str, Any]:
        raw_text, pdf_meta, warnings = self._extract_text_and_meta(content)
        text = normalize_text(raw_text)

        words = text.split()
        lines = [line for line in raw_text.split("\n") if line.strip()]

        quality = compute_text_quality_signals(raw_text)
        training = compute_training_readiness(raw_text)
        structure = detect_structure_hints(raw_text)

        snippets = {
            "head": text[:400],
            "middle": text[max(0, len(text) // 2 - 200): max(0, len(text) // 2 + 200)],
            "tail": text[-400:],
        }

        warnings.extend([f"text_noise:{flag}" for flag in quality.get("suspected_noise", [])])
        warnings.extend([f"training:{w}" for w in training.get("suitability_warnings", [])])
        risk_flags: list[str] = []
        if quality["garbled_ratio"] > 0.2:
            risk_flags.append("high_garbled_text")
        if quality["boilerplate_ratio"] > 0.3:
            risk_flags.append("high_boilerplate_text")
        if pdf_meta["content_structure"] == "image_only_ocr":
            risk_flags.append("scanned_pdf_no_text_layer")
        if pdf_meta["text_extraction_ratio"] < 0.02:
            risk_flags.append("very_low_text_content")
        if training["training_suitability"] < 0.4:
            risk_flags.append("low_training_suitability")

        return {
            "file_kind": "pdf",
            "metadata": {
                "filename": filename,
                "size_bytes": len(content),
                "page_count": pdf_meta["page_count"],
                "character_count": len(text),
                "word_count": len(words),
                "line_count": len(lines),
                "detected_language": training["language"],
                "has_images": pdf_meta["has_images"],
                "total_images": pdf_meta["total_images"],
                "pages_with_images": pdf_meta["pages_with_images"],
                "has_tables": pdf_meta["has_tables"],
                "pages_with_tables": pdf_meta["pages_with_tables"],
                "content_structure": pdf_meta["content_structure"],
                "text_extraction_ratio": pdf_meta["text_extraction_ratio"],
                "ocr_used": pdf_meta["ocr_used"],
            },
            "quality_checks": {
                **quality,
                "training_readiness": training,
                "structure_hints": structure,
            },
            "samples": snippets,
            "full_text": raw_text,
            "warnings": sorted(set(warnings)),
            "risk_flags": sorted(set(risk_flags)),
        }
