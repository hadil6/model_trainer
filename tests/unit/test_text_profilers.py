from pathlib import Path

from app.domain.profilers.pdf_profiler import PdfProfiler
from app.domain.profilers.txt_profiler import TxtProfiler


def test_txt_profiler_minimum_fields() -> None:
    content = Path("tests/fixtures/sample.txt").read_bytes()
    result = TxtProfiler().profile("sample.txt", content)

    assert result["file_kind"] == "txt"
    assert result["metadata"]["character_count"] > 0
    assert "encoding" in result["metadata"]
    assert "structure_hints" in result["quality_checks"]
    assert "samples" in result


def test_pdf_profiler_minimum_fields() -> None:
    content = Path("tests/fixtures/sample.pdf").read_bytes()
    result = PdfProfiler().profile("sample.pdf", content)

    assert result["file_kind"] == "pdf"
    assert result["metadata"]["character_count"] > 0
    assert "structure_hints" in result["quality_checks"]
    assert "samples" in result
