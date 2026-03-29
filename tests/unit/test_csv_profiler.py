from pathlib import Path

from app.domain.profilers.csv_profiler import CsvProfiler


def test_csv_profiler_minimum_fields() -> None:
    content = Path("tests/fixtures/sample.csv").read_bytes()
    result = CsvProfiler().profile("sample.csv", content)

    assert result["file_kind"] == "csv"
    assert result["metadata"]["row_count"] == 6
    assert result["metadata"]["column_count"] == 4
    assert "delimiter" in result["metadata"]
    assert "encoding" in result["metadata"]
    assert isinstance(result["columns"], list)
    assert len(result["columns"]) == 4
    assert 0 <= result["quality_checks"]["duplicate_row_ratio"] <= 1
    assert len(result["samples"]["rows"]) <= 100
