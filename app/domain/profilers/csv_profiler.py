from __future__ import annotations

import io
from typing import Any

import chardet
import polars as pl

from app.core.config import get_settings
from app.domain.profilers.base import BaseProfiler


class CsvProfiler(BaseProfiler):
    def __init__(self) -> None:
        self.settings = get_settings()

    def _read_csv_best_effort(self, content: bytes) -> tuple[pl.DataFrame, str, str]:
        detected = chardet.detect(content) or {}
        encoding = (detected.get("encoding") or "utf-8").lower()
        delimiters = [",", ";", "\t", "|"]

        last_error: Exception | None = None
        for delimiter in delimiters:
            try:
                decoded = content.decode(encoding)
            except (LookupError, UnicodeDecodeError):
                encoding = "utf-8"
                decoded = content.decode("utf-8", errors="replace")

            try:
                dataframe = pl.read_csv(
                    io.StringIO(decoded),
                    separator=delimiter,
                    infer_schema_length=500,
                    ignore_errors=True,
                )
                if dataframe.width >= 1:
                    return dataframe, encoding, delimiter
            except Exception as exc:
                last_error = exc

        if last_error:
            raise ValueError(f"Unable to parse CSV content: {last_error}") from last_error
        raise ValueError("Unable to parse CSV content")

    def _infer_numeric_stats(self, series: pl.Series) -> dict[str, Any] | None:
        if series.dtype.is_numeric() and series.len() > 0:
            non_null = series.drop_nulls()
            if non_null.len() == 0:
                return None
            return {
                "min": non_null.min(),
                "max": non_null.max(),
                "mean": non_null.mean(),
                "std": non_null.std(),
                "q25": non_null.quantile(0.25),
                "q50": non_null.quantile(0.50),
                "q75": non_null.quantile(0.75),
            }
        return None

    def profile(self, filename: str, content: bytes) -> dict[str, Any]:
        dataframe, encoding, delimiter = self._read_csv_best_effort(content)
        row_count = dataframe.height
        col_count = dataframe.width

        columns: list[dict[str, Any]] = []
        likely_id_columns: list[str] = []
        possible_target_candidates: list[str] = []

        for col_name in dataframe.columns:
            series = dataframe[col_name]
            null_ratio = (series.null_count() / max(row_count, 1)) if row_count else 0.0
            unique = series.n_unique()
            unique_ratio = (unique / max(row_count, 1)) if row_count else 0.0

            numeric_stats = self._infer_numeric_stats(series)

            if (
                unique_ratio >= 0.98
                and null_ratio <= 0.05
                and ("id" in col_name.lower() or series.dtype in (pl.Int64, pl.Int32, pl.UInt64, pl.UInt32, pl.Utf8))
            ):
                likely_id_columns.append(col_name)

            if 1 < unique <= max(20, int(row_count * 0.2)):
                possible_target_candidates.append(col_name)

            columns.append(
                {
                    "name": col_name,
                    "inferred_type": str(series.dtype),
                    "null_ratio": round(float(null_ratio), 4),
                    "unique_ratio": round(float(unique_ratio), 4),
                    "numeric_stats": numeric_stats,
                }
            )

        duplicate_ratio = 0.0
        if row_count:
            duplicates = dataframe.is_duplicated().sum()
            duplicate_ratio = duplicates / row_count

        sample_size = min(100, row_count)
        sample_rows: list[dict[str, Any]] = []
        if sample_size > 0:
            sample_rows = dataframe.sample(n=sample_size, seed=self.settings.sample_seed, shuffle=True).to_dicts()

        return {
            "file_kind": "csv",
            "metadata": {
                "filename": filename,
                "size_bytes": len(content),
                "row_count": row_count,
                "column_count": col_count,
                "delimiter": delimiter,
                "encoding": encoding,
            },
            "quality_checks": {
                "duplicate_row_ratio": round(float(duplicate_ratio), 4),
                "likely_id_columns": likely_id_columns,
                "possible_target_candidates": sorted(set(possible_target_candidates)),
            },
            "columns": columns,
            "samples": {
                "random_rows_seed": self.settings.sample_seed,
                "rows": sample_rows,
            },
            "warnings": [],
            "risk_flags": [],
        }
