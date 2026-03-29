from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JobMetadata(StrictBaseModel):
    job_id: str
    created_at: datetime
    total_files: int
    status: Literal["success", "partial_success", "failed"]


class FileMetadata(StrictBaseModel):
    filename: str
    file_kind: Literal["csv", "pdf", "txt", "unsupported"]
    size_bytes: int
    status: Literal["success", "failed", "skipped"]
    duration_ms: float


class FileProfile(StrictBaseModel):
    metadata: FileMetadata
    profile: dict[str, Any]
    semantic_summary: str = ""
    warnings: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)


class GlobalMergedSummary(StrictBaseModel):
    total_rows_csv: int
    total_columns_csv: int
    total_documents: int
    top_risk_flags: list[str]
    warnings: list[str]


class ProfileArtifact(StrictBaseModel):
    job_metadata: JobMetadata
    per_file: list[FileProfile]
    merged_summary: GlobalMergedSummary
    semantic_summary: str
    warnings: list[str]
    risk_flags: list[str]


class ProfilePreviewArtifact(StrictBaseModel):
    job_id: str
    status: str
    total_files: int
    file_statuses: list[dict[str, Any]]
    merged_summary: dict[str, Any]


class FileExecution(StrictBaseModel):
    filename: str
    status: str
    retries: int = 0
    duration_ms: float
    error: str | None = None


class ExecutionReportArtifact(StrictBaseModel):
    job_id: str
    started_at: datetime
    finished_at: datetime
    status: str
    total_duration_ms: float
    file_executions: list[FileExecution]
    llm: dict[str, Any]
