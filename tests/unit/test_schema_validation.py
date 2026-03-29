from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.schemas.artifacts import (
    FileMetadata,
    FileProfile,
    GlobalMergedSummary,
    JobMetadata,
    ProfileArtifact,
)


def test_profile_schema_strict_validation() -> None:
    payload = ProfileArtifact(
        job_metadata=JobMetadata(
            job_id="abc",
            created_at=datetime.now(UTC),
            total_files=1,
            status="success",
        ),
        per_file=[
            FileProfile(
                metadata=FileMetadata(
                    filename="sample.csv",
                    file_kind="csv",
                    size_bytes=10,
                    status="success",
                    duration_ms=10.2,
                ),
                profile={"file_kind": "csv"},
                semantic_summary="ok",
                warnings=[],
                risk_flags=[],
            )
        ],
        merged_summary=GlobalMergedSummary(
            total_rows_csv=10,
            total_columns_csv=2,
            total_documents=1,
            top_risk_flags=[],
            warnings=[],
        ),
        semantic_summary="overall",
        warnings=[],
        risk_flags=[],
    )

    assert payload.job_metadata.job_id == "abc"


def test_profile_schema_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ProfileArtifact.model_validate(
            {
                "job_metadata": {
                    "job_id": "abc",
                    "created_at": datetime.now(UTC).isoformat(),
                    "total_files": 1,
                    "status": "success",
                    "unexpected": "value",
                },
                "per_file": [],
                "merged_summary": {
                    "total_rows_csv": 0,
                    "total_columns_csv": 0,
                    "total_documents": 0,
                    "top_risk_flags": [],
                    "warnings": [],
                },
                "semantic_summary": "",
                "warnings": [],
                "risk_flags": [],
            }
        )
