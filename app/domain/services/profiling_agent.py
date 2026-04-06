from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import get_settings
from app.domain.profilers.csv_profiler import CsvProfiler
from app.domain.profilers.pdf_profiler import PdfProfiler
from app.domain.profilers.txt_profiler import TxtProfiler
from app.domain.services.llm_client import LLMClient
from app.schemas.artifacts import (
    ExecutionReportArtifact,
    FileExecution,
    FileMetadata,
    FileProfile,
    GlobalMergedSummary,
    JobMetadata,
    ProfileArtifact,
    ProfilePreviewArtifact,
    ProfilingOutput,
)
from app.domain.services.qa_generator import QAGeneratorService
from app.utils.file_utils import detect_file_type

logger = logging.getLogger(__name__)


class ProfilingAgentService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.csv_profiler = CsvProfiler()
        self.pdf_profiler = PdfProfiler()
        self.txt_profiler = TxtProfiler()
        self.llm_client = LLMClient(self.settings)
        self.qa_generator = QAGeneratorService(self.llm_client)

    def _profile_single(self, filename: str, content: bytes) -> tuple[dict[str, Any], str | None]:
        file_kind = detect_file_type(filename)
        if file_kind == "csv":
            return self.csv_profiler.profile(filename, content), None
        if file_kind == "pdf":
            return self.pdf_profiler.profile(filename, content), None
        if file_kind == "txt":
            return self.txt_profiler.profile(filename, content), None
        return {"file_kind": "unsupported", "warnings": ["unsupported_file_type"], "risk_flags": ["unsupported"]}, "Unsupported file type"

    def _build_fallback_file_summary(self, profile: dict[str, Any]) -> str:
        kind = profile.get("file_kind", "unknown")
        metadata = profile.get("metadata", {})
        quality = profile.get("quality_checks", {})
        return (
            f"File type: {kind}. "
            f"Metadata keys: {', '.join(metadata.keys()) if metadata else 'none'}. "
            f"Quality concerns: {', '.join(quality.get('suspected_noise', [])) or 'none'}."
        )

    def _build_global_fallback(self, merged: GlobalMergedSummary) -> str:
        return (
            f"Processed {merged.total_documents} documents. "
            f"CSV rows total: {merged.total_rows_csv}, columns total: {merged.total_columns_csv}. "
            f"Top risk flags: {', '.join(merged.top_risk_flags) or 'none'}."
        )

    def _persist_artifacts(self, job_id: str, artifacts: dict[str, Any]) -> dict[str, str]:
        output_dir = Path(self.settings.artifacts_dir) / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        paths: dict[str, str] = {}
        for name, payload in artifacts.items():
            path = output_dir / name
            path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            paths[name] = str(path)
        return paths

    def profile_files(self, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        job_id = str(uuid4())
        started_at = datetime.now(UTC)

        file_profiles: list[FileProfile] = []
        executions: list[FileExecution] = []
        global_warnings: list[str] = []
        global_risk_flags: list[str] = []

        total_rows_csv = 0
        total_columns_csv = 0
        successful_files = 0

        llm_details: list[dict[str, Any]] = []

        for filename, content in files:
            tick = time.perf_counter()
            error: str | None = None
            status = "success"
            retries_used = 0

            try:
                profile_payload, error = self._profile_single(filename, content)
                if error:
                    status = "failed"

                if profile_payload.get("file_kind") == "csv":
                    total_rows_csv += int(profile_payload.get("metadata", {}).get("row_count", 0))
                    total_columns_csv += int(profile_payload.get("metadata", {}).get("column_count", 0))

                fallback = self._build_fallback_file_summary(profile_payload)
                semantic_prompt = (
                    "Provide a concise semantic profile for orchestration. Include likely modeling use cases, risks, and readiness."
                    f"\n\nProfile:\n{json.dumps(profile_payload, default=str)[:5000]}"
                )
                semantic_summary, llm_meta = self.llm_client.summarize(semantic_prompt, fallback)
                llm_details.append({"filename": filename, **llm_meta})
                retries_used = int(llm_meta.get("retries", 0) or 0)

                file_warning_list = list(profile_payload.get("warnings", []))
                file_risk_list = list(profile_payload.get("risk_flags", []))
                if error:
                    file_warning_list.append(error)
                    file_risk_list.append("profiling_failed")

                file_profile = FileProfile(
                    metadata=FileMetadata(
                        filename=filename,
                        file_kind=profile_payload.get("file_kind", "unsupported"),
                        size_bytes=len(content),
                        status="success" if status == "success" else "failed",
                        duration_ms=round((time.perf_counter() - tick) * 1000, 2),
                    ),
                    profile=profile_payload,
                    semantic_summary=semantic_summary,
                    warnings=file_warning_list,
                    risk_flags=file_risk_list,
                )
                file_profiles.append(file_profile)

                global_warnings.extend(file_warning_list)
                global_risk_flags.extend(file_risk_list)

                if status == "success":
                    successful_files += 1

            except Exception as exc:
                status = "failed"
                error = str(exc)
                global_warnings.append(f"{filename}:{error}")
                global_risk_flags.append("processing_exception")

                file_profiles.append(
                    FileProfile(
                        metadata=FileMetadata(
                            filename=filename,
                            file_kind=detect_file_type(filename),
                            size_bytes=len(content),
                            status="failed",
                            duration_ms=round((time.perf_counter() - tick) * 1000, 2),
                        ),
                        profile={"error": error},
                        semantic_summary="Profiling failed for this file.",
                        warnings=[error],
                        risk_flags=["processing_exception"],
                    )
                )

            executions.append(
                FileExecution(
                    filename=filename,
                    status=status,
                    retries=retries_used,
                    duration_ms=round((time.perf_counter() - tick) * 1000, 2),
                    error=error,
                )
            )

        finished_at = datetime.now(UTC)
        total_duration = (finished_at - started_at).total_seconds() * 1000

        status = "success"
        if successful_files == 0:
            status = "failed"
        elif successful_files < len(files):
            status = "partial_success"

        top_risks = [item for item, _ in Counter(global_risk_flags).most_common(10)]
        merged_summary = GlobalMergedSummary(
            total_rows_csv=total_rows_csv,
            total_columns_csv=total_columns_csv,
            total_documents=len(files),
            top_risk_flags=top_risks,
            warnings=sorted(set(global_warnings)),
        )

        global_prompt = (
            "Create an executive semantic summary for a multi-file profiling job. "
            "Highlight readiness, likely ML objective fit, and blocking risks."
            f"\n\nMerged summary:\n{merged_summary.model_dump_json(indent=2)}"
        )
        global_fallback = self._build_global_fallback(merged_summary)
        semantic_summary, global_llm_meta = self.llm_client.summarize(global_prompt, global_fallback)

        job_metadata = JobMetadata(
            job_id=job_id,
            created_at=started_at,
            total_files=len(files),
            status=status,
        )

        profile_artifact = ProfileArtifact(
            job_metadata=job_metadata,
            per_file=file_profiles,
            merged_summary=merged_summary,
            semantic_summary=semantic_summary,
            warnings=sorted(set(global_warnings)),
            risk_flags=top_risks,
        )

        profile_preview = ProfilePreviewArtifact(
            job_id=job_id,
            status=status,
            total_files=len(files),
            file_statuses=[
                {
                    "filename": item.metadata.filename,
                    "status": item.metadata.status,
                    "file_kind": item.metadata.file_kind,
                    "warnings_count": len(item.warnings),
                    "risk_count": len(item.risk_flags),
                }
                for item in file_profiles
            ],
            merged_summary={
                "total_rows_csv": merged_summary.total_rows_csv,
                "total_columns_csv": merged_summary.total_columns_csv,
                "total_documents": merged_summary.total_documents,
                "top_risk_flags": merged_summary.top_risk_flags,
            },
        )

        execution_report = ExecutionReportArtifact(
            job_id=job_id,
            started_at=started_at,
            finished_at=finished_at,
            status=status,
            total_duration_ms=round(total_duration, 2),
            file_executions=executions,
            llm={
                "global": global_llm_meta,
                "per_file": llm_details,
            },
        )

        # ── NEW: Generate Q&A pairs and clean data ──
        qa_pairs, cleaned_meta = self.qa_generator.generate_qa_dataset(
            [fp.model_dump() for fp in file_profiles],
            profile_artifact.model_dump(),
        )

        cleaning_summary = (
            f"Cleaned {cleaned_meta.original_row_count} rows → {cleaned_meta.cleaned_row_count} rows. "
            f"Removed {cleaned_meta.rows_removed} rows ({cleaned_meta.removal_reason_counts}). "
            f"Generated {len(qa_pairs)} Q&A pairs."
        )

        # Build ProfilingOutput
        profiling_output = ProfilingOutput(
            job_id=job_id,
            status=status,
            profile_artifact=profile_artifact,
            cleaned_data_metadata=cleaned_meta,
            qa_pairs=qa_pairs,
            total_qa_pairs_generated=len(qa_pairs),
            data_cleaning_summary=cleaning_summary,
        )

        # Persist artifacts
        artifact_payloads = {
            "profile.json": profile_artifact.model_dump(mode="json"),
            "profile_preview.json": profile_preview.model_dump(mode="json"),
            "execution_report.json": execution_report.model_dump(mode="json"),
            "profiling_output.json": profiling_output.model_dump(mode="json"),
        }
        artifact_paths = self._persist_artifacts(job_id, artifact_payloads)

        logger.info(
            "profiling_completed job_id=%s status=%s files=%d qa_pairs=%d",
            job_id, status, len(files), len(qa_pairs),
        )

        return {
            "job_id": job_id,
            "status": status,
            "profiling_output": profiling_output.model_dump(mode="json"),
            "artifacts": artifact_payloads,
            "artifact_paths": artifact_paths,
        }
