"""Orchestrator route — entry point for the full pipeline.

Flow (POST /api/v1/orchestrator/run):
    1. Receive files + user_prompt
    2. Call DataAgent  (Phase 1: profile, Phase 2: clean, Phase 3: Q&A)
    3. Call OrchestratorAgent (feasibility check on profiling output)
    4. Return OrchestratorOutput
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import get_settings
from app.domain.services.orchestrator_agent import OrchestratorAgent
from app.domain.services.data_agent import DataAgent
from app.schemas.orchestrator_schemas import OrchestratorInput, OrchestratorOutput

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/orchestrator", tags=["Orchestrator"])
settings = get_settings()

orchestrator_service = OrchestratorAgent()
profiling_service = DataAgent()


@router.post("/run", response_model=OrchestratorOutput)
async def run_pipeline(
    user_prompt: str = Form(...),
    files: list[UploadFile] = File(...),
    output_lang: str = Form(default=""),
) -> OrchestratorOutput:
    """Full pipeline: DataAgent (Profile+Clean+Q&A) → OrchestratorAgent (feasibility)."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    loaded: list[tuple[str, bytes]] = []
    for file in files:
        content = await file.read()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {file.filename}. Max {settings.max_upload_mb} MB",
            )
        loaded.append((file.filename, content))

    # ── Step 1: DataAgent (profile + clean + generate Q&A) ───────────────────
    logger.info("pipeline step=1/DATA_AGENT files=%d", len(loaded))
    profiling_result = await asyncio.to_thread(
        profiling_service.profile_files, loaded, user_prompt, output_lang,
    )
    profiling_output = profiling_result.get("profiling_output", {})

    # Build compact profiling_summary for the frontend
    profile_artifact = profiling_result.get("artifacts", {}).get("profile.json", {})
    per_file_summaries = []
    for fp in profile_artifact.get("per_file", []):
        meta    = fp.get("metadata", {})
        profile = fp.get("profile", {})
        quality = profile.get("quality_checks", {})
        training_readiness = quality.get("training_readiness", {})
        file_entry = {
            "filename":           meta.get("filename"),
            "file_kind":          meta.get("file_kind"),
            "status":             meta.get("status"),
            "size_bytes":         meta.get("size_bytes"),
            "semantic_summary":   fp.get("semantic_summary", ""),
            "warnings":           fp.get("warnings", []),
            "risk_flags":         fp.get("risk_flags", []),
            "detected_language":  meta.get("detected_language") or training_readiness.get("language"),
            "training_readiness": training_readiness,
            "cleaning":           profile.get("cleaning"),
        }
        if meta.get("file_kind") == "csv":
            pm = profile.get("metadata", {})
            qc = profile.get("quality_checks", {})
            file_entry["csv_stats"] = {
                "row_count":                pm.get("row_count"),
                "column_count":             pm.get("column_count"),
                "duplicate_row_ratio":      qc.get("duplicate_row_ratio"),
                "high_null_columns":        qc.get("high_null_columns", []),
                "possible_target_candidates": qc.get("possible_target_candidates", []),
                "columns":                  profile.get("columns", [])[:30],
            }
        else:
            pm = profile.get("metadata", {})
            file_entry["text_stats"] = {
                "word_count":       pm.get("word_count"),
                "line_count":       pm.get("line_count"),
                "character_count":  pm.get("character_count"),
                "page_count":       pm.get("page_count"),
                "garbled_ratio":    quality.get("garbled_ratio"),
                "boilerplate_ratio": quality.get("boilerplate_ratio"),
            }
        per_file_summaries.append(file_entry)

    profiling_summary = {
        "job_id":                profiling_result.get("job_id"),
        "status":                profiling_result.get("status"),
        "total_qa_pairs":        profiling_output.get("total_qa_pairs_generated", 0),
        "qa_pairs":              profiling_output.get("qa_pairs", [])[:100],
        "data_cleaning_summary": profiling_output.get("data_cleaning_summary", ""),
        "cleaned_data_metadata": profiling_output.get("cleaned_data_metadata"),
        "per_file":              per_file_summaries,
        "merged_summary":        profile_artifact.get("merged_summary", {}),
        "semantic_summary":      profile_artifact.get("semantic_summary", ""),
    }

    # ── Step 2: OrchestratorAgent — feasibility check ────────────────────────
    logger.info("pipeline step=2/ORCHESTRATOR")
    orch_input = OrchestratorInput(user_prompt=user_prompt)
    orch_output: OrchestratorOutput = await asyncio.to_thread(
        orchestrator_service.run, orch_input, profiling_output,
    )

    orch_output = orch_output.model_copy(update={"profiling_summary": profiling_summary})
    return orch_output


@router.post("/run-legacy", response_model=OrchestratorOutput)
def run_orchestrator_legacy(input: OrchestratorInput) -> OrchestratorOutput:
    """Legacy endpoint: accepts a pre-profiled data path."""
    return orchestrator_service.run(input, profiling_output=None)


@router.get("/artifact", response_model=OrchestratorOutput)
async def get_orchestrator_artifact() -> OrchestratorOutput:
    artifact_path = Path("artifacts") / "orchestrator_output.json"
    if not artifact_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No orchestrator artifact found. Run POST /orchestrator/run first.",
        )
    content = await asyncio.to_thread(artifact_path.read_text, encoding="utf-8")
    return OrchestratorOutput.model_validate(json.loads(content))
