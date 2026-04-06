from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import get_settings
from app.domain.services.orchestrator_agent import OrchestratorAgent
from app.domain.services.profiling_agent import ProfilingAgentService
from app.schemas.orchestrator_schemas import OrchestratorInput, OrchestratorOutput

router = APIRouter(prefix="/api/v1/orchestrator", tags=["Orchestrator"])
settings = get_settings()
orchestrator_service = OrchestratorAgent()
profiling_service = ProfilingAgentService()


@router.post("/run", response_model=OrchestratorOutput)
async def run_orchestrator_with_files(
    user_prompt: str = Form(...),
    files: list[UploadFile] = File(...),
) -> OrchestratorOutput:
    """
    New unified endpoint: receives files + user_prompt, orchestrates full pipeline.

    Flow:
    1. Call Profiling Agent with files
    2. Call Orchestrator Agent with profiling output
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    # Load files
    loaded: list[tuple[str, bytes]] = []
    max_bytes = settings.max_upload_mb * 1024 * 1024

    for file in files:
        content = await file.read()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {file.filename}. Max {settings.max_upload_mb}MB",
            )
        loaded.append((file.filename, content))

    # Step 1: Call Profiling Agent
    profiling_result = await asyncio.to_thread(profiling_service.profile_files, loaded)
    profiling_output = profiling_result.get("profiling_output", {})

    # Step 2: Call Orchestrator Agent
    orch_input = OrchestratorInput(user_prompt=user_prompt)
    output = await asyncio.to_thread(
        orchestrator_service.run,
        orch_input,
        profiling_output,
    )

    return output


@router.post("/run-legacy", response_model=OrchestratorOutput)
def run_orchestrator_legacy(input: OrchestratorInput) -> OrchestratorOutput:
    """
    Legacy endpoint: receives pre-profiled data path.
    """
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
    payload = json.loads(content)
    return OrchestratorOutput.model_validate(payload)
