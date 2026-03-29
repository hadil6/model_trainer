from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import get_settings
from app.domain.services.profiling_agent import ProfilingAgentService

router = APIRouter(prefix="/api/v1/profiling", tags=["profiling"])
settings = get_settings()
service = ProfilingAgentService()


@router.post("/run")
async def run_profiling(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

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

    return service.profile_files(loaded)
