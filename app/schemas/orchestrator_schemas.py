from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class StrictBaseModel(BaseModel):
    """Base model with strict field validation."""

    model_config = ConfigDict(extra="forbid")


class OrchestratorInput(StrictBaseModel):
    """Input payload required to run the orchestrator agent.

    Can either:
    1. Receive files + user_prompt (new flow) — Orchestrator will call Profiling Agent
    2. Receive user_prompt + profile_json_path (legacy flow) — Use pre-profiled data
    """

    user_prompt: str
    profile_json_path: str | None = None
    # files will be handled separately in the API as multipart/form-data


class UserIntent(StrictBaseModel):
    """Structured understanding of the user objective."""

    raw_prompt: str
    detected_language: str
    detected_task: str
    domain: str
    task_confidence: float = Field(ge=0.0, le=1.0)
    short_description: str


class DatasetSummary(StrictBaseModel):
    """Compact dataset metadata needed for downstream routing."""

    modality: str
    total_files: int
    total_rows: int | None
    total_size_bytes: int
    quality_score: float
    detected_language_in_data: str
    avg_text_length: int | None
    num_classes: int | None
    has_label_column: bool
    label_column_name: str | None


class Constraints(StrictBaseModel):
    """Execution constraints for model selection and training."""

    execution_env: str = "local"
    max_model_params: str = "7B"
    gpu_vram_gb: int = 4
    quantization_required: bool = True
    preferred_finetuning_method: str = "lora"


class Routing(StrictBaseModel):
    """Routing decisions for next pipeline agents."""

    next_agents: list[str]
    priority_agent: str | None
    warnings: list[str] = Field(default_factory=list)


class FeasibilityStatus(str, Enum):
    """High-level feasibility status of the requested task."""

    GO = "go"
    WARNING = "warning"
    BLOCKED = "blocked"
    REDIRECT = "redirect"


class FeasibilityReport(StrictBaseModel):
    """Decision report describing whether execution should continue."""

    status: FeasibilityStatus
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    alternative_task: str | None = None
    user_message: str


class OrchestratorOutput(StrictBaseModel):
    """Final orchestrator artifact consumed by downstream agents.

    """

    job_id: str
    timestamp: str
    user_intent: UserIntent
    dataset_summary: DatasetSummary
    constraints: Constraints
    routing: Routing
    feasibility: FeasibilityReport
    profiling_summary: dict | None = None
