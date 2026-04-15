import json
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from app.domain.services.orchestrator_agent import OrchestratorAgent
from app.schemas.orchestrator_schemas import FeasibilityStatus, OrchestratorOutput


def _valid_llm_response(**overrides) -> str:
    """Return a valid OrchestratorOutput JSON string (without job_id/timestamp which are injected)."""
    base = {
        "user_intent": {
            "raw_prompt": "Classify my data",
            "detected_language": "en",
            "detected_task": "classification",
            "domain": "general",
            "task_confidence": 0.9,
            "short_description": "Data classification task",
        },
        "dataset_summary": {
            "modality": "tabular",
            "total_files": 1,
            "total_rows": 200,
            "total_size_bytes": 5000,
            "quality_score": 0.85,
            "detected_language_in_data": "en",
            "avg_text_length": None,
            "num_classes": 3,
            "has_label_column": True,
            "label_column_name": "target",
        },
        "constraints": {
            "execution_env": "local",
            "max_model_params": "7B",
            "gpu_vram_gb": 4,
            "quantization_required": True,
            "preferred_finetuning_method": "lora",
        },
        "routing": {
            "next_agents": ["data_prep"],
            "priority_agent": "data_prep",
            "warnings": [],
        },
        "feasibility": {
            "status": "go",
            "blocking_reasons": [],
            "warnings": [],
            "alternative_task": None,
            "user_message": "Ready to proceed!",
        },
    }
    base.update(overrides)
    return json.dumps(base)


def _make_profile(file_kind="csv", row_count=200, columns=None):
    """Build a minimal profile dict matching profiler output format."""
    if file_kind == "csv":
        return {
            "file_kind": "csv",
            "metadata": {"filename": "data.csv", "size_bytes": 5000, "row_count": row_count, "column_count": 3, "delimiter": ",", "encoding": "utf-8"},
            "columns": columns or [
                {"name": "id", "inferred_type": "Int64", "null_ratio": 0.0, "unique_ratio": 1.0},
                {"name": "feature", "inferred_type": "Float64", "null_ratio": 0.05, "unique_ratio": 0.8},
                {"name": "target", "inferred_type": "Utf8", "null_ratio": 0.0, "unique_ratio": 0.02},
            ],
            "quality_checks": {"duplicate_row_ratio": 0.0},
            "samples": {"rows": []},
            "warnings": [],
            "risk_flags": [],
        }
    return {
        "file_kind": file_kind,
        "metadata": {"filename": "doc.txt", "size_bytes": 1000, "encoding": "utf-8", "character_count": 500, "word_count": 80, "line_count": 20},
        "quality_checks": {"garbled_ratio": 0.0, "boilerplate_ratio": 0.0, "structure_hints": []},
        "samples": {"head": "text", "middle": "text", "tail": "text"},
        "warnings": [],
        "risk_flags": [],
    }


def _setup_agent(tmp_path, monkeypatch, profile, llm_response, prompt="Classify customers by the target column to predict purchase intent"):
    """Create profile file, mock LLM, and return (agent, input_data)."""
    job_dir = tmp_path / "test_job"
    job_dir.mkdir()
    profile_path = job_dir / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")

    monkeypatch.setattr(
        "app.domain.services.orchestrator_agent.get_settings",
        lambda: _mock_settings(str(tmp_path / "artifacts")),
    )

    mock_client = MagicMock()
    mock_client.generate_from_messages.return_value = llm_response

    agent = OrchestratorAgent(llm_client=mock_client)
    agent.settings = _mock_settings(str(tmp_path / "artifacts"))

    from app.schemas.orchestrator_schemas import OrchestratorInput
    input_data = OrchestratorInput(
        user_prompt=prompt,
        profile_json_path=str(profile_path),
    )
    return agent, input_data


def _mock_settings(artifacts_dir="artifacts"):
    from app.core.config import Settings
    return Settings(
        openrouter_api_key="test-key",
        artifacts_dir=artifacts_dir,
        _env_file=None,
    )


# ---------- Tests ----------


def test_run_feasible(tmp_path, monkeypatch):
    """LLM returns GO, row_count=200 — above physical minimum (10) — should stay GO."""
    profile = _make_profile(row_count=200)
    agent, input_data = _setup_agent(tmp_path, monkeypatch, profile, _valid_llm_response())

    result = agent.run(input_data)

    assert isinstance(result, OrchestratorOutput)
    assert result.feasibility.status == FeasibilityStatus.GO
    assert result.user_intent.detected_task == "classification"
    assert result.job_id == "test_job"


def test_run_blocked_by_llm(tmp_path, monkeypatch):
    """LLM returns BLOCKED status — output should preserve blocking reasons."""
    profile = _make_profile(row_count=200)
    llm_resp = _valid_llm_response(feasibility={
        "status": "blocked",
        "blocking_reasons": ["Insufficient labeled data"],
        "warnings": [],
        "alternative_task": "unsupervised clustering",
        "user_message": "Cannot proceed with classification",
    })
    agent, input_data = _setup_agent(tmp_path, monkeypatch, profile, llm_resp)

    result = agent.run(input_data)

    assert result.feasibility.status == FeasibilityStatus.BLOCKED
    assert "Insufficient labeled data" in result.feasibility.blocking_reasons


def test_run_feasibility_override_too_few_rows(tmp_path, monkeypatch):
    """LLM says GO but profile has only 5 rows (≤10) — deterministic rules should escalate to BLOCKED."""
    profile = _make_profile(row_count=5)
    agent, input_data = _setup_agent(tmp_path, monkeypatch, profile, _valid_llm_response())

    result = agent.run(input_data)

    assert result.feasibility.status == FeasibilityStatus.BLOCKED
    assert any("rows" in r for r in result.feasibility.blocking_reasons)


def test_run_feasibility_override_high_nulls(tmp_path, monkeypatch):
    """Majority of columns are >50% null — data physically unusable, should escalate to BLOCKED."""
    columns = [
        {"name": "a", "inferred_type": "Utf8", "null_ratio": 0.6, "unique_ratio": 0.5},
        {"name": "b", "inferred_type": "Float64", "null_ratio": 0.7, "unique_ratio": 0.3},
        {"name": "c", "inferred_type": "Int64", "null_ratio": 0.8, "unique_ratio": 0.1},
    ]
    profile = _make_profile(row_count=200, columns=columns)
    agent, input_data = _setup_agent(tmp_path, monkeypatch, profile, _valid_llm_response())

    result = agent.run(input_data)

    assert result.feasibility.status == FeasibilityStatus.BLOCKED
    assert any("empty" in r for r in result.feasibility.blocking_reasons)


def test_run_profile_not_found(tmp_path, monkeypatch):
    """Non-existent profile path should raise 404."""
    monkeypatch.setattr(
        "app.domain.services.orchestrator_agent.get_settings",
        lambda: _mock_settings(str(tmp_path / "artifacts")),
    )
    mock_client = MagicMock()
    agent = OrchestratorAgent(llm_client=mock_client)
    agent.settings = _mock_settings(str(tmp_path / "artifacts"))

    from app.schemas.orchestrator_schemas import OrchestratorInput
    input_data = OrchestratorInput(
        user_prompt="test",
        profile_json_path=str(tmp_path / "nonexistent" / "profile.json"),
    )

    with pytest.raises(HTTPException) as exc_info:
        agent.run(input_data)
    assert exc_info.value.status_code == 404


def test_run_invalid_llm_json(tmp_path, monkeypatch):
    """LLM returns garbage text — should raise 500."""
    profile = _make_profile(row_count=200)
    agent, input_data = _setup_agent(tmp_path, monkeypatch, profile, "This is not JSON at all")

    with pytest.raises(HTTPException) as exc_info:
        agent.run(input_data)
    assert exc_info.value.status_code == 500
