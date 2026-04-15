"""MCP Server for Model Selection Agent.

Exposes 5 tools for model selection via the Model Context Protocol:
1. build_selection_metadata — Extract metadata from orchestrator output
2. search_model_zoo         — FAISS similarity search in the model zoo
3. get_model_card           — Retrieve full details of a specific model
4. rank_candidates          — LLM-based ranking of top candidates
5. generate_swift_config    — Generate ready-to-use SWIFT fine-tuning config

Run standalone:  python -m app.mcp.selection_server
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from app.core.config import get_settings
from app.domain.model_zoo.embeddings import build_query_text, search_similar_models
from app.domain.model_zoo.model_cards import get_all_cards, get_card_by_id, get_cards_by_vram
from app.domain.services.llm_client import LLMClient
from app.schemas.orchestrator_schemas import OrchestratorOutput

logger = logging.getLogger(__name__)
settings = get_settings()

mcp = FastMCP(
    "selection-agent",
    description="Model Selection Agent — selects the optimal SLM for fine-tuning via FAISS similarity and LLM ranking.",
)


# ── Tool 1: Build Selection Metadata ─────────────────────────────────────────

@mcp.tool()
def build_selection_metadata(orchestrator_output_path: str) -> str:
    """Extract structured metadata from orchestrator output for model selection.

    Args:
        orchestrator_output_path: Path to the orchestrator_output.json file.

    Returns:
        JSON string with extracted metadata including task, language, constraints, and query text.
    """
    path = Path(orchestrator_output_path)
    if not path.exists():
        return json.dumps({"error": f"File not found: {orchestrator_output_path}"})

    orch_content = json.loads(path.read_text(encoding="utf-8"))
    orch_output = OrchestratorOutput(**orch_content)

    intent = orch_output.user_intent
    dataset = orch_output.dataset_summary
    constraints = orch_output.constraints

    query_text = build_query_text(
        task=intent.detected_task,
        domain=intent.domain,
        description=intent.short_description,
        data_language=dataset.detected_language_in_data,
        modality=dataset.modality,
        total_rows=dataset.total_rows,
        quality_score=dataset.quality_score,
        gpu_vram_gb=constraints.gpu_vram_gb,
        preferred_method=constraints.preferred_finetuning_method,
        quantization_required=constraints.quantization_required,
    )

    metadata = {
        "task": intent.detected_task,
        "domain": intent.domain,
        "description": intent.short_description,
        "prompt_language": intent.detected_language,
        "data_language": dataset.detected_language_in_data,
        "modality": dataset.modality,
        "total_rows": dataset.total_rows,
        "total_size_bytes": dataset.total_size_bytes,
        "quality_score": dataset.quality_score,
        "num_classes": dataset.num_classes,
        "has_label_column": dataset.has_label_column,
        "gpu_vram_gb": constraints.gpu_vram_gb,
        "max_model_params": constraints.max_model_params,
        "quantization_required": constraints.quantization_required,
        "preferred_finetuning_method": constraints.preferred_finetuning_method,
        "query_text": query_text,
        "feasibility_status": orch_output.feasibility.status.value,
    }

    return json.dumps(metadata, ensure_ascii=False, indent=2)


# ── Tool 2: Search Model Zoo ─────────────────────────────────────────────────

@mcp.tool()
def search_model_zoo(
    query_text: str,
    max_vram_gb: float = 4.0,
    top_k: int = 3,
) -> str:
    """Search the model zoo using FAISS cosine similarity.

    Embeds the query text and compares it against all model card embeddings.
    Only models that fit within the VRAM budget are considered.

    Args:
        query_text: Natural-language description of what you need (task, language, constraints).
        max_vram_gb: Maximum VRAM available in GB (default: 4.0).
        top_k: Number of top candidates to return (default: 3).

    Returns:
        JSON array of top model candidates with similarity scores.
    """
    results = search_similar_models(
        query_text=query_text,
        max_vram_gb=max_vram_gb,
        top_k=top_k,
        embedding_model_name=settings.embedding_model,
    )

    # Clean up results for JSON output
    output = []
    for r in results:
        output.append({
            "rank": r.get("rank"),
            "model_id": r["model_id"],
            "parameters_b": r["parameters_b"],
            "similarity_score": r["similarity_score"],
            "supported_tasks": r["supported_tasks"],
            "supported_languages": r["supported_languages"],
            "min_vram_gb_qlora": r["min_vram_gb_qlora"],
            "strengths": r["strengths"],
            "tags": r["tags"],
        })

    return json.dumps(output, ensure_ascii=False, indent=2)


# ── Tool 3: Get Model Card ───────────────────────────────────────────────────

@mcp.tool()
def get_model_card(model_id: str) -> str:
    """Retrieve the full model card for a specific model.

    Args:
        model_id: HuggingFace model ID (e.g., 'Qwen/Qwen2.5-1.5B-Instruct').

    Returns:
        Full model card as JSON, or error if not found.
    """
    card = get_card_by_id(model_id)
    if card is None:
        # Try partial match
        all_cards = get_all_cards()
        matches = [c for c in all_cards if model_id.lower() in c["model_id"].lower()]
        if matches:
            card = matches[0]
        else:
            return json.dumps({"error": f"Model not found: {model_id}"})

    return json.dumps(card, ensure_ascii=False, indent=2)


# ── Tool 4: Rank Candidates ──────────────────────────────────────────────────

@mcp.tool()
def rank_candidates(
    candidates_json: str,
    task: str,
    data_language: str,
    gpu_vram_gb: int = 4,
    domain: str = "",
) -> str:
    """Use an LLM to rank model candidates and select the best one.

    Args:
        candidates_json: JSON array of model candidates (from search_model_zoo).
        task: The ML task (e.g., 'classification', 'text-generation').
        data_language: Language of the data (e.g., 'fr', 'en').
        gpu_vram_gb: Available VRAM in GB.
        domain: Business domain context.

    Returns:
        JSON with selected model ID and reasoning.
    """
    candidates = json.loads(candidates_json)
    if not candidates:
        return json.dumps({"error": "No candidates provided"})

    candidates_desc = ""
    for i, c in enumerate(candidates, 1):
        candidates_desc += (
            f"\nCandidat {i}: {c['model_id']} "
            f"({c['parameters_b']}B, VRAM={c['min_vram_gb_qlora']}GB, "
            f"score={c.get('similarity_score', 'N/A')})\n"
            f"  Tasks: {', '.join(c['supported_tasks'])}\n"
            f"  Languages: {', '.join(c['supported_languages'])}\n"
            f"  Strengths: {c['strengths']}\n"
        )

    llm_client = LLMClient(settings=settings)
    messages = [
        {
            "role": "system",
            "content": (
                "Tu es un Expert ML. Sélectionne le MEILLEUR modèle parmi les candidats. "
                "Critères: 1) VRAM compatible 2) Tâche supportée 3) Langue supportée "
                "4) Ratio taille/performance optimal. "
                "Retourne UNIQUEMENT un JSON: "
                '{"selected_model_id": "...", "selection_reasoning": "..."}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Tâche: {task}. Langue données: {data_language}. "
                f"VRAM: {gpu_vram_gb}GB. Domaine: {domain}.\n"
                f"Candidats:\n{candidates_desc}"
            ),
        },
    ]

    response = llm_client.generate_from_messages(messages)

    import re
    json_match = re.search(r"\{[\s\S]*\}", response)
    if json_match:
        return json_match.group(0)

    return json.dumps({
        "selected_model_id": candidates[0]["model_id"],
        "selection_reasoning": "LLM failed to produce valid JSON; defaulted to top FAISS candidate.",
    })


# ── Tool 5: Generate SWIFT Config ────────────────────────────────────────────

@mcp.tool()
def generate_swift_config(
    model_id: str,
    task: str = "classification",
    total_rows: int | None = None,
    max_vram_gb: float = 4.0,
) -> str:
    """Generate a ready-to-use SWIFT fine-tuning configuration.

    Args:
        model_id: HuggingFace model ID of the selected model.
        task: The ML task for fine-tuning.
        total_rows: Number of rows in the dataset (affects epochs).
        max_vram_gb: Available VRAM in GB (affects batch size).

    Returns:
        JSON with SWIFT config dict and CLI command.
    """
    card = get_card_by_id(model_id)
    if card is None:
        return json.dumps({"error": f"Model not found: {model_id}"})

    # Adapt max_length based on task
    max_length = 512
    if task in ("text-generation", "summarization", "code-generation"):
        max_length = 1024

    # Adapt batch size based on model size and VRAM
    batch_size = 1
    if card["parameters_b"] <= 1.0 and max_vram_gb >= 3.0:
        batch_size = 2

    # Adapt epochs based on dataset size
    epochs = 3
    if total_rows and total_rows > 50000:
        epochs = 1
    elif total_rows and total_rows > 10000:
        epochs = 2

    config = {
        "model_id": model_id,
        "swift_model_type": card["swift_model_type"],
        "tuner_type": "lora",
        "quant_method": "bnb",
        "quant_bits": 4,
        "lora_rank": 8,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": "all-linear",
        "gradient_checkpointing": True,
        "per_device_train_batch_size": batch_size,
        "max_length": max_length,
        "num_train_epochs": epochs,
        "learning_rate": 1e-4,
    }

    cli_command = (
        f"swift sft "
        f"--model {model_id} "
        f"--tuner_type lora "
        f"--quant_method bnb "
        f"--quant_bits 4 "
        f"--lora_rank 8 "
        f"--lora_alpha 32 "
        f"--lora_dropout 0.05 "
        f"--target_modules all-linear "
        f"--gradient_checkpointing true "
        f"--per_device_train_batch_size {batch_size} "
        f"--max_length {max_length} "
        f"--num_train_epochs {epochs} "
        f"--learning_rate 1e-4"
    )

    config["swift_cli_command"] = cli_command
    return json.dumps(config, indent=2)


# ── Standalone entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    mcp.run(transport="stdio")
