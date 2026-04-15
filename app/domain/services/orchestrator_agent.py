import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException

from app.core.config import get_settings
from app.domain.feasibility_rules import check_prompt_vagueness, escalate_status, evaluate_feasibility, merge_overrides
from app.domain.services.llm_client import LLMClient
from app.schemas.orchestrator_schemas import (
    FeasibilityReport,
    OrchestratorInput,
    OrchestratorOutput,
)

logger = logging.getLogger(__name__)


def _build_profile_summary(profile: dict) -> str:
    """Extract a compact, structured summary of the profile for the LLM.
    Avoids sending hundreds of raw JSON lines — only what matters for feasibility."""
    lines = []

    # ── Full profiling artifact (has per_file + merged_summary) ──────────────
    if "per_file" in profile:
        meta = profile.get("job_metadata", {})
        merged = profile.get("merged_summary", {})
        lines.append(f"FILES: {meta.get('total_files', '?')} file(s), status={meta.get('status', '?')}")
        lines.append(f"CSV_ROWS: {merged.get('total_rows_csv', 0)}")
        lines.append(f"CSV_COLS: {merged.get('total_columns_csv', 0)}")
        lines.append(f"DOCUMENTS: {merged.get('total_documents', 0)}")
        lines.append(f"TOP_RISK_FLAGS: {merged.get('top_risk_flags', [])}")
        lines.append(f"WARNINGS: {merged.get('warnings', [])}")
        lines.append(f"GLOBAL_SEMANTIC_SUMMARY: {profile.get('semantic_summary', '')[:400]}")
        lines.append("")

        for entry in profile.get("per_file", []):
            p = entry.get("profile", {})
            fmeta = entry.get("metadata", {})
            lines.append(f"  FILE: {fmeta.get('filename')} | kind={fmeta.get('file_kind')} | size={fmeta.get('size_bytes')} bytes")
            pmeta = p.get("metadata", {})
            if p.get("file_kind") == "csv":
                lines.append(f"    rows={pmeta.get('row_count')} cols={pmeta.get('column_count')} encoding={pmeta.get('encoding')}")
                cols = p.get("columns", [])
                lines.append(f"    COLUMNS: {[c['name'] for c in cols]}")
                targets = p.get("quality_checks", {}).get("possible_target_candidates", [])
                lines.append(f"    POSSIBLE_TARGETS: {targets}")
                high_null = p.get("quality_checks", {}).get("high_null_columns", [])
                dup_ratio = p.get("quality_checks", {}).get("duplicate_row_ratio", 0)
                lines.append(f"    HIGH_NULL_COLS: {high_null} | DUPLICATE_RATIO: {dup_ratio}")
                lines.append(f"    RISK_FLAGS: {p.get('risk_flags', [])}")
                # Sample rows (first 3 only)
                rows = p.get("samples", {}).get("rows", [])[:3]
                lines.append(f"    SAMPLE_ROWS (first 3): {json.dumps(rows, ensure_ascii=False)}")
            else:
                lines.append(f"    chars={pmeta.get('character_count')} words={pmeta.get('word_count')} lines={pmeta.get('line_count')}")
                # PDF-specific enriched metadata
                if pmeta.get('page_count'):
                    lines.append(f"    pages={pmeta.get('page_count')} structure={pmeta.get('content_structure', '?')}")
                    lines.append(f"    has_images={pmeta.get('has_images', False)} total_images={pmeta.get('total_images', 0)}")
                    lines.append(f"    has_tables={pmeta.get('has_tables', False)} text_ratio={pmeta.get('text_extraction_ratio', '?')}")
                q = p.get("quality_checks", {})
                lines.append(f"    garbled={q.get('garbled_ratio', 0):.2f} boilerplate={q.get('boilerplate_ratio', 0):.2f}")
                lines.append(f"    HEAD_SAMPLE: {p.get('samples', {}).get('head', '')[:200]}")
            lines.append(f"    SEMANTIC: {entry.get('semantic_summary', '')[:200]}")
        return "\n".join(lines)

    # ── Single raw profiler output ────────────────────────────────────────────
    kind = profile.get("file_kind", "unknown")
    pmeta = profile.get("metadata", {})
    lines.append(f"FILE_KIND: {kind}")
    if kind == "csv":
        lines.append(f"ROWS: {pmeta.get('row_count')} | COLS: {pmeta.get('column_count')}")
        lines.append(f"COLUMNS: {[c['name'] for c in profile.get('columns', [])]}")
        lines.append(f"POSSIBLE_TARGETS: {profile.get('quality_checks', {}).get('possible_target_candidates', [])}")
        lines.append(f"HIGH_NULL: {profile.get('quality_checks', {}).get('high_null_columns', [])}")
        lines.append(f"RISK_FLAGS: {profile.get('risk_flags', [])}")
        rows = profile.get("samples", {}).get("rows", [])[:3]
        lines.append(f"SAMPLE_ROWS: {json.dumps(rows, ensure_ascii=False)}")
    else:
        lines.append(f"WORDS: {pmeta.get('word_count')} | LINES: {pmeta.get('line_count')}")
        lines.append(f"HEAD: {profile.get('samples', {}).get('head', '')[:300]}")
    return "\n".join(lines)


class OrchestratorAgent:
    """Analyzes user prompt + dataset profile to evaluate fine-tuning feasibility."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.settings = get_settings()
        self.llm_client = llm_client or LLMClient(settings=self.settings)
        self.model = self.settings.mistral_model

    def _build_prompt(self, user_prompt: str, profile_summary: str) -> list[dict[str, str]]:
        system = """Tu es un Expert ML Senior chargé d'évaluer la faisabilité d'un fine-tuning de SLM.

## TON RÔLE
Analyser le prompt utilisateur ET les données profilées pour déterminer:
1. Ce que l'utilisateur veut vraiment faire (tâche, domaine, colonnes cibles)
2. Si les données permettent de réaliser cette tâche
3. Quelles sont les limites ou blocages

## RÈGLES DE DÉCISION STRICTES

### status = "go" UNIQUEMENT si TOUS ces critères sont remplis:
- Le prompt est suffisamment précis (tâche claire, pas juste "je veux classifier")
- Les données contiennent des colonnes pertinentes pour la tâche
- Assez de données (>100 lignes pour CSV, >500 mots pour texte)
- Qualité acceptable (pas trop de nulls, pas de données corrompues)
- La tâche est réalisable avec un SLM fine-tuné

### status = "warning" si:
- Prompt vague mais interprétable (ex: "classifier les données" sans préciser quelle colonne)
- Dataset petit (50-100 lignes) ou qualité moyenne
- Tâche possible mais avec risques (déséquilibre classes, beaucoup de nulls)
- Incertitude sur la colonne cible

### status = "blocked" si:
- Prompt incompréhensible ou contradictoire avec les données
- Données insuffisantes (<50 lignes, <100 mots)
- Aucune colonne pertinente pour la tâche demandée
- Qualité trop mauvaise (>40% nulls, données corrompues)
- La tâche est impossible avec les données fournies

### status = "redirect" si:
- Tâche possible mais avec une approche différente (ex: veut faire du NLP sur des données tabulaires)
- Meilleure alternative existe

## ANALYSE DU PROMPT
- Si le prompt est vague (ex: "je veux classifier les données"), task_confidence <= 0.5 et status = "warning"
- Identifie la langue, la tâche précise, le domaine
- Vérifie si les colonnes du dataset correspondent à la tâche
- Mentionne explicitement quelle colonne serait la cible (label) et pourquoi

## FORMAT DE SORTIE — JSON STRICT, RIEN D'AUTRE:
{
  "user_intent": {
    "raw_prompt": "<prompt original>",
    "detected_language": "<fr|en|ar|...>",
    "detected_task": "<classification|regression|ner|text-generation|summarization|...>",
    "domain": "<domaine métier précis>",
    "task_confidence": <0.0-1.0>,
    "short_description": "<description précise de ce que l'utilisateur veut>"
  },
  "dataset_summary": {
    "modality": "<tabular|text|mixed>",
    "total_files": <int>,
    "total_rows": <int ou null>,
    "total_size_bytes": <int>,
    "quality_score": <0.0-1.0>,
    "detected_language_in_data": "<langue des données>",
    "avg_text_length": <int ou null>,
    "num_classes": <int ou null>,
    "has_label_column": <true|false>,
    "label_column_name": "<nom colonne ou null>"
  },
  "constraints": {
    "execution_env": "local",
    "max_model_params": "7B",
    "gpu_vram_gb": 4,
    "quantization_required": true,
    "preferred_finetuning_method": "lora"
  },
  "routing": {
    "next_agents": ["data_prep"],
    "priority_agent": "data_prep",
    "warnings": ["<avertissements concrets basés sur les données>"]
  },
  "feasibility": {
    "status": "<go|warning|blocked|redirect>",
    "blocking_reasons": ["<raison précise et concrète basée sur les données>"],
    "warnings": ["<avertissement précis>"],
    "alternative_task": "<suggestion alternative ou null>",
    "user_message": "<message clair à l'utilisateur expliquant la décision>"
  }
}"""

        user_msg = f"""PROMPT UTILISATEUR: "{user_prompt}"

PROFIL DES DONNÉES:
{profile_summary}

Analyse ce prompt par rapport à ces données et produis le JSON de faisabilité."""

        return [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_msg},
        ]

    def _apply_feasibility_rules(
        self, output: OrchestratorOutput, profile_data: dict, user_prompt: str = "",
    ) -> OrchestratorOutput:
        """Apply deterministic feasibility rules — task-aware, can only escalate."""
        """Apply deterministic feasibility rules — can only escalate, never downgrade."""
        prompt_override = check_prompt_vagueness(user_prompt)
        data_override   = evaluate_feasibility(profile_data)

        # Merge both overrides
        override = merge_overrides([prompt_override, data_override])
        if override.status is None:
            return output

        current = output.feasibility
        final_status = escalate_status(current.status, override.status)

        new_blocking = list(dict.fromkeys(current.blocking_reasons + override.blocking_reasons))
        new_warnings = list(dict.fromkeys(current.warnings + override.warnings))

        if final_status == current.status and not override.blocking_reasons:
            user_message = current.user_message
        else:
            reasons = override.blocking_reasons or override.warnings
            user_message = f"[Vérification automatique] {'; '.join(reasons)}"

        return output.model_copy(update={
            "feasibility": FeasibilityReport(
                status=final_status,
                blocking_reasons=new_blocking,
                warnings=new_warnings,
                alternative_task=current.alternative_task,
                user_message=user_message,
            )
        })

    def run(
        self,
        input_data: OrchestratorInput,
        profiling_output: dict | None = None,
    ) -> OrchestratorOutput:
        try:
            # If profiling_output is provided (from Profiling Agent), use it directly
            # Otherwise load from file path
            if profiling_output:
                profile_content = profiling_output.get("profile_artifact", {})
                job_id = profiling_output.get("job_id", "unknown_job")
            else:
                if not input_data.profile_json_path:
                    raise HTTPException(
                        status_code=400,
                        detail="Either profile_json_path or profiling_output must be provided",
                    )
                profile_path = Path(input_data.profile_json_path)
                if not profile_path.exists():
                    raise HTTPException(status_code=404, detail="Profile not found")

                profile_content = json.loads(profile_path.read_text(encoding="utf-8"))
                job_id = profile_path.parent.name if profile_path.parent.name != "." else "unknown_job"

            # Build compact summary instead of dumping full raw JSON
            profile_summary_text = _build_profile_summary(profile_content)

            messages = self._build_prompt(input_data.user_prompt, profile_summary_text)
            response_text = self.llm_client.generate_from_messages(messages, model=self.model)

            # Robust JSON extraction
            json_match = re.search(r"\{[\s\S]*\}", response_text)
            if not json_match:
                raise ValueError("No JSON object found in LLM response")

            parsed_json = json.loads(json_match.group(0))
            parsed_json["job_id"]    = job_id
            parsed_json["timestamp"] = datetime.now(UTC).isoformat()

            output = OrchestratorOutput(**parsed_json)

            # Deterministic gate on top of LLM decision
            output = self._apply_feasibility_rules(output, profile_content, input_data.user_prompt)

            out_path = Path(self.settings.artifacts_dir) / "orchestrator_output.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")

            logger.info(
                "orchestrator_completed job_id=%s task=%s feasibility=%s confidence=%.2f",
                job_id,
                output.user_intent.detected_task,
                output.feasibility.status,
                output.user_intent.task_confidence,
            )
            return output

        except HTTPException:
            raise
        except Exception as e:
            logger.error("orchestrator_failed error=%s", str(e))
            raise HTTPException(status_code=500, detail=f"Orchestrator error: {str(e)}")
