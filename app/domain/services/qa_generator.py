"""Q&A pair generation and dataset cleaning service."""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any

from app.domain.services.llm_client import LLMClient
from app.schemas.artifacts import CleanedDataMetadata, QAPair

logger = logging.getLogger(__name__)


class QAGeneratorService:
    """Generates Q&A pairs from cleaned tabular/text data."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def _clean_csv_data(self, profile: dict[str, Any]) -> tuple[list[dict], CleanedDataMetadata]:
        """Clean CSV data: remove nulls, duplicates, handle formatting."""
        samples = profile.get("samples", {}).get("rows", [])
        columns = profile.get("columns", [])
        original_count = profile.get("metadata", {}).get("row_count", len(samples))

        cleaned_rows = []
        removal_counts: dict[str, int] = {}
        null_filled_count = 0
        duplicate_removed = 0

        seen_rows = set()

        for row in samples:
            # Check for duplicates
            row_tuple = tuple(sorted(row.items()))
            if row_tuple in seen_rows:
                duplicate_removed += 1
                removal_counts["duplicate"] = removal_counts.get("duplicate", 0) + 1
                continue
            seen_rows.add(row_tuple)

            # Fill null/missing values
            cleaned_row = {}
            has_critical_null = False
            for col in columns:
                col_name = col.get("name", "")
                value = row.get(col_name)

                if value is None or value == "" or str(value).lower() in ("nan", "null", "none"):
                    # Skip rows with too many nulls or null in critical columns
                    if col.get("dtype") in ("object", "str") and col.get("percent_null", 0) > 50:
                        has_critical_null = True
                        break
                    # Fill with placeholder
                    cleaned_row[col_name] = f"[UNKNOWN_{col_name}]"
                    null_filled_count += 1
                else:
                    cleaned_row[col_name] = value

            if not has_critical_null and cleaned_row:
                cleaned_rows.append(cleaned_row)
            else:
                removal_counts["high_null_ratio"] = removal_counts.get("high_null_ratio", 0) + 1

        cleaned_count = len(cleaned_rows)
        rows_removed = original_count - cleaned_count
        quality_improvement = max(0.0, min(1.0, cleaned_count / max(1, original_count)))

        metadata = CleanedDataMetadata(
            original_row_count=original_count,
            cleaned_row_count=cleaned_count,
            rows_removed=rows_removed,
            removal_reason_counts=removal_counts,
            null_values_filled=null_filled_count,
            duplicates_removed=duplicate_removed,
            quality_improvement_score=quality_improvement,
        )

        return cleaned_rows, metadata

    def _generate_qa_from_csv(
        self,
        filename: str,
        cleaned_rows: list[dict],
        profile: dict[str, Any],
        target_column: str | None = None,
    ) -> list[QAPair]:
        """Generate Q&A pairs from cleaned CSV data using LLM."""
        if not cleaned_rows:
            return []

        # Sample up to 10 rows
        sample_rows = cleaned_rows[:10]
        columns = profile.get("columns", [])
        col_names = [c.get("name", "") for c in columns]

        # Identify likely target if not specified
        if not target_column:
            possible_targets = profile.get("quality_checks", {}).get("possible_target_candidates", [])
            target_column = possible_targets[0] if possible_targets else col_names[0]

        prompt = f"""Vous êtes un expert en génération de questions-réponses pour l'entraînement de modèles ML.

Basé sur cet ensemble de données (fichier: {filename}):
- Colonnes: {col_names}
- Colonne cible probable: {target_column}
- Exemples de données:
{json.dumps(sample_rows[:3], ensure_ascii=False, indent=2)}

Générez 5-10 paires question-réponse pertinentes pour fine-tuner un modèle.
Les questions doivent tester la compréhension des données et la prédiction de la colonne cible.

Format STRICT (JSON array uniquement):
[
  {{"question": "...", "answer": "..."}},
  {{"question": "...", "answer": "..."}}
]

Aucun autre texte."""

        try:
            qa_json_text = self.llm_client.generate_response(prompt)

            # Extract JSON
            import re
            json_match = re.search(r"\[[\s\S]*\]", qa_json_text)
            if not json_match:
                logger.warning("No JSON array in QA response for %s", filename)
                return []

            qa_list = json.loads(json_match.group(0))
            qa_pairs = []
            for item in qa_list:
                if "question" in item and "answer" in item:
                    qa_pairs.append(
                        QAPair(
                            question=item["question"],
                            answer=item["answer"],
                            source_file=filename,
                            confidence=0.85,
                        )
                    )
            return qa_pairs
        except Exception as e:
            logger.error("QA generation failed for %s: %s", filename, str(e))
            return []

    def _generate_qa_from_text(
        self,
        filename: str,
        text_content: str,
    ) -> list[QAPair]:
        """Generate Q&A pairs from text files."""
        if not text_content or len(text_content) < 100:
            return []

        # Sample first 2000 chars
        sample_text = text_content[:2000]

        prompt = f"""Vous êtes un expert en génération de questions-réponses pour l'entraînement de modèles.

Basé sur ce texte (fichier: {filename}):
---
{sample_text}
---

Générez 5-8 paires question-réponse pertinentes qui testent la compréhension du texte.
Les réponses doivent être des citations ou paraphrases directs du texte.

Format STRICT (JSON array uniquement):
[
  {{"question": "...", "answer": "..."}},
  {{"question": "...", "answer": "..."}}
]

Aucun autre texte."""

        try:
            qa_json_text = self.llm_client.generate_response(prompt)

            import re
            json_match = re.search(r"\[[\s\S]*\]", qa_json_text)
            if not json_match:
                logger.warning("No JSON array in QA response for %s", filename)
                return []

            qa_list = json.loads(json_match.group(0))
            qa_pairs = []
            for item in qa_list:
                if "question" in item and "answer" in item:
                    qa_pairs.append(
                        QAPair(
                            question=item["question"],
                            answer=item["answer"],
                            source_file=filename,
                            confidence=0.80,
                        )
                    )
            return qa_pairs
        except Exception as e:
            logger.error("QA generation failed for text %s: %s", filename, str(e))
            return []

    def generate_qa_dataset(
        self,
        file_profiles: list[dict[str, Any]],
        profile_artifact: dict[str, Any],
    ) -> tuple[list[QAPair], CleanedDataMetadata]:
        """
        Main entry point: clean data and generate Q&A pairs.

        Returns:
            (qa_pairs, cleaned_metadata)
        """
        all_qa_pairs: list[QAPair] = []
        all_metadata_list: list[CleanedDataMetadata] = []

        for file_profile in file_profiles:
            metadata = file_profile.get("metadata", {})
            filename = metadata.get("filename", "unknown")
            file_kind = metadata.get("file_kind", "unknown")
            profile = file_profile.get("profile", {})

            if file_kind == "csv":
                # Clean CSV and generate Q&A
                cleaned_rows, clean_meta = self._clean_csv_data(profile)
                all_metadata_list.append(clean_meta)

                qa_pairs = self._generate_qa_from_csv(filename, cleaned_rows, profile)
                all_qa_pairs.extend(qa_pairs)

            elif file_kind in ("txt", "pdf"):
                # For text files, generate Q&A directly from samples
                sample_head = profile.get("samples", {}).get("head", "")
                qa_pairs = self._generate_qa_from_text(filename, sample_head)
                all_qa_pairs.extend(qa_pairs)

            logger.info(
                "qa_generation_completed file=%s kind=%s qa_count=%d",
                filename, file_kind, len(qa_pairs),
            )

        # Aggregate metadata
        if all_metadata_list:
            total_original = sum(m.original_row_count for m in all_metadata_list)
            total_cleaned = sum(m.cleaned_row_count for m in all_metadata_list)
            total_removed = sum(m.rows_removed for m in all_metadata_list)
            total_null_filled = sum(m.null_values_filled for m in all_metadata_list)
            total_duplicates = sum(m.duplicates_removed for m in all_metadata_list)

            aggregated_meta = CleanedDataMetadata(
                original_row_count=total_original,
                cleaned_row_count=total_cleaned,
                rows_removed=total_removed,
                null_values_filled=total_null_filled,
                duplicates_removed=total_duplicates,
                quality_improvement_score=(
                    total_cleaned / max(1, total_original) if total_original > 0 else 1.0
                ),
            )
        else:
            aggregated_meta = CleanedDataMetadata(
                original_row_count=0,
                cleaned_row_count=0,
                rows_removed=0,
            )

        return all_qa_pairs, aggregated_meta
