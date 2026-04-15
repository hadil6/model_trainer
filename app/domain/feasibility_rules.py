"""Deterministic feasibility rules that run on profile data.

Design principle:
- Rules can only *escalate* severity (GO → WARNING → BLOCKED), never downgrade.
- Rules enforce hard physical impossibilities only.
  Everything context-dependent (task difficulty, class balance, etc.) is left
  to the LLM which reasons about task + data together.
- Thresholds are documented with the rationale so they can be adjusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas.orchestrator_schemas import FeasibilityStatus

_SEVERITY = {
    FeasibilityStatus.GO: 0,
    FeasibilityStatus.WARNING: 1,
    FeasibilityStatus.REDIRECT: 2,
    FeasibilityStatus.BLOCKED: 3,
}


@dataclass
class FeasibilityOverride:
    status: FeasibilityStatus | None = None
    blocking_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ── Individual rules ──────────────────────────────────────────────────────────

def _check_empty_dataset(profile: dict) -> FeasibilityOverride:
    override = FeasibilityOverride()
    file_kind = profile.get("file_kind", "")

    if file_kind == "csv":
        if profile.get("metadata", {}).get("row_count", 0) == 0:
            override.status = FeasibilityStatus.BLOCKED
            override.blocking_reasons.append("Dataset is empty (0 rows)")
    elif file_kind in ("txt", "pdf"):
        if profile.get("metadata", {}).get("word_count", 0) == 0:
            override.status = FeasibilityStatus.BLOCKED
            override.blocking_reasons.append("Document is empty (0 words)")

    return override


def _check_row_count(profile: dict) -> FeasibilityOverride:
    """Block datasets that are too small to produce any training signal.

    Threshold: ≤50 rows.
    Rationale: fine-tuning needs at minimum a few dozen distinct examples to
    update weights meaningfully. Below 50 rows even the smallest LoRA adapter
    will overfit immediately and produce a useless model.
    (The LLM applies softer thresholds of 100-500 for specific tasks.)
    """
    override = FeasibilityOverride()
    if profile.get("file_kind") != "csv":
        return override

    row_count = profile.get("metadata", {}).get("row_count")
    if row_count is None:
        return override

    if row_count <= 50:
        override.status = FeasibilityStatus.BLOCKED
        override.blocking_reasons.append(
            f"Dataset has only {row_count} rows — minimum 51 required for any fine-tuning"
        )

    return override


def _check_null_ratio(profile: dict) -> FeasibilityOverride:
    """Block when the majority of columns are >50% null (data physically unusable).

    Threshold: more than half of all columns must exceed 50% null values.
    Rationale: if most columns are half-empty the dataset cannot represent the
    target distribution — any model trained on it will learn to predict missing.
    """
    override = FeasibilityOverride()
    if profile.get("file_kind") != "csv":
        return override

    columns = profile.get("columns", [])
    if not columns:
        return override

    mostly_null = [c for c in columns if (c.get("null_ratio") or 0) > 0.5]
    if len(mostly_null) > len(columns) / 2:
        override.status = FeasibilityStatus.BLOCKED
        override.blocking_reasons.append(
            f"{len(mostly_null)}/{len(columns)} columns are >50% null — data is unusable"
        )

    return override


def _check_high_duplicate_ratio(profile: dict) -> FeasibilityOverride:
    """Warn/block when a large fraction of rows are duplicates.

    Thresholds:
    - >80% duplicates → BLOCKED: the dataset is essentially a single repeated
      example; training will produce a model that memorises that one example.
    - >50% duplicates → WARNING: heavy redundancy will bias the model.
    """
    override = FeasibilityOverride()
    if profile.get("file_kind") != "csv":
        return override

    dup_ratio = profile.get("quality_checks", {}).get("duplicate_row_ratio", 0.0)

    if dup_ratio > 0.80:
        override.status = FeasibilityStatus.BLOCKED
        override.blocking_reasons.append(
            f"{dup_ratio:.0%} of rows are duplicates — model will memorise a single example"
        )
    elif dup_ratio > 0.50:
        override.status = FeasibilityStatus.WARNING
        override.warnings.append(
            f"{dup_ratio:.0%} of rows are duplicates — training distribution will be heavily biased"
        )

    return override


def _check_near_constant_columns(profile: dict) -> FeasibilityOverride:
    """Warn when most columns carry no variance (near-constant values).

    Threshold: >half of columns are near-constant (unique_ratio ≤1%).
    Rationale: a model can only learn patterns that vary across examples.
    If nearly all columns are constant the model has nothing to learn from.
    """
    override = FeasibilityOverride()
    if profile.get("file_kind") != "csv":
        return override

    near_constant = profile.get("quality_checks", {}).get("near_constant_columns", [])
    columns = profile.get("columns", [])
    if not columns:
        return override

    if len(near_constant) > len(columns) / 2:
        override.status = FeasibilityStatus.WARNING
        override.warnings.append(
            f"{len(near_constant)}/{len(columns)} columns have near-zero variance — "
            "the model has very little signal to learn from"
        )

    return override


def _check_text_quality(profile: dict) -> FeasibilityOverride:
    """Block/warn on text files with high garbled or boilerplate content.

    Thresholds:
    - garbled >30%  → BLOCKED : majority non-printable chars, text is unreadable
    - garbled >20%  → WARNING : significant noise will degrade model quality
    - boilerplate >50% → WARNING : model will learn to repeat boilerplate
    """
    override = FeasibilityOverride()
    if profile.get("file_kind") not in ("txt", "pdf"):
        return override

    quality = profile.get("quality_checks", {})
    garbled = quality.get("garbled_ratio", 0)
    boilerplate = quality.get("boilerplate_ratio", 0)

    if garbled > 0.3:
        override.status = FeasibilityStatus.BLOCKED
        override.blocking_reasons.append(
            f"Text is predominantly garbled ({garbled:.0%} non-printable characters)"
        )
    elif garbled > 0.2:
        override.status = FeasibilityStatus.WARNING
        override.warnings.append(f"Significant garbled content ({garbled:.0%})")

    if boilerplate > 0.5:
        if override.status is None:
            override.status = FeasibilityStatus.WARNING
        override.warnings.append(
            f"High boilerplate ratio ({boilerplate:.0%} repeated lines) — "
            "model may learn to repeat structural noise"
        )

    return override


def _check_low_training_suitability(profile: dict) -> FeasibilityOverride:
    """Warn when the training readiness score computed by the profiler is low.

    The `training_readiness.training_suitability` field is set by
    `compute_training_readiness()` in text_utils.py and reflects sentence
    diversity, lexical richness, and coherence.
    """
    override = FeasibilityOverride()
    if profile.get("file_kind") not in ("txt", "pdf"):
        return override

    suitability = (
        profile.get("quality_checks", {})
               .get("training_readiness", {})
               .get("training_suitability", 1.0)
    )

    if suitability < 0.3:
        override.status = FeasibilityStatus.WARNING
        override.warnings.append(
            f"Low training suitability score ({suitability:.2f}) — "
            "text has poor lexical diversity or fragmented sentences"
        )

    return override


def _check_risk_flags(profile: dict) -> FeasibilityOverride:
    override = FeasibilityOverride()
    critical_flags = {"empty_dataset", "high_garbled_text"}
    found = set(profile.get("risk_flags", [])) & critical_flags

    if found:
        override.status = FeasibilityStatus.WARNING
        for flag in sorted(found):
            override.warnings.append(f"Risk flag: {flag}")

    return override


# ── Prompt vagueness check ────────────────────────────────────────────────────

def check_prompt_vagueness(user_prompt: str) -> FeasibilityOverride:
    """Block only physically empty or near-empty prompts (≤2 words).

    Vague but interpretable prompts ("classifier les données") are left to
    the LLM to evaluate — it reasons about task + data together.
    """
    override = FeasibilityOverride()
    if len(user_prompt.strip().split()) <= 2:
        override.status = FeasibilityStatus.BLOCKED
        override.blocking_reasons.append(
            "Prompt is too short — please describe what you want to do with your data"
        )
    return override


# ── Rule registry ─────────────────────────────────────────────────────────────

_ALL_RULES = [
    _check_empty_dataset,
    _check_row_count,
    _check_null_ratio,
    _check_high_duplicate_ratio,
    _check_near_constant_columns,
    _check_text_quality,
    _check_low_training_suitability,
    _check_risk_flags,
]


# ── Aggregation helpers ───────────────────────────────────────────────────────

def merge_overrides(overrides: list[FeasibilityOverride]) -> FeasibilityOverride:
    merged = FeasibilityOverride()
    for ov in overrides:
        if ov.status is not None:
            if merged.status is None or _SEVERITY[ov.status] > _SEVERITY[merged.status]:
                merged.status = ov.status
        merged.blocking_reasons.extend(ov.blocking_reasons)
        merged.warnings.extend(ov.warnings)
    return merged


def evaluate_feasibility(profile_data: dict) -> FeasibilityOverride:
    """Run all rules on profile data and return the aggregated override.

    Handles both single-file profiler output (has "file_kind") and
    full profiling artifacts (has "per_file" list).
    """
    profiles: list[dict] = []

    if "file_kind" in profile_data:
        profiles.append(profile_data)
    elif "per_file" in profile_data:
        for entry in profile_data["per_file"]:
            p = entry.get("profile", {})
            if p:
                profiles.append(p)
    else:
        return FeasibilityOverride()

    all_overrides: list[FeasibilityOverride] = []
    for profile in profiles:
        for rule in _ALL_RULES:
            all_overrides.append(rule(profile))

    return merge_overrides(all_overrides)


def escalate_status(
    current: FeasibilityStatus, override: FeasibilityStatus,
) -> FeasibilityStatus:
    """Return the more severe of two statuses."""
    return override if _SEVERITY[override] > _SEVERITY[current] else current
