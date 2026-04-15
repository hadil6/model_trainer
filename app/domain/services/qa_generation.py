"""
Q&A Generation — tone-aware + task-aware output formatting.

Two responsibilities:
  1. _generate_qa_for_text_chunk()  — generates raw Q&A pairs with tone control
  2. DatasetFormatter               — converts raw pairs into the exact format
                                      required by the fine-tuning framework,
                                      based on the task type selected by the user.

Supported output formats per task
───────────────────────────────────────────────────────────────────────────────
Task                    Format          Framework
─────────────────────── ─────────────── ──────────────────────────────────────
question-answering      Alpaca          Unsloth / LLaMA-Factory / TRL SFT
conversational-qa       ShareGPT        Unsloth / LLaMA-Factory
classification          Alpaca labels   LLaMA-Factory / TRL
summarization           Alpaca          Unsloth / TRL
instruction-following   Alpaca          Unsloth / LLaMA-Factory
───────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.schemas.artifacts import QAPair

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

TONE_INSTRUCTIONS: dict[str, str] = {
    "academic": (
        "Réponses formelles et structurées. Utilisez le vocabulaire technique exact du texte. "
        "Citez les concepts par leur nom précis. Évitez toute familiarité. "
        "Longueur : 80-150 mots par réponse."
    ),
    "conversational": (
        "Ton naturel et pédagogique. Utilisez des analogies simples pour expliquer les concepts. "
        "Phrases courtes. Si possible, donnez un exemple concret tiré du texte. "
        "Le lecteur est un développeur curieux, pas un expert. "
        "Longueur : 80-150 mots par réponse."
    ),
    "technical": (
        "Précision maximale. Termes exacts uniquement. Structurez la réponse en points "
        "numérotés si plusieurs éléments sont impliqués. Mentionnez les valeurs chiffrées "
        "et les noms de composants tels qu'ils apparaissent dans le texte. "
        "Longueur : 80-150 mots par réponse."
    ),
    "simplified": (
        "Vocabulaire accessible au grand public. Évitez tout jargon technique sans l'expliquer. "
        "Utilisez des métaphores de la vie courante. Une idée par phrase. "
        "Longueur : 60-100 mots par réponse."
    ),
}

# Formats de sortie par tâche
TASK_FORMATS: dict[str, str] = {
    "question-answering":         "alpaca",
    "conversational-qa":          "sharegpt",
    "classification":             "alpaca_label",
    "text-classification":        "alpaca_label",
    "sentiment-analysis":         "alpaca_label",
    "summarization":              "alpaca",
    "instruction-following":      "alpaca",
    "named-entity-recognition":   "alpaca",
    "translation":                "alpaca",
    "code-generation":            "alpaca",
}

# Volume thresholds (min, good, great) per task
TASK_VOLUME_THRESHOLDS: dict[str, dict[str, int]] = {
    "question-answering":         {"min": 100, "good": 200, "great": 500},
    "conversational-qa":          {"min":  80, "good": 150, "great": 300},
    "classification":             {"min": 200, "good": 500, "great": 1000},
    "text-classification":        {"min": 200, "good": 500, "great": 1000},
    "sentiment-analysis":         {"min": 200, "good": 500, "great": 1000},
    "summarization":              {"min":  50, "good": 100, "great": 200},
    "instruction-following":      {"min": 150, "good": 300, "great": 500},
    "named-entity-recognition":   {"min": 300, "good": 600, "great": 1000},
    "translation":                {"min": 100, "good": 200, "great": 500},
    "code-generation":            {"min": 100, "good": 200, "great": 500},
}
_DEFAULT_THRESHOLDS = {"min": 100, "good": 200, "great": 500}

# Question-type keywords for diversity analysis
_QUESTION_TYPES: dict[str, list[str]] = {
    "definition":  ["what is", "qu'est", "define", "définir", "what are", "quels sont", "what does"],
    "cause_why":   ["why", "pourquoi", "what causes", "quelle est la cause", "raison", "reason"],
    "how_process": ["how", "comment", "describe the process", "étapes", "steps", "procédure"],
    "comparison":  ["compare", "comparer", "difference", "différence", "versus", "vs", "better", "meilleur"],
    "quantity":    ["how many", "combien", "how much", "quel est le nombre", "total", "average", "moyenne"],
    "consequence": ["what happens", "que se passe", "result", "résultat", "impact", "conséquence", "effect"],
    "limitation":  ["limit", "limite", "risk", "risque", "drawback", "inconvénient", "weakness"],
    "prediction":  ["predict", "prédire", "expected", "forecast", "likely", "probable", "estimate"],
}

TONE_DEFAULT = "conversational"
MIN_ANSWER_WORDS = 30       # réponses trop courtes → rejetées
MAX_ANSWER_WORDS = 200      # plafond pour éviter les blocs indigestes


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Q&A generation  (tone-aware)
# ══════════════════════════════════════════════════════════════════════════════

def _generate_qa_for_text_chunk(
    self,
    filename: str,
    chunk: dict[str, Any],
    lang: str = "fr",
    user_context: str = "",
    tone: str = TONE_DEFAULT,
) -> list[QAPair]:
    """
    Generate Q&A pairs for one text/PDF chunk.

    Parameters
    ----------
    filename     : source file name (for logging and source_file field)
    chunk        : dict produced by _chunk_text()
    lang         : output language code ("fr" / "en" / "ar")
    user_context : user's task description, injected into the prompt
    tone         : one of "academic" | "conversational" | "technical" | "simplified"

    Returns
    -------
    list[QAPair] — filtered, grounded pairs ready for dedup + eval
    """
    chunk_text = chunk.get("text", "")
    chunk_id   = chunk.get("chunk_id", 0)

    # ── basic guards ──────────────────────────────────────────────────────────
    if not chunk_text or len(chunk_text) < 100:
        logger.info("text_chunk_skipped file=%s chunk=%d reason=too_short", filename, chunk_id)
        return []

    richness = self._text_richness(chunk)
    if richness < self._MIN_RICHNESS:
        logger.info(
            "text_chunk_skipped file=%s chunk=%d richness=%.2f < %.2f",
            filename, chunk_id, richness, self._MIN_RICHNESS,
        )
        return []

    # ── resolve tone instruction ──────────────────────────────────────────────
    tone_key  = tone if tone in TONE_INSTRUCTIONS else TONE_DEFAULT
    tone_line = TONE_INSTRUCTIONS[tone_key]

    # ── prompt construction ───────────────────────────────────────────────────
    lang_labels = {"fr": "français", "en": "English", "ar": "العربية"}
    lang_label  = lang_labels.get(lang, lang)
    min_qa, max_qa = 5, max(8, int(richness * 20))

    context_line   = f"- Objectif utilisateur : {user_context}" if user_context else ""
    overlap_notice = (
        "Ce segment chevauche le précédent — évitez les doublons avec les paires déjà générées."
        if chunk_id > 0 else "Premier segment."
    )

    prompt = f"""Tu es un expert en génération de paires Q&A pour le fine-tuning de LLM.

LANGUE DE SORTIE OBLIGATOIRE : toutes les questions ET réponses doivent être rédigées en {lang_label}.

TON OBLIGATOIRE :
{tone_line}

CONTEXTE (Fichier : {filename} | Segment #{chunk_id + 1}) :
- Score de richesse : {richness:.2f}
- Nombre de phrases : {chunk.get('sentence_count', '?')}
- {overlap_notice}
{context_line}

TEXTE SOURCE :
---
{chunk_text}
---

INSTRUCTION :
Génère entre {min_qa} et {max_qa} paires Q&A basées EXCLUSIVEMENT sur ce texte.

RÈGLES STRICTES :
1. Chaque question doit citer un fait, nom, valeur, date ou concept PRÉSENT dans ce texte.
2. TYPES OBLIGATOIRES (couvre au moins 4 types distincts) :
   - Définition précise d'un concept du texte
   - Cause / conséquence d'un événement cité
   - Procédure ou étape décrite
   - Comparaison quantitative ou qualitative
   - Limitation ou risque mentionné
   - Inférence à partir des données du texte
3. Chaque réponse doit contenir entre {MIN_ANSWER_WORDS} et {MAX_ANSWER_WORDS} mots.
4. La réponse doit apporter une information NOUVELLE absente de la question.
5. Ne jamais répondre par "oui", "non", "ça dépend" ou une reformulation de la question.
6. "confidence" : 1.0 = citation directe, 0.8 = paraphrase fidèle, 0.6 = synthèse, 0.4 = inférence.

VÉRIFICATION OBLIGATOIRE avant de soumettre — ton tableau doit contenir AU MOINS :
- 1 question "Pourquoi / Quelle est la cause de..."
- 1 question "Comment / Décrivez la procédure..."
- 1 question nécessitant une synthèse de plusieurs phrases
- 1 question critique ("Quelle est la limite / le risque de...")

FORMAT STRICT (tableau JSON uniquement, aucun autre texte) :
[{{"question": "...", "answer": "...", "confidence": 0.0}}]"""

    try:
        raw  = self.llm_client.generate_response(prompt)
        m    = re.search(r"\[[\s\S]*\]", raw)
        if not m:
            logger.warning("text_qa_no_json file=%s chunk=%d", filename, chunk_id)
            return []

        pairs: list[QAPair] = []
        for item in json.loads(m.group(0)):
            if "question" not in item or "answer" not in item:
                continue

            answer_words = len(item["answer"].split())

            # ── hard length filter — enforces tone contract ───────────────────
            if answer_words < MIN_ANSWER_WORDS:
                logger.info(
                    "qa_dropped_short file=%s chunk=%d words=%d < %d",
                    filename, chunk_id, answer_words, MIN_ANSWER_WORDS,
                )
                continue
            if answer_words > MAX_ANSWER_WORDS:
                # Truncate at last sentence boundary rather than hard cut
                sentences = re.split(r'(?<=[.!?])\s+', item["answer"])
                truncated = ""
                for s in sentences:
                    if len((truncated + " " + s).split()) <= MAX_ANSWER_WORDS:
                        truncated = (truncated + " " + s).strip()
                    else:
                        break
                item["answer"] = truncated or item["answer"]

            raw_conf = item.get("confidence")
            confidence = (
                float(raw_conf)
                if isinstance(raw_conf, (int, float)) and 0.0 <= raw_conf <= 1.0
                else round(0.5 + richness * 0.45, 2)
            )
            pairs.append(QAPair(
                question=item["question"],
                answer=item["answer"],
                source_file=(
                    f"{filename} (seg {chunk_id + 1}, "
                    f"richness:{richness:.2f}, tone:{tone_key})"
                ),
                confidence=confidence,
            ))

        # ── quality filters (vague + paraphrase) ─────────────────────────────
        pairs = self._filter_qa_pairs(pairs, f"{filename}:chunk{chunk_id}")

        # ── grounding check — drop hallucinated answers ───────────────────────
        pairs = self._verify_grounding(pairs, chunk_text, f"{filename}:chunk{chunk_id}")

        logger.info(
            "text_qa file=%s chunk=%d pairs=%d richness=%.2f tone=%s",
            filename, chunk_id, len(pairs), richness, tone_key,
        )
        return pairs

    except Exception as exc:
        logger.error("text_qa_failed file=%s chunk=%d error=%s", filename, chunk_id, exc)
        return []


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Dataset formatter  (task-aware output format)
# ══════════════════════════════════════════════════════════════════════════════

class DatasetFormatter:
    """
    Converts raw QAPair list into the exact JSON format expected by the
    fine-tuning framework, based on task type.

    Usage
    -----
        formatter = DatasetFormatter(task="question-answering", lang="fr")
        dataset   = formatter.format(qa_pairs)
        formatter.save(dataset, "/path/to/output/dataset.json")

    Output format per task
    ----------------------
    "question-answering"    → Alpaca  (instruction / input / output)
    "conversational-qa"     → ShareGPT (conversations list with roles)
    "classification"        → Alpaca with label in output
    "summarization"         → Alpaca  (instruction / input / output)
    "instruction-following" → Alpaca  (instruction / input / output)
    """

    # System prompts injected per task — teach the model its role
    _SYSTEM_PROMPTS: dict[str, dict[str, str]] = {
        "question-answering": {
            "fr": "Tu es un assistant expert. Réponds aux questions de manière précise et complète en te basant sur tes connaissances.",
            "en": "You are an expert assistant. Answer questions accurately and completely based on your knowledge.",
        },
        "conversational-qa": {
            "fr": "Tu es un assistant conversationnel. Réponds de façon naturelle et pédagogique.",
            "en": "You are a conversational assistant. Answer naturally and pedagogically.",
        },
        "classification": {
            "fr": "Tu es un classificateur. Analyse le texte et retourne uniquement l'étiquette correspondante.",
            "en": "You are a classifier. Analyze the text and return only the corresponding label.",
        },
        "summarization": {
            "fr": "Tu es un assistant de synthèse. Résume le texte fourni de façon concise et fidèle.",
            "en": "You are a summarization assistant. Summarize the provided text concisely and accurately.",
        },
        "instruction-following": {
            "fr": "Tu es un assistant utile. Suis les instructions avec précision.",
            "en": "You are a helpful assistant. Follow instructions precisely.",
        },
    }

    def __init__(self, task: str = "question-answering", lang: str = "fr") -> None:
        self.task          = task
        self.lang          = lang
        self.output_format = TASK_FORMATS.get(task, "alpaca")
        self.system_prompt = (
            self._SYSTEM_PROMPTS
            .get(task, self._SYSTEM_PROMPTS["question-answering"])
            .get(lang, self._SYSTEM_PROMPTS["question-answering"]["en"])
        )

    # ── public API ────────────────────────────────────────────────────────────

    def format(self, pairs: list[QAPair]) -> list[dict[str, Any]]:
        """Convert QAPairs to the target format. Returns a list of records."""
        if self.output_format == "alpaca":
            return [self._to_alpaca(p) for p in pairs]
        if self.output_format == "alpaca_label":
            return [self._to_alpaca_label(p) for p in pairs]
        if self.output_format == "sharegpt":
            return self._to_sharegpt(pairs)
        raise ValueError(f"Unknown format: {self.output_format}")

    def save(self, dataset: list[dict], path: str) -> None:
        """Write dataset to a JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        logger.info("dataset_saved path=%s records=%d format=%s", path, len(dataset), self.output_format)

    def stats(self, dataset: list[dict]) -> dict[str, Any]:
        """Return statistics + sufficiency report about the formatted dataset."""
        if self.output_format == "alpaca":
            outputs      = [r.get("output", "")      for r in dataset]
            instructions = [r.get("instruction", "") for r in dataset]
        elif self.output_format == "sharegpt":
            outputs = [
                turn["value"]
                for r in dataset
                for turn in r.get("conversations", [])
                if turn.get("from") == "gpt"
            ]
            instructions = [
                turn["value"]
                for r in dataset
                for turn in r.get("conversations", [])
                if turn.get("from") == "human"
            ]
        else:
            outputs      = [r.get("output", "")      for r in dataset]
            instructions = [r.get("instruction", "") for r in dataset]

        word_counts = [len(o.split()) for o in outputs if o]
        n = len(dataset)

        # ── Volume check ──────────────────────────────────────────────────────
        thresholds = TASK_VOLUME_THRESHOLDS.get(self.task, _DEFAULT_THRESHOLDS)
        vol_min, vol_good, vol_great = thresholds["min"], thresholds["good"], thresholds["great"]
        if n >= vol_great:
            volume_verdict = "excellent"
        elif n >= vol_good:
            volume_verdict = "good"
        elif n >= vol_min:
            volume_verdict = "marginal"
        else:
            volume_verdict = "insufficient"

        # ── Question-type diversity ───────────────────────────────────────────
        type_counts: dict[str, int] = {t: 0 for t in _QUESTION_TYPES}
        for q in instructions:
            q_lower = q.lower()
            for qtype, keywords in _QUESTION_TYPES.items():
                if any(kw in q_lower for kw in keywords):
                    type_counts[qtype] += 1
                    break  # count each question once

        covered_types = sum(1 for c in type_counts.values() if c > 0)
        diversity_score = round(covered_types / len(_QUESTION_TYPES), 2)

        # ── Answer quality distribution ───────────────────────────────────────
        short_answers  = sum(1 for wc in word_counts if wc < 20)
        medium_answers = sum(1 for wc in word_counts if 20 <= wc < 60)
        long_answers   = sum(1 for wc in word_counts if wc >= 60)

        # ── Source file coverage ──────────────────────────────────────────────
        # (only available when dataset records carry a source tag — best-effort)
        source_files: set[str] = set()
        for r in dataset:
            src = r.get("_source_file", "")
            if src:
                source_files.add(re.sub(r"\s*\(.*\)", "", src).strip())

        # ── Overall sufficiency score (0.0–1.0) ───────────────────────────────
        vol_score = min(1.0, n / max(1, vol_good))   # 1.0 when ≥ "good" threshold
        suf_score = round(vol_score * 0.55 + diversity_score * 0.30 + min(1.0, (n - short_answers) / max(1, n)) * 0.15, 2)

        # ── Verdict + recommendations ─────────────────────────────────────────
        recommendations: list[str] = []
        if volume_verdict == "insufficient":
            recommendations.append(
                f"Volume too low ({n} pairs, minimum {vol_min} for {self.task}). "
                f"Upload more data or reduce chunk_size_chars to generate more pairs."
            )
        elif volume_verdict == "marginal":
            recommendations.append(
                f"Marginal volume ({n} pairs). {vol_good} pairs recommended for {self.task}."
            )
        if diversity_score < 0.5:
            missing = [t for t, c in type_counts.items() if c == 0]
            recommendations.append(
                f"Low question diversity ({covered_types}/{len(_QUESTION_TYPES)} types covered). "
                f"Missing: {', '.join(missing[:4])}."
            )
        if short_answers > n * 0.20:
            recommendations.append(
                f"{short_answers} answers are very short (<20 words). "
                "Consider increasing MIN_ANSWER_WORDS or using a richer data source."
            )

        return {
            "total_records":    n,
            "format":           self.output_format,
            "task":             self.task,
            "avg_output_words": round(sum(word_counts) / max(1, len(word_counts)), 1),
            "min_output_words": min(word_counts, default=0),
            "max_output_words": max(word_counts, default=0),
            # ── sufficiency report ────────────────────────────────────────────
            "sufficiency": {
                "score":          suf_score,
                "verdict":        volume_verdict,   # insufficient | marginal | good | excellent
                "volume": {
                    "count":      n,
                    "threshold_min":   vol_min,
                    "threshold_good":  vol_good,
                    "threshold_great": vol_great,
                },
                "diversity": {
                    "score":          diversity_score,
                    "covered_types":  covered_types,
                    "total_types":    len(_QUESTION_TYPES),
                    "type_counts":    type_counts,
                },
                "answer_quality": {
                    "short_pct":  round(short_answers  / max(1, n), 3),
                    "medium_pct": round(medium_answers / max(1, n), 3),
                    "long_pct":   round(long_answers   / max(1, n), 3),
                },
                "source_files_covered": sorted(source_files) or None,
                "recommendations":      recommendations,
                "ready_for_training":   volume_verdict in ("good", "excellent") and suf_score >= 0.55,
            },
            # legacy flat fields (kept for backward compat)
            "ready_for_training": volume_verdict in ("good", "excellent"),
            "warning": recommendations[0] if recommendations else None,
        }

    # ── format converters ─────────────────────────────────────────────────────

    def _to_alpaca(self, pair: QAPair) -> dict[str, Any]:
        """
        Alpaca format — used by Unsloth, LLaMA-Factory, TRL SFT trainer.

        {
          "instruction": "Question posée à l'agent",
          "input": "",
          "output": "Réponse attendue du modèle",
          "system": "Tu es un assistant expert..."   ← optionnel mais recommandé
        }
        """
        return {
            "instruction": pair.question,
            "input":       "",
            "output":      pair.answer,
            "system":      self.system_prompt,
        }

    def _to_alpaca_label(self, pair: QAPair) -> dict[str, Any]:
        """
        Alpaca format for classification — output is a short label extracted
        from the answer (first meaningful word/phrase).

        {
          "instruction": "Classifie ce texte : ...",
          "input": "<text to classify>",
          "output": "label",
          "system": "Tu es un classificateur..."
        }

        NOTE: For classification, the QA generator should produce pairs where:
          question = the text to classify (or a description of it)
          answer   = the label + justification
        The label is extracted as the first sentence of the answer.
        """
        # Extract label = first sentence of answer
        first_sentence = re.split(r'[.!?\n]', pair.answer.strip())[0].strip()
        label = first_sentence[:80]  # cap at 80 chars

        return {
            "instruction": "Classifie le texte suivant :",
            "input":       pair.question,
            "output":      label,
            "system":      self.system_prompt,
        }

    def _to_sharegpt(self, pairs: list[QAPair]) -> list[dict[str, Any]]:
        """
        ShareGPT format — used for conversational fine-tuning (multi-turn).
        Groups pairs into conversations of 2-4 turns to simulate a real chat.

        {
          "conversations": [
            {"from": "system",    "value": "Tu es un assistant..."},
            {"from": "human",     "value": "Question 1"},
            {"from": "gpt",       "value": "Réponse 1"},
            {"from": "human",     "value": "Question 2"},   ← follow-up
            {"from": "gpt",       "value": "Réponse 2"}
          ]
        }

        Pairs from the same source file are grouped into multi-turn conversations.
        """
        # Group pairs by source file (same segment = topically related)
        from collections import defaultdict
        groups: dict[str, list[QAPair]] = defaultdict(list)
        for pair in pairs:
            # Normalise source key: just filename, drop segment detail
            source_key = re.sub(r'\s*\(.*\)', '', pair.source_file).strip()
            groups[source_key].append(pair)

        conversations: list[dict[str, Any]] = []
        for source, group_pairs in groups.items():
            # Split group into chunks of 3 turns max per conversation
            chunk_size = 3
            for i in range(0, len(group_pairs), chunk_size):
                chunk = group_pairs[i : i + chunk_size]
                turns: list[dict[str, str]] = [
                    {"from": "system", "value": self.system_prompt}
                ]
                for p in chunk:
                    turns.append({"from": "human", "value": p.question})
                    turns.append({"from": "gpt",   "value": p.answer})

                conversations.append({"conversations": turns})

        return conversations


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Integration point in DataAgent._tool_finish()
# ══════════════════════════════════════════════════════════════════════════════

def export_dataset(
    qa_pairs: list[QAPair],
    task: str,
    lang: str,
    output_dir: str,
) -> dict[str, Any]:
    """
    Called by _tool_finish() to produce the final dataset file alongside
    the other artifacts.

    Returns a summary dict that is merged into the finish tool's output.

    Example
    -------
        result = export_dataset(
            qa_pairs   = memory.qa_pairs,
            task       = "question-answering",
            lang       = "fr",
            output_dir = str(output_dir),
        )
        # result = {
        #   "dataset_path":   "/artifacts/<job_id>/dataset.json",
        #   "format":         "alpaca",
        #   "total_records":  28,
        #   "avg_output_words": 87.3,
        #   "ready_for_training": False,
        #   "warning": "Only 28 records — minimum 200 recommended..."
        # }
    """
    formatter = DatasetFormatter(task=task, lang=lang)
    dataset   = formatter.format(qa_pairs)
    path      = f"{output_dir}/dataset.json"
    formatter.save(dataset, path)
    stats = formatter.stats(dataset)
    return {"dataset_path": path, **stats}