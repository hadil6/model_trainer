"""True Agentic DataAgent — ReAct loop with LLM-controlled planning.

Architecture
============
This replaces the old fixed 3-phase ETL pipeline with a genuine agent:

  ┌─────────────────────────────────────────────────────────────────┐
  │                      AGENT LOOP (ReAct)                         │
  │                                                                 │
  │  User goal  ──►  Planner (LLM)  ──►  Tool call                  │
  │                      ▲                   │                      │
  │                      │                   ▼                      │
  │                  Reflection  ◄──  Observation                   │
  │                  (re-plan if              │                      │
  │                   needed)                ▼                      │
  │                                  AgentMemory                    │
  └─────────────────────────────────────────────────────────────────┘

Key differences from the old pipeline
--------------------------------------
| Concept               | Old DataAgent              | This agent             |
|-----------------------|----------------------------|------------------------|
| Reasoning loop        | Fixed 3-phase, always same | Plan→Act→Observe→Replan|
| Tool selection        | Always same sequence       | LLM picks tools        |
| Goal-directed replan  | One hardcoded retry        | Full replanning on fail |
| LLM controls flow     | Python controls everything | LLM decides next action|
| Memory / state        | Stateless per job          | Scratchpad + history   |

Components
----------
- AgentTool          – atomic callable with JSON schema the LLM can discover
- AgentAction        – structured decision output from the LLM planner
- AgentObservation   – result (success/failure + payload) after a tool runs
- AgentMemory        – growing scratchpad: plan, history, pending goals
- DataAgent          – orchestrator: run_loop() drives the ReAct cycle
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from app.core.config import get_settings
from app.domain.profilers.csv_profiler import CsvProfiler
from app.domain.profilers.excel_profiler import ExcelProfiler
from app.domain.profilers.pdf_profiler import PdfProfiler
from app.domain.profilers.txt_profiler import TxtProfiler
from app.domain.services.llm_client import LLMClient
from app.domain.services.qa_generation import export_dataset
try:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False

from app.schemas.artifacts import (
    CleanedDataMetadata,
    ExecutionReportArtifact,
    FileExecution,
    FileMetadata,
    FileProfile,
    GlobalMergedSummary,
    JobMetadata,
    ProfileArtifact,
    ProfilePreviewArtifact,
    ProfilingOutput,
    QAPair,
)
from app.utils.file_utils import detect_file_type

# ── DataFlow operators (optional — graceful fallback if not installed) ─────────
try:
    import pandas as pd
    from dataflow.utils.storage import DummyStorage
    from dataflow.operators.general_text.refine.remove_extra_spaces_refiner import RemoveExtraSpacesRefiner
    from dataflow.operators.general_text.refine.remove_emoji_refiner import RemoveEmojiRefiner
    from dataflow.operators.general_text.refine.html_url_remover_refiner import HtmlUrlRemoverRefiner
    from dataflow.operators.general_text.filter.word_number_filter import WordNumberFilter
    from dataflow.operators.general_text.filter.rule_based_filter import SymbolWordRatioFilter, UniqueWordsFilter
    _DATAFLOW_AVAILABLE = True
except ImportError:
    _DATAFLOW_AVAILABLE = False

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Core agent types
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AgentTool:
    """A callable the agent can invoke, with a schema the LLM planner can read."""
    name: str
    description: str
    parameters: dict[str, Any]          # JSON-Schema-style input spec
    fn: Callable[..., Any]
    required: list[str] = field(default_factory=list)

    def run(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)

    def schema_str(self) -> str:
        params_desc = "\n".join(
            f"    {k}: {v.get('description', '')} ({v.get('type', 'any')})"
            for k, v in self.parameters.items()
        )
        req = ", ".join(self.required) or "none"
        return (
            f"Tool: {self.name}\n"
            f"  Description: {self.description}\n"
            f"  Required args: {req}\n"
            f"  Parameters:\n{params_desc}"
        )


@dataclass
class AgentAction:
    """Structured decision from the LLM planner."""
    tool: str
    args: dict[str, Any]
    reasoning: str
    confidence: float = 1.0


@dataclass
class AgentObservation:
    """Result of executing one AgentAction."""
    tool: str
    args: dict[str, Any]
    success: bool
    result: Any
    error: str | None = None
    duration_ms: float = 0.0

    def summary(self) -> str:
        if not self.success:
            return f"[FAIL] {self.tool} → {self.error}"
        # Coherence check — show actual values, not just keys
        if self.tool == "check_files_coherence" and isinstance(self.result, dict):
            r = self.result
            return (
                f"[OK] check_files_coherence -> "
                f"coherent={r.get('coherent')} score={r.get('coherence_score')} "
                f"domain={r.get('dominant_domain')!r} "
                f"conflicting={r.get('conflicting_files')}"
            )
        # Compact summary — avoid flooding the context with full payloads
        if isinstance(self.result, dict):
            keys = list(self.result.keys())
            return f"[OK] {self.tool} → keys={keys}"
        if isinstance(self.result, list):
            return f"[OK] {self.tool} → list len={len(self.result)}"
        return f"[OK] {self.tool} → {str(self.result)[:120]}"


@dataclass
class AgentMemory:
    """Persistent scratchpad across the entire agent run."""
    job_id: str
    files: list[tuple[str, bytes]]
    user_context: str
    output_lang: str
    task_type: str
    tone: str

    # Accumulated state
    plan: list[str] = field(default_factory=list)
    history: list[AgentObservation] = field(default_factory=list)
    file_profiles: list[FileProfile] = field(default_factory=list)
    qa_pairs: list[QAPair] = field(default_factory=list)
    cleaned_meta: CleanedDataMetadata | None = None
    goal_achieved: bool = False
    notes: list[str] = field(default_factory=list)
    iteration: int = 0
    reflections: list[str] = field(default_factory=list)

    # Deterministic pipeline tracking — key: "<step>:<filename>" or "<step>"
    completed_steps: set[str] = field(default_factory=set)

    # Tracks how many times generate_qa has been called successfully per file.
    # Allows a second pass with smaller chunks for deeper coverage.
    # Key: filename, Value: number of successful passes so far
    generate_qa_passes: dict[str, int] = field(default_factory=dict)

    # Computed once at loop start: max iterations allowed for this job
    # Formula: max(30, 6 × n_files + 15) — scales with file count
    max_iterations: int = 30

    def mark_done(self, step: str, filename: str = "") -> None:
        key = f"{step}:{filename}" if filename else step
        self.completed_steps.add(key)

    def is_done(self, step: str, filename: str = "") -> bool:
        key = f"{step}:{filename}" if filename else step
        return key in self.completed_steps

    def add_observation(self, obs: AgentObservation) -> None:
        self.history.append(obs)

    def recent_history(self, n: int = 6) -> str:
        return "\n".join(o.summary() for o in self.history[-n:])

    def failed_tools(self) -> list[str]:
        return [o.tool for o in self.history if not o.success]

    def succeeded_tools(self) -> set[str]:
        return {o.tool for o in self.history if o.success}


# ══════════════════════════════════════════════════════════════════════════════
# DataAgent  (true agent — LLM controls the loop)
# ══════════════════════════════════════════════════════════════════════════════

class DataAgent:
    """
    A true agentic DataAgent.

    The LLM planner decides at every step:
      • which tool to call next
      • with what arguments
      • whether to replan after an observation

    The Python layer only provides tools and enforces safety limits.
    """

    _MAX_ITERATIONS  = 30          # base — overridden dynamically per run (see _run_loop)
    _MIN_QA_PAIRS    = 0           # no enforced minimum — generate everything possible
    _SCORE_DISCARD   = 0.35
    _SCORE_REFINE    = 0.62
    _EMBED_SIM_THRESH = 0.82       # lowered from 0.90 — catches more paraphrase duplicates
    _MIN_RICHNESS    = 0.05        # lowered from 0.15 — all non-empty chunks are processed
    _LLM_EVAL_BATCH  = 8

    _VAGUE_ANSWERS = {
        "oui", "non", "peut-être", "je ne sais pas", "ça dépend",
        "yes", "no", "maybe", "i don't know", "it depends", "not mentioned",
        "the text does not specify", "le texte ne précise pas",
    }
    _STOPWORDS = {
        "le","la","les","de","du","des","un","une","et","en","est","sont",
        "que","qui","ce","il","elle","ils","elles",
        "the","a","an","is","are","was","were","of","in","on","at","to","for",
        "with","this","that","it","its",
    }

    def __init__(self) -> None:
        self.settings       = get_settings()
        self.llm_client     = LLMClient(self.settings)
        self.csv_profiler   = CsvProfiler()
        self.excel_profiler = ExcelProfiler()
        self.pdf_profiler   = PdfProfiler()
        self.txt_profiler   = TxtProfiler()
        self._sentence_model = None
        self._tools: dict[str, AgentTool] = {}
        self._register_tools()

    # ──────────────────────────────────────────────────────────────────────────
    # Tool registration
    # ──────────────────────────────────────────────────────────────────────────

    def _register_tools(self) -> None:
        """Declare every atomic capability the agent can call."""

        def _reg(tool: AgentTool) -> None:
            self._tools[tool.name] = tool

        _reg(AgentTool(
            name="profile_file",
            description="Parse a single uploaded file (CSV/Excel/PDF/TXT) and extract structural and quality signals. Always call this first for each file.",
            parameters={
                "filename": {"type": "string", "description": "Name of the file to profile"},
            },
            required=["filename"],
            fn=self._tool_profile_file,
        ))
        _reg(AgentTool(
            name="semantic_summarize",
            description="Ask the LLM to produce a semantic summary of a file profile. Call after profile_file if the profile looks valid.",
            parameters={
                "filename": {"type": "string", "description": "File whose profile to summarize"},
            },
            required=["filename"],
            fn=self._tool_semantic_summarize,
        ))
        _reg(AgentTool(
            name="clean_text",
            description="Remove PDF/TXT extraction artifacts (page numbers, encoding glitches, repeated headers). Only useful for pdf and txt files. IMPORTANT: pass the EXACT original filename as uploaded (e.g. 'report.pdf'), never invent a .txt variant of a PDF filename.",
            parameters={
                "filename": {"type": "string", "description": "Exact original filename as uploaded (e.g. 'report.pdf' not 'report.txt')"},
            },
            required=["filename"],
            fn=self._tool_clean_text,
        ))
        _reg(AgentTool(
            name="assess_readiness",
            description="Evaluate overall data readiness for Q&A generation. Returns a readiness score and a list of issues. Call this after all files are profiled and cleaned to decide whether to proceed or take corrective action.",
            parameters={},
            required=[],
            fn=self._tool_assess_readiness,
        ))
        _reg(AgentTool(
            name="check_files_coherence",
            description=(
                "Analyse whether all uploaded files belong to the same domain/topic. "
                "MUST be called once after assess_readiness and BEFORE generate_qa. "
                "If coherence_score < 0.6 → call finish immediately (incoherent dataset, do not generate Q&A). "
                "If coherence_score >= 0.6 → proceed to generate_qa."
            ),
            parameters={},
            required=[],
            fn=self._tool_check_files_coherence,
        ))
        _reg(AgentTool(
            name="generate_qa",
            description="Chunk a specific file and generate Q&A pairs from it. Uses small chunks (800 chars) by default to ensure exhaustive per-concept coverage. Every distinct fact in the file must produce at least one Q&A pair.",
            parameters={
                "filename":          {"type": "string",  "description": "File to generate Q&A from"},
                "chunk_size_chars":  {"type": "integer", "description": "Chars per chunk (default 800 — smaller = more focused, better coverage per concept)"},
                "overlap_chars":     {"type": "integer", "description": "Overlap between consecutive chunks (default 150)"},
            },
            required=["filename"],
            fn=self._tool_generate_qa,
        ))
        _reg(AgentTool(
            name="evaluate_and_refine_qa",
            description="Use the LLM as a judge to score all generated Q&A pairs, rewrite borderline ones, and discard bad ones. Call after generate_qa.",
            parameters={},
            required=[],
            fn=self._tool_evaluate_and_refine_qa,
        ))
        _reg(AgentTool(
            name="deduplicate_qa",
            description="Remove exact, near-duplicate, and semantically similar Q&A pairs. Always call before finish.",
            parameters={
                "use_embeddings": {"type": "boolean", "description": "Also run embedding-based semantic dedup (default true)"},
            },
            required=[],
            fn=self._tool_deduplicate_qa,
        ))
        _reg(AgentTool(
            name="reflect",
            description="Review the current state and write a short analysis memo about what has gone well, what has failed, and what should be done next. Always call this after a failed tool or when yield is too low.",
            parameters={
                "observation": {"type": "string", "description": "What you observed that triggered reflection (optional)"},
            },
            required=[],
            fn=self._tool_reflect,
        ))
        _reg(AgentTool(
            name="finish",
            description="Finalize the job, serialize artifacts, and return. Only call when you are satisfied with the Q&A yield and quality.",
            parameters={},
            required=[],
            fn=self._tool_finish,
        ))

    # ──────────────────────────────────────────────────────────────────────────
    # LLM planner (the "brain" of the agent)
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_json_values(json_str: str) -> str:
        """Replace bare control characters ONLY inside JSON string values.

        Unlike _sanitize_json_string() (which escapes ALL newlines including
        structural whitespace between fields), this parser tracks whether we are
        inside a quoted string and only replaces control characters there.

        This fixes the Mistral pattern where the model opens "reasoning": "
        and immediately puts a literal newline (0x0A) before the text.
        """
        result: list[str] = []
        in_string = False
        escape = False
        for ch in json_str:
            if escape:
                result.append(ch)
                escape = False
                continue
            if ch == "\\" and in_string:
                result.append(ch)
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                result.append(ch)
                continue
            if in_string and ord(ch) < 0x20:
                # bare control character inside a string value — escape it
                if ch == "\n":
                    result.append("\\n")
                elif ch == "\r":
                    result.append("\\r")
                elif ch == "\t":
                    result.append("\\t")
                # other control chars (0x00–0x1F except \n\r\t) → drop
                continue
            result.append(ch)
        return "".join(result)

    @staticmethod
    def _extract_json_object(text: str) -> str:
        """Extract the first balanced JSON object from text.

        Unlike a regex, this properly handles nested objects such as:
            {"tool": "x", "args": {"filename": "y"}, "reasoning": "z"}
        A non-greedy regex \\{[\\s\\S]*?\\} would stop at the first inner '}'
        and return invalid JSON.
        """
        start = text.find("{")
        if start == -1:
            raise ValueError("no JSON object found")
        depth = 0
        in_string = False
        escape = False
        for i, ch in enumerate(text[start:], start):
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        raise ValueError("unbalanced braces — incomplete JSON object")

    def _plan_next_action(self, memory: AgentMemory) -> AgentAction:
        """
        Ask the LLM: given the current state of the job, what should I do next?

        The LLM receives:
          • exact uploaded filenames (guard against hallucination)
          • completed_steps (guard against repetition)
          • recent observation history
          • urgency warning near max iterations

        Retries up to 3 times on JSON parse failure, injecting the error
        back into the prompt so the LLM can self-correct.
        """
        tools_desc  = "\n\n".join(t.schema_str() for t in self._tools.values())
        file_names  = [f[0] for f in memory.files]
        profiled    = [fp.metadata.filename for fp in memory.file_profiles]
        qa_count    = len(memory.qa_pairs)
        done_steps  = sorted(memory.completed_steps)
        max_iter    = memory.max_iterations

        # Urgency warning when approaching the iteration cap
        remaining = max_iter - memory.iteration
        urgency = ""
        if remaining <= 8:
            urgency = (
                f"\n*** URGENT: Only {remaining} iterations remaining. "
                f"Call 'finish' IMMEDIATELY unless a critical step is still missing. ***"
            )

        system_prompt = (
            "You are an autonomous data-preparation agent.\n"
            "Your job is to orchestrate tools to profile, clean, and generate "
            "high-quality Q&A pairs from uploaded files.\n"
            "You must REASON before acting. Your output must always be valid JSON.\n"
            "STRICT RULE: Never call a tool+filename combination listed in COMPLETED STEPS."
        )

        qa_passes_info = {
            fn: f"{memory.generate_qa_passes.get(fn, 0)}/1 passes"
            for fn in [f[0] for f in memory.files]
        }
        base_user_prompt = f"""=== CURRENT JOB STATE ===
Job ID         : {memory.job_id}
Uploaded files : {file_names}
  (USE THESE EXACT NAMES — never invent or rename them)
Profiled so far: {profiled}
Q&A pairs      : {qa_count} (goal: extract EVERYTHING from all files — no minimum, no maximum)
generate_qa passes: {qa_passes_info}
Iteration      : {memory.iteration}/{max_iter}{urgency}

=== COMPLETED STEPS (DO NOT REPEAT THESE) ===
{done_steps or ['none yet']}

=== COHERENCE CHECK RESULT ===
{(lambda obs: (
    f"score={obs.result.get('coherence_score')} coherent={obs.result.get('coherent')} "
    f"domain={obs.result.get('dominant_domain')!r} conflicting={obs.result.get('conflicting_files')}\n"
    + ("*** COHERENCE FAILED — You MUST call 'finish' immediately. FORBIDDEN to call generate_qa. ***"
       if not obs.result.get('coherent') else
       "Coherence OK — you may proceed to generate_qa.")
) if obs and isinstance(obs.result, dict) else "Not checked yet.")(
    next((o for o in memory.history if o.tool == "check_files_coherence" and o.success), None)
)}

=== USER GOAL ===
{memory.user_context or "Generate high-quality Q&A pairs for LLM fine-tuning."}
Output language: {memory.output_lang}

=== RECENT OBSERVATIONS (last 6) ===
{memory.recent_history()}

=== AGENT MEMOS ===
{chr(10).join(memory.reflections[-3:]) or "none yet"}

=== AVAILABLE TOOLS ===
{tools_desc}

=== DECISION RULES ===
Follow this order unless a step is in COMPLETED STEPS:
  1. profile_file           — for each uploaded file (use exact filename)
  2. semantic_summarize     — for each uploaded file
  3. clean_text             — for each pdf/txt file only
  4. assess_readiness       — once, after all files processed
  5. check_files_coherence  — MANDATORY once, after ALL files profiled+summarized
                              If coherence_score < 0.6 → call finish immediately (incoherent dataset)
                              If coherence_score >= 0.6 → proceed to generate_qa
  6. generate_qa            — for each uploaded file (ONLY if check_files_coherence passed)
                              Call ONCE per file with default chunk_size_chars=800.
                              Do NOT call generate_qa a second time on the same file.
  7. evaluate_and_refine_qa — once, after ALL files have had generate_qa called
  8. deduplicate_qa         — once
  9. finish                 — when all above steps are done

COVERAGE GOAL: generate_qa must be called for EVERY uploaded file. The aim is to
extract a Q&A pair for EVERY distinct fact, concept, phase, tool, step, and argument
in each file — nothing skipped.
Only call reflect if a tool fails; do not call it simply because pair count seems low.

CRITICAL JSON RULES:
- Double quotes only, never single quotes
- "reasoning" field: NO apostrophes (write "it is" not "it's")
- Return ONLY the JSON object — no markdown, no text before or after

{{"tool": "...", "args": {{}}, "reasoning": "...", "confidence": 0.9}}"""

        # Retry loop — up to 3 attempts, injecting parse errors back into the prompt
        last_exc: Exception | None = None
        user_prompt = base_user_prompt

        for attempt in range(3):
            raw = ""
            try:
                raw = self.llm_client.generate_from_messages([
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ])

                # Strip markdown code fences
                cleaned  = re.sub(r"```(?:json)?", "", raw).strip()
                # Extract balanced JSON object (handles nested dicts correctly)
                json_str = self._extract_json_object(cleaned)

                # Level 1: strict parse
                try:
                    data = json.loads(json_str)
                except json.JSONDecodeError:
                    pass
                else:
                    return AgentAction(
                        tool=str(data.get("tool", "reflect")),
                        args=data.get("args", {}) if isinstance(data.get("args"), dict) else {},
                        reasoning=str(data.get("reasoning", "")),
                        confidence=float(data.get("confidence", 0.8)),
                    )

                # Level 2: sanitize bare control chars inside string values only
                # (fixes Mistral putting literal \n right after opening quote)
                try:
                    data = json.loads(self._sanitize_json_values(json_str))
                except json.JSONDecodeError:
                    pass
                else:
                    return AgentAction(
                        tool=str(data.get("tool", "reflect")),
                        args=data.get("args", {}) if isinstance(data.get("args"), dict) else {},
                        reasoning=str(data.get("reasoning", "")),
                        confidence=float(data.get("confidence", 0.8)),
                    )

                # Level 3: single-quote replace
                data = json.loads(json_str.replace("'", '"'))
                return AgentAction(
                    tool=str(data.get("tool", "reflect")),
                    args=data.get("args", {}) if isinstance(data.get("args"), dict) else {},
                    reasoning=str(data.get("reasoning", "")),
                    confidence=float(data.get("confidence", 0.8)),
                )

            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "planner_attempt_%d_failed error=%s raw=%s",
                    attempt + 1, exc, raw[:200] if raw else "N/A",
                )
                # Feed the error back so the LLM can self-correct on next attempt
                user_prompt = (
                    base_user_prompt
                    + f"\n\n[ATTEMPT {attempt + 1} PARSE ERROR: {exc} "
                    f"— fix your JSON and return ONLY the JSON object]"
                )

        logger.error("planner_failed after 3 attempts last_error=%s", last_exc)
        return AgentAction(
            tool="reflect",
            args={"observation": f"Planner JSON parse failed after 3 attempts: {last_exc}"},
            reasoning="Fallback after repeated planner parse errors",
            confidence=0.1,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Agent loop
    # ──────────────────────────────────────────────────────────────────────────

    def _run_tool(self, tool_name: str, memory: AgentMemory, **kwargs: Any) -> AgentObservation:
        """Execute a single tool and return its observation. Logs result."""
        memory.iteration += 1
        tool = self._tools.get(tool_name)
        tick = time.perf_counter()
        if tool is None:
            obs = AgentObservation(
                tool=tool_name, args=kwargs,
                success=False, result=None,
                error=f"Unknown tool '{tool_name}'",
            )
        else:
            try:
                result = tool.run(**{**kwargs, "_memory": memory})
                obs = AgentObservation(
                    tool=tool_name, args=kwargs,
                    success=True, result=result,
                    duration_ms=round((time.perf_counter() - tick) * 1000, 2),
                )
            except Exception as exc:
                logger.error("tool_error tool=%s error=%s", tool_name, exc)
                obs = AgentObservation(
                    tool=tool_name, args=kwargs,
                    success=False, result=None,
                    error=str(exc),
                    duration_ms=round((time.perf_counter() - tick) * 1000, 2),
                )
        memory.add_observation(obs)
        logger.info("pipeline_obs %s", obs.summary())
        return obs

    def _run_loop(self, memory: AgentMemory) -> None:
        """
        True ReAct agent loop — LLM decides every step.

        The LLM plans → Python validates → tool executes → observation fed back.

        Python-level guards (NOT the LLM's responsibility):
          1. Unknown tool name          → error observation, LLM replans
          2. Hallucinated filename      → error observation with valid names list
          3. Step already completed     → error observation, LLM moves on
          4. Max iterations reached     → force finish, log warning
        """
        valid_filenames = {f[0] for f in memory.files}
        # Dynamic iteration budget: each file needs ~6 steps; base overhead = 15
        memory.max_iterations = max(30, 6 * len(memory.files) + 15)
        logger.info(
            "agent_loop_start job=%s files=%d max_iter=%d",
            memory.job_id, len(memory.files), memory.max_iterations,
        )

        while memory.iteration < memory.max_iterations and not memory.goal_achieved:

            # ── Plan: LLM decides what to do next ─────────────────────────────
            action = self._plan_next_action(memory)
            logger.info(
                "agent_plan iter=%d tool=%s args=%s confidence=%.2f | %s",
                memory.iteration, action.tool, action.args,
                action.confidence, str(action.reasoning)[:120],
            )

            # ── Guard 1: unknown tool ──────────────────────────────────────────
            if action.tool not in self._tools:
                obs = AgentObservation(
                    tool=action.tool, args=action.args,
                    success=False, result=None,
                    error=(
                        f"Unknown tool '{action.tool}'. "
                        f"Valid tools: {list(self._tools.keys())}"
                    ),
                )
                memory.add_observation(obs)
                memory.iteration += 1
                logger.warning("agent_unknown_tool tool=%s", action.tool)
                continue

            req_filename: str | None = action.args.get("filename")

            # ── Guard 2: hallucinated filename ────────────────────────────────
            if req_filename and req_filename not in valid_filenames:
                obs = AgentObservation(
                    tool=action.tool, args=action.args,
                    success=False, result=None,
                    error=(
                        f"Unknown filename '{req_filename}'. "
                        f"You MUST use one of the uploaded filenames exactly: "
                        f"{sorted(valid_filenames)}"
                    ),
                )
                memory.add_observation(obs)
                memory.iteration += 1
                logger.warning(
                    "agent_invalid_filename tool=%s requested=%s valid=%s",
                    action.tool, req_filename, sorted(valid_filenames),
                )
                continue

            # ── Guard 3: block generate_qa if coherence check failed ──────────
            if action.tool == "generate_qa":
                coherence_obs = next(
                    (o for o in memory.history
                     if o.tool == "check_files_coherence" and o.success),
                    None,
                )
                if coherence_obs and isinstance(coherence_obs.result, dict):
                    if not coherence_obs.result.get("coherent", True):
                        score = coherence_obs.result.get("coherence_score", 0)
                        conflicting = coherence_obs.result.get("conflicting_files", [])
                        obs = AgentObservation(
                            tool="generate_qa", args=action.args,
                            success=False, result=None,
                            error=(
                                f"BLOCKED: coherence check failed "
                                f"(score={score}, conflicting={conflicting}). "
                                f"Dataset is incoherent — call 'finish' immediately."
                            ),
                        )
                        memory.add_observation(obs)
                        memory.iteration += 1
                        logger.warning(
                            "agent_blocked_generate_qa coherence_score=%.2f conflicting=%s",
                            score, conflicting,
                        )
                        continue

            # ── Guard 4: step already completed ───────────────────────────────
            step_key = (
                f"{action.tool}:{req_filename}" if req_filename else action.tool
            )
            # generate_qa is allowed exactly 1 pass per file.
            _MAX_QA_PASSES = 1
            if action.tool == "generate_qa" and req_filename:
                passes_done = memory.generate_qa_passes.get(req_filename, 0)
                if passes_done >= _MAX_QA_PASSES:
                    obs = AgentObservation(
                        tool=action.tool, args=action.args,
                        success=False, result=None,
                        error=(
                            f"generate_qa for '{req_filename}' has already run "
                            f"{passes_done}/{_MAX_QA_PASSES} passes — no more retries. "
                            f"Proceed to evaluate_and_refine_qa or finish."
                        ),
                    )
                    memory.add_observation(obs)
                    memory.iteration += 1
                    logger.warning(
                        "agent_generate_qa_max_passes file=%s passes=%d",
                        req_filename, passes_done,
                    )
                    continue
                # Not yet at max passes — allow it (do NOT block via completed_steps)
            elif step_key in memory.completed_steps:
                obs = AgentObservation(
                    tool=action.tool, args=action.args,
                    success=False, result=None,
                    error=(
                        f"Step '{step_key}' is already completed. "
                        f"Completed steps: {sorted(memory.completed_steps)}. "
                        f"Choose the next uncompleted step or call 'finish'."
                    ),
                )
                memory.add_observation(obs)
                memory.iteration += 1
                logger.warning("agent_step_already_done step=%s", step_key)
                continue

            # ── Act: execute the tool ──────────────────────────────────────────
            obs = self._run_tool(action.tool, memory, **action.args)

            # ── Observe: mark done on success ──────────────────────────────────
            if obs.success:
                if action.tool == "generate_qa" and req_filename:
                    # Track pass count instead of marking as a one-shot completed step
                    memory.generate_qa_passes[req_filename] = (
                        memory.generate_qa_passes.get(req_filename, 0) + 1
                    )
                    logger.info(
                        "generate_qa pass %d/%d done file=%s qa_total=%d",
                        memory.generate_qa_passes[req_filename], _MAX_QA_PASSES,
                        req_filename, len(memory.qa_pairs),
                    )
                else:
                    memory.mark_done(action.tool, req_filename or "")
                if action.tool == "finish":
                    memory.goal_achieved = True
                    logger.info(
                        "agent_goal_achieved iter=%d qa=%d",
                        memory.iteration, len(memory.qa_pairs),
                    )
                    break

        # ── Hard stop: max iterations reached without finish ──────────────────
        if not memory.goal_achieved:
            logger.warning(
                "agent_max_iter job=%s iter=%d/%d qa=%d — forcing finish",
                memory.job_id, memory.iteration, memory.max_iterations, len(memory.qa_pairs),
            )
            obs = self._run_tool("finish", memory)
            if obs.success:
                memory.goal_achieved = True

        logger.info(
            "agent_loop_done job=%s iter=%d qa=%d goal=%s",
            memory.job_id, memory.iteration, len(memory.qa_pairs), memory.goal_achieved,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Tool implementations
    # ──────────────────────────────────────────────────────────────────────────

    def _tool_profile_file(self, filename: str, _memory: AgentMemory) -> dict[str, Any]:
        content = next((c for n, c in _memory.files if n == filename), None)
        if content is None:
            raise ValueError(f"File '{filename}' not found in uploaded files")
        kind = detect_file_type(filename)
        if kind == "csv":
            profile_payload = self.csv_profiler.profile(filename, content)
        elif kind == "excel":
            profile_payload = self.excel_profiler.profile(filename, content)
        elif kind == "pdf":
            profile_payload = self.pdf_profiler.profile(filename, content)
        elif kind == "txt":
            profile_payload = self.txt_profiler.profile(filename, content)
        else:
            raise ValueError(f"Unsupported file type: {filename}")

        fp = FileProfile(
            metadata=FileMetadata(
                filename=filename,
                file_kind=kind,
                size_bytes=len(content),
                status="success",
                duration_ms=0,
            ),
            profile=profile_payload,
            semantic_summary="",
            warnings=list(profile_payload.get("warnings", [])),
            risk_flags=list(profile_payload.get("risk_flags", [])),
        )
        # Replace if already exists (re-profiling is allowed)
        _memory.file_profiles = [
            p for p in _memory.file_profiles if p.metadata.filename != filename
        ]
        _memory.file_profiles.append(fp)
        return {"file_kind": kind, "warnings": fp.warnings, "risk_flags": fp.risk_flags}

    def _tool_semantic_summarize(self, filename: str, _memory: AgentMemory) -> dict[str, Any]:
        fp = next((p for p in _memory.file_profiles if p.metadata.filename == filename), None)
        if fp is None:
            raise ValueError(f"File '{filename}' has not been profiled yet")
        prompt = (
            "Provide a concise semantic profile for orchestration. "
            "Include likely modeling use cases, risks, and readiness.\n\n"
            f"Profile:\n{json.dumps(fp.profile, default=str)[:5000]}"
        )
        summary, _ = self.llm_client.summarize(prompt)
        updated = fp.model_copy(update={"semantic_summary": summary})
        _memory.file_profiles = [
            p if p.metadata.filename != filename else updated
            for p in _memory.file_profiles
        ]
        return {"summary_length": len(summary), "preview": summary[:200]}

    def _tool_clean_text(self, filename: str, _memory: AgentMemory) -> dict[str, Any]:
        fp = next((p for p in _memory.file_profiles if p.metadata.filename == filename), None)
        if fp is None:
            raise ValueError(f"File '{filename}' has not been profiled yet")
        if fp.metadata.file_kind not in ("pdf", "txt"):
            return {"skipped": True, "reason": f"{fp.metadata.file_kind.upper()} does not need text cleaning"}

        raw = fp.profile.get("full_text", "")
        if not raw:
            return {"skipped": True, "reason": "No full_text in profile"}

        cleaned = self._run_text_cleaning_pipeline(raw, filename)
        if len(cleaned) < len(raw) * 0.10:
            logger.warning("clean_text over-removed file=%s — keeping original", filename)
            cleaned = raw

        updated_profile = dict(fp.profile)
        updated_profile["full_text"] = cleaned
        updated_profile.setdefault("cleaning", {}).update({
            "original_chars": len(raw),
            "cleaned_chars":  len(cleaned),
            "removed_chars":  len(raw) - len(cleaned),
            "cleanup_ratio":  round((len(raw) - len(cleaned)) / max(1, len(raw)), 4),
        })
        updated_fp = fp.model_copy(update={"profile": updated_profile})
        _memory.file_profiles = [
            p if p.metadata.filename != filename else updated_fp
            for p in _memory.file_profiles
        ]
        return {
            "original_chars": len(raw),
            "cleaned_chars":  len(cleaned),
            "removed_pct":    round((len(raw) - len(cleaned)) / max(1, len(raw)) * 100, 1),
        }

    def _tool_assess_readiness(self, _memory: AgentMemory) -> dict[str, Any]:
        if not _memory.file_profiles:
            raise ValueError("No files have been profiled yet")
        issues: list[str] = []
        scores: list[float] = []
        for fp in _memory.file_profiles:
            if fp.metadata.status == "failed":
                issues.append(f"{fp.metadata.filename}: profiling failed")
                scores.append(0.0)
                continue
            risk_score = len(fp.risk_flags) * 0.1
            scores.append(max(0.0, 1.0 - risk_score))
            issues.extend(fp.warnings[:3])

        overall = sum(scores) / max(1, len(scores))
        text_files_not_cleaned = [
            fp.metadata.filename
            for fp in _memory.file_profiles
            if fp.metadata.file_kind in ("pdf", "txt")
            and "cleaning" not in fp.profile
        ]
        if text_files_not_cleaned:
            issues.append(f"Text files not yet cleaned: {text_files_not_cleaned}")

        return {
            "readiness_score": round(overall, 3),
            "issues": issues,
            "ready": overall >= 0.5 and not text_files_not_cleaned,
            "file_count": len(_memory.file_profiles),
        }

    def _tool_generate_qa(
        self,
        filename: str,
        _memory: AgentMemory,
        chunk_size_chars: int = 800,
        overlap_chars: int = 150,
    ) -> dict[str, Any]:
        fp = next((p for p in _memory.file_profiles if p.metadata.filename == filename), None)
        if fp is None:
            raise ValueError(f"File '{filename}' has not been profiled yet")

        new_pairs: list[QAPair] = []
        kind = fp.metadata.file_kind

        if kind in ("csv", "excel"):
            samples = fp.profile.get("samples", {})
            # Prefer cleaned rows (sentinel values replaced, whitespace stripped)
            rows     = samples.get("cleaned_rows") or samples.get("rows", [])
            raw_rows = samples.get("rows", [])
            columns  = fp.profile.get("columns", [])
            for chunk in self._chunk_csv_data(rows, columns):
                chunk["cleaned_rows"] = chunk.get("rows", [])
                start, end = chunk["start_idx"], chunk["end_idx"]
                chunk["raw_rows"] = raw_rows[start:end]
                new_pairs.extend(
                    self._generate_qa_for_csv_chunk(
                        filename, chunk, fp.profile,
                        lang=_memory.output_lang,
                        user_context=_memory.user_context,
                    )
                )
        elif kind in ("txt", "pdf"):
            full_text = fp.profile.get("full_text", "")
            if not full_text:
                raise ValueError(f"No text content found in {filename}")
            for chunk in self._chunk_text(full_text, chunk_size_chars, overlap_chars):
                new_pairs.extend(
                    self._generate_qa_for_text_chunk(
                        filename, chunk,
                        lang=_memory.output_lang,
                        user_context=_memory.user_context,
                    )
                )

        # Merge new pairs — avoid exact duplicates with already-collected pairs
        existing_norms = {
            re.sub(r"[^\w\s]", "", p.question.lower()).strip()
            for p in _memory.qa_pairs
        }
        added = 0
        for p in new_pairs:
            norm = re.sub(r"[^\w\s]", "", p.question.lower()).strip()
            if norm not in existing_norms:
                _memory.qa_pairs.append(p)
                existing_norms.add(norm)
                added += 1

        return {
            "new_pairs_generated": len(new_pairs),
            "new_pairs_added":     added,
            "total_qa_pairs":      len(_memory.qa_pairs),
        }

    def _tool_evaluate_and_refine_qa(self, _memory: AgentMemory) -> dict[str, Any]:
        before = len(_memory.qa_pairs)
        if before == 0:
            raise ValueError("No Q&A pairs to evaluate")
        _memory.qa_pairs = self._evaluate_and_refine(_memory.qa_pairs)
        return {
            "before": before,
            "after":  len(_memory.qa_pairs),
            "removed": before - len(_memory.qa_pairs),
        }

    def _tool_deduplicate_qa(
        self,
        _memory: AgentMemory,
        use_embeddings: bool = True,
    ) -> dict[str, Any]:
        before = len(_memory.qa_pairs)
        _memory.qa_pairs = self._deduplicate_qa_pairs(_memory.qa_pairs)
        if use_embeddings:
            _memory.qa_pairs = self._semantic_dedup_embeddings(_memory.qa_pairs)
        return {
            "before": before,
            "after":  len(_memory.qa_pairs),
            "removed": before - len(_memory.qa_pairs),
        }

    def _tool_check_files_coherence(self, _memory: AgentMemory) -> dict[str, Any]:
        """
        Detect whether all uploaded files belong to the same domain/topic.

        Called BEFORE generate_qa. If coherence_score < 0.6 the agent must
        NOT generate Q&A — it must call finish() with a coherence_warning.

        Single-file jobs always pass (score = 1.0).
        """
        profiles = _memory.file_profiles

        # Single file — always coherent
        if len(profiles) <= 1:
            result = {
                "coherent": True,
                "coherence_score": 1.0,
                "dominant_domain": "single file",
                "domain_per_file": {profiles[0].metadata.filename: "single file"} if profiles else {},
                "conflicting_files": [],
                "reason": "Only one file uploaded — no cross-file coherence check needed.",
                "recommendation": "proceed",
            }
            _memory.notes.append(f"coherence: {result}")
            return result

        # Build a compact summary per file for the LLM
        file_summaries = []
        for fp in profiles:
            file_summaries.append({
                "filename":         fp.metadata.filename,
                "file_kind":        fp.metadata.file_kind,
                "semantic_summary": (fp.semantic_summary or "")[:600],
            })

        prompt = f"""You are a dataset quality analyst for LLM fine-tuning.

Analyse the files below and decide whether they are thematically coherent enough
to be merged into a SINGLE fine-tuning dataset.

Rule: if the files cover clearly different domains (e.g. medical + cooking,
HR salary data + technical manual), mixing them will produce contradictory
training examples and degrade model quality.

FILES:
{json.dumps(file_summaries, ensure_ascii=False, indent=2)}

Return ONLY this JSON object (no other text):
{{
  "coherent": true_or_false,
  "coherence_score": 0.0_to_1.0,
  "dominant_domain": "short label for the main topic",
  "domain_per_file": {{"<filename>": "<detected domain>"}},
  "conflicting_files": ["filenames that do NOT fit the dominant domain"],
  "reason": "one sentence explanation",
  "recommendation": "proceed" or "warn" or "stop"
}}

Scoring guide:
  1.0  = all files are about the same topic
  0.7  = slightly different angles of the same domain (acceptable)
  0.5  = two unrelated domains mixed
  0.0  = completely unrelated files"""

        try:
            raw     = self.llm_client.generate_response(prompt)
            cleaned = re.sub(r"```(?:json)?", "", raw).strip()
            json_str = self._extract_json_object(cleaned)
            try:
                result = json.loads(json_str)
            except json.JSONDecodeError:
                result = json.loads(self._sanitize_json_values(json_str))

            # Ensure numeric score
            score = float(result.get("coherence_score", 1.0))
            result["coherence_score"] = round(score, 2)
            result["coherent"] = score >= 0.6

            _memory.notes.append(
                f"coherence_check: score={score:.2f} domain={result.get('dominant_domain')} "
                f"conflicting={result.get('conflicting_files')}"
            )
            logger.info(
                "coherence_check score=%.2f coherent=%s domain=%s conflicting=%s",
                score, result["coherent"],
                result.get("dominant_domain"),
                result.get("conflicting_files"),
            )
            return result

        except Exception as exc:
            logger.error("coherence_check_failed error=%s", exc)
            # On failure → assume coherent to avoid blocking the pipeline
            return {
                "coherent": True,
                "coherence_score": 1.0,
                "dominant_domain": "unknown",
                "domain_per_file": {},
                "conflicting_files": [],
                "reason": f"Coherence check failed ({exc}) — assuming coherent.",
                "recommendation": "proceed",
            }

    def _tool_reflect(self, _memory: AgentMemory, observation: str = "General reflection on current state") -> dict[str, Any]:
        """LLM writes a memo about the current state and suggests corrective actions."""
        prompt = f"""You are an autonomous data-preparation agent reflecting on your progress.

Current state:
- Files: {[f[0] for f in _memory.files]}
- Profiled: {[fp.metadata.filename for fp in _memory.file_profiles]}
- Q&A pairs: {len(_memory.qa_pairs)} (goal: exhaustive extraction from all content)
- Recent history: {_memory.recent_history()}
- Failed tools: {_memory.failed_tools()}

Observation that triggered reflection: {observation}

Write a 2-3 sentence memo analysing what went wrong or what is sub-optimal, and what concrete corrective action you will take next.
Return JSON: {{"memo": "...", "next_action_suggestion": "..."}}"""
        try:
            raw = self.llm_client.generate_response(prompt)
            m = re.search(r"\{[\s\S]*\}", raw)
            data = json.loads(m.group(0)) if m else {}
            memo = data.get("memo", observation)
            _memory.reflections.append(f"[iter {_memory.iteration}] {memo}")
            return {
                "memo": memo,
                "next_suggestion": data.get("next_action_suggestion", ""),
            }
        except Exception as exc:
            _memory.reflections.append(f"[iter {_memory.iteration}] reflect failed: {exc}")
            return {"memo": f"Reflection failed: {exc}"}

    def _tool_finish(self, _memory: AgentMemory) -> dict[str, Any]:
        """Persist artifacts and return a summary."""
        job_id = _memory.job_id
        file_profiles = _memory.file_profiles

        # Build ProfileArtifact
        g_warnings: list[str] = []
        g_risks:    list[str] = []
        for fp in file_profiles:
            g_warnings.extend(fp.warnings)
            g_risks.extend(fp.risk_flags)

        total_rows_csv = sum(
            int(fp.profile.get("metadata", {}).get("row_count", 0))
            for fp in file_profiles if fp.metadata.file_kind == "csv"
        )
        total_cols_csv = sum(
            int(fp.profile.get("metadata", {}).get("column_count", 0))
            for fp in file_profiles if fp.metadata.file_kind == "csv"
        )
        top_risks = [f for f, _ in Counter(g_risks).most_common(10)]
        merged_summary = GlobalMergedSummary(
            total_rows_csv=total_rows_csv,
            total_columns_csv=total_cols_csv,
            total_documents=len(_memory.files),
            top_risk_flags=top_risks,
            warnings=sorted(set(g_warnings)),
        )
        global_prompt = (
            "Create an executive semantic summary for a multi-file profiling job. "
            f"Merged summary:\n{merged_summary.model_dump_json(indent=2)}"
        )
        global_semantic, global_llm_meta = self.llm_client.summarize(global_prompt)

        profile_artifact = ProfileArtifact(
            job_metadata=JobMetadata(
                job_id=job_id, created_at=datetime.now(UTC),
                total_files=len(_memory.files), status="success",
            ),
            per_file=file_profiles,
            merged_summary=merged_summary,
            semantic_summary=global_semantic,
            warnings=sorted(set(g_warnings)),
            risk_flags=top_risks,
        )

        # Build CleanedDataMetadata
        metas = []
        for fp in file_profiles:
            if fp.metadata.file_kind == "csv":
                orig = fp.profile.get("metadata", {}).get("row_count", 0)
                rows = len(fp.profile.get("samples", {}).get("rows", []))
                metas.append(CleanedDataMetadata(
                    original_row_count=orig, cleaned_row_count=rows,
                    rows_removed=orig - rows, null_values_filled=0,
                    duplicates_removed=0,
                    quality_improvement_score=min(1.0, rows / max(1, orig)),
                ))
            else:
                txt = fp.profile.get("full_text", "")
                metas.append(CleanedDataMetadata(
                    original_row_count=len(txt), cleaned_row_count=len(txt),
                    rows_removed=0, null_values_filled=0,
                    duplicates_removed=0, quality_improvement_score=1.0,
                ))

        if metas:
            cleaned_meta = CleanedDataMetadata(
                original_row_count=sum(m.original_row_count for m in metas),
                cleaned_row_count =sum(m.cleaned_row_count  for m in metas),
                rows_removed      =sum(m.rows_removed        for m in metas),
                null_values_filled=sum(m.null_values_filled  for m in metas),
                duplicates_removed=sum(m.duplicates_removed  for m in metas),
                quality_improvement_score=(
                    sum(m.cleaned_row_count for m in metas) /
                    max(1, sum(m.original_row_count for m in metas))
                ),
            )
        else:
            cleaned_meta = CleanedDataMetadata(
                original_row_count=0, cleaned_row_count=0, rows_removed=0,
                null_values_filled=0, duplicates_removed=0, quality_improvement_score=1.0,
            )

        _memory.cleaned_meta = cleaned_meta
        qa_pairs = _memory.qa_pairs

        # Retrieve coherence result from agent notes if available
        coherence_info: dict[str, Any] = {}
        for note in _memory.notes:
            if note.startswith("coherence_check:"):
                # parse from observation history instead
                break
        coherence_obs = next(
            (o for o in _memory.history if o.tool == "check_files_coherence" and o.success),
            None,
        )
        if coherence_obs and isinstance(coherence_obs.result, dict):
            coherence_info = coherence_obs.result

        coherence_score = coherence_info.get("coherence_score", 1.0)
        coherence_warning = ""
        if coherence_score < 0.6:
            conflicting = coherence_info.get("conflicting_files", [])
            coherence_warning = (
                f"WARNING: Dataset coherence is low (score={coherence_score:.2f}). "
                f"Files cover different domains: {coherence_info.get('dominant_domain', '?')}. "
                f"Conflicting files: {conflicting}. "
                f"Fine-tuning on this mixed dataset may degrade model quality."
            )
        elif coherence_score < 0.8:
            coherence_warning = (
                f"NOTICE: Dataset coherence is moderate (score={coherence_score:.2f}). "
                f"Domain: {coherence_info.get('dominant_domain', '?')}. "
                f"Consider using only files from the same topic for best fine-tuning results."
            )

        cleaning_summary = (
            f"Generated {len(qa_pairs)} Q&A pairs across "
            f"{len(file_profiles)} files in {_memory.iteration} agent iterations."
        )
        if coherence_warning:
            cleaning_summary += f" | {coherence_warning}"

        profiling_output = ProfilingOutput(
            job_id=job_id, status="success",
            profile_artifact=profile_artifact,
            cleaned_data_metadata=cleaned_meta,
            qa_pairs=qa_pairs,
            total_qa_pairs_generated=len(qa_pairs),
            data_cleaning_summary=cleaning_summary,
        )

        output_dir = Path(self.settings.artifacts_dir) / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        # Export formatted dataset (Alpaca / ShareGPT depending on task_type)
        dataset_stats: dict[str, Any] = {}
        if qa_pairs:
            try:
                dataset_stats = export_dataset(
                    qa_pairs=qa_pairs,
                    task=_memory.task_type or "question-answering",
                    lang=_memory.output_lang,
                    output_dir=str(output_dir),
                )
            except Exception as exc:
                logger.warning("dataset_export_failed error=%s", exc)

        profile_artifact_dict    = profile_artifact.model_dump(mode="json")
        profiling_output_dict    = profiling_output.model_dump(mode="json")

        # Persist to disk
        disk_artifacts = {
            "profile.json":          profile_artifact_dict,
            "profiling_output.json": profiling_output_dict,
            "agent_log.json": {
                "iterations":  _memory.iteration,
                "reflections": _memory.reflections,
                "history":     [vars(o) for o in _memory.history],
            },
        }
        for name, payload in disk_artifacts.items():
            (output_dir / name).write_text(
                json.dumps(payload, indent=2, default=str), encoding="utf-8",
            )

        # ── Return exactly what the frontend expects ───────────────────────────
        # app.js reads:
        #   data.job_id, data.status
        #   data.profiling_output.total_qa_pairs_generated
        #   data.profiling_output.qa_pairs
        #   data.profiling_output.data_cleaning_summary
        #   data.profiling_output.cleaned_data_metadata
        #   data.artifacts["profile.json"].per_file
        #   data.artifacts["profile.json"].merged_summary
        #   data.artifacts["profile.json"].semantic_summary
        return {
            "job_id":   job_id,
            "status":   "success",
            "profiling_output": profiling_output_dict,
            "artifacts": {
                "profile.json": profile_artifact_dict,
            },
            "artifact_paths": {n: str(output_dir / n) for n in disk_artifacts},
            "dataset":  dataset_stats,
            "coherence": {
                "score":             coherence_info.get("coherence_score", 1.0),
                "coherent":          coherence_info.get("coherent", True),
                "dominant_domain":   coherence_info.get("dominant_domain", ""),
                "domain_per_file":   coherence_info.get("domain_per_file", {}),
                "conflicting_files": coherence_info.get("conflicting_files", []),
                "reason":            coherence_info.get("reason", ""),
                "warning":           coherence_warning,
            },
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ──────────────────────────────────────────────────────────────────────────

    def profile_files(
        self,
        files: list[tuple[str, bytes]],
        user_context: str = "",
        output_lang: str = "fr",
        tone: str = "conversational",
        task_type: str = "question-answering",
    ) -> dict[str, Any]:
        """
        Run the agent on a list of files.

        The LLM planner decides every step autonomously.  Python enforces
        tool contracts and iteration limits — nothing else.

        Args:
            files:        list of (filename, bytes) pairs.
            user_context: natural-language task description.
            output_lang:  "fr" / "en" / "ar".

        Returns:
            Full pipeline output dict (same schema as old DataAgent).
        """
        job_id = str(uuid4())
        logger.info("agent_start job_id=%s files=%d", job_id, len(files))

        memory = AgentMemory(
            job_id=job_id,
            files=files,
            user_context=user_context,
            output_lang=output_lang or "fr",
            task_type=task_type,
            tone=tone,
        )

        self._run_loop(memory)

        finish_obs = next(
            (o for o in reversed(memory.history) if o.tool == "finish" and o.success),
            None,
        )
        if finish_obs:
            return finish_obs.result  # type: ignore[return-value]

        # Graceful degradation
        logger.warning("agent did not finish cleanly — returning partial results")
        return {
            "job_id":  job_id,
            "status":  "partial",
            "profiling_output": {
                "total_qa_pairs_generated": len(memory.qa_pairs),
                "qa_pairs": [p.model_dump() for p in memory.qa_pairs],
                "data_cleaning_summary": f"Partial — {memory.iteration} steps completed.",
                "cleaned_data_metadata": None,
            },
            "artifacts": {"profile.json": {}},
        }

    # ══════════════════════════════════════════════════════════════════════════
    # Internal helpers (chunking, cleaning, QA generation, evaluation)
    # These are pure functions — no agent state — so tools can call them.
    # ══════════════════════════════════════════════════════════════════════════

    # ── Text cleaning ─────────────────────────────────────────────────────────

    def _run_text_cleaning_pipeline(self, text: str, filename: str = "") -> str:
        # ── Étape 1 : pré-nettoyage basique (regex rapides) ──────────────────
        text = text.replace('\ufeff', '')
        text = ''.join(c for c in text if ord(c) >= 32 or c in '\n\t\r')
        for old, new in [('\r\n', '\n'), ('\r', '\n'), ('\x0c', '\n')]:
            text = text.replace(old, new)
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)

        if not _DATAFLOW_AVAILABLE:
            # Fallback : ancien nettoyage regex complet
            logger.debug("dataflow_unavailable — using regex fallback for %s", filename)
            cleaned: list[str] = []
            for line in text.split('\n'):
                s = line.strip()
                if re.match(r'^[\-\s]*\d{1,4}[\-\s]*$', s) and len(s) <= 8:
                    continue
                if re.match(r'^page\s+\d+(\s+of\s+\d+)?$', s, re.IGNORECASE):
                    continue
                if s and not re.search(r'[a-zA-Z0-9\u0600-\u06FF]', s):
                    continue
                cleaned.append(line)
            text = '\n'.join(cleaned)
            lines = text.split('\n')
            non_empty = [ln.strip() for ln in lines if len(ln.strip()) > 3]
            if len(non_empty) >= 10:
                threshold = max(3, int(len(non_empty) * 0.02))
                repeated = {ln for ln, cnt in Counter(non_empty).items() if cnt >= threshold}
                if repeated:
                    lines = [ln for ln in lines if ln.strip() not in repeated]
            text = '\n'.join(lines)
            lines = [re.sub(r'[ \t]+', ' ', ln).strip() for ln in text.split('\n')]
            return re.sub(r'\n{3,}', '\n\n', '\n'.join(lines))

        # ── Étape 2 : découpage en paragraphes pour DataFlow ─────────────────
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            return text

        try:
            df = pd.DataFrame({"text": paragraphs})
            storage = DummyStorage()
            storage.set_data(df)

            # Refiners — nettoient le contenu
            RemoveExtraSpacesRefiner().run(storage=storage, input_key="text")
            RemoveEmojiRefiner().run(storage=storage, input_key="text")
            HtmlUrlRemoverRefiner().run(storage=storage, input_key="text")

            # Filters — suppriment les paragraphes de mauvaise qualité
            WordNumberFilter(min_words=5, max_words=50000).run(
                storage=storage, input_key="text"
            )
            SymbolWordRatioFilter(threshold=0.4).run(
                storage=storage, input_key="text"
            )
            UniqueWordsFilter(threshold=0.05).run(
                storage=storage, input_key="text"
            )

            # ── Étape 3 : reconstruction du texte ────────────────────────────
            result_df = storage.read("dataframe")
            cleaned_text = "\n\n".join(
                str(t) for t in result_df["text"].tolist() if str(t).strip()
            )

            # Sécurité : si DataFlow a trop supprimé → garde le texte pré-nettoyé
            if len(cleaned_text) < len(text) * 0.10:
                logger.warning(
                    "dataflow_clean over-removed file=%s — keeping pre-cleaned text",
                    filename,
                )
                return text

            return cleaned_text

        except Exception as exc:
            logger.warning(
                "dataflow_clean_failed file=%s error=%s — fallback to pre-cleaned text",
                filename, exc,
            )
            return text

    # ── Chunking ──────────────────────────────────────────────────────────────

    @staticmethod
    def _adaptive_csv_chunk_params(n: int) -> tuple[int, int]:
        if n <= 50:   return n, 0
        if n <= 200:  return 50, 5
        if n <= 1000: return 100, 10
        return 200, 20

    def _chunk_csv_data(
        self, rows: list[dict], columns: list[dict],
        chunk_size: int | None = None, overlap: int | None = None,
    ) -> list[dict[str, Any]]:
        n = len(rows)
        if chunk_size is None or overlap is None:
            chunk_size, overlap = self._adaptive_csv_chunk_params(n)
        if n == 0:
            return []
        chunks, step, idx, cid = [], max(1, chunk_size - overlap), 0, 0
        while idx < n:
            start = max(0, idx - (overlap if cid > 0 else 0))
            end   = min(n, idx + chunk_size)
            chunks.append({
                "chunk_id": cid, "start_idx": start, "end_idx": end,
                "rows": rows[start:end], "row_count": end - start,
                "columns": columns, "has_overlap": cid > 0,
                "overlap_size": overlap if cid > 0 else 0,
            })
            idx += step; cid += 1
            if step == 0: break
        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

    def _chunk_text(
        self, text: str, chunk_size_chars: int = 1500, overlap_chars: int = 200,
    ) -> list[dict[str, Any]]:
        if not text.strip():
            return []
        sentences = self._split_sentences(text)
        if not sentences:
            return []
        chunks, cid, si = [], 0, 0
        while si < len(sentences):
            chunk_sents: list[str] = []
            chunk_len = 0
            start_si  = si
            while si < len(sentences):
                s = sentences[si]
                if chunk_len + len(s) > chunk_size_chars and chunk_sents:
                    break
                chunk_sents.append(s); chunk_len += len(s) + 1; si += 1
            overlap_sents: list[str] = []
            overlap_len = 0
            for s in reversed(chunk_sents):
                if overlap_len + len(s) > overlap_chars and overlap_sents:
                    break
                overlap_sents.insert(0, s); overlap_len += len(s) + 1
            chunk_text = " ".join(chunk_sents)
            chunks.append({
                "chunk_id": cid, "start_sent_idx": start_si, "end_sent_idx": si,
                "text": chunk_text, "char_count": len(chunk_text),
                "sentence_count": len(chunk_sents), "has_overlap": cid > 0,
                "overlap_size": overlap_len if cid > 0 else 0,
            })
            cid += 1
            if si < len(sentences) and overlap_sents:
                si -= len(overlap_sents)
        return chunks

    # ── Semantic richness ──────────────────────────────────────────────────────

    def _text_richness(self, chunk: dict) -> float:
        text = chunk.get("text", "")
        if not text:
            return 0.0
        words      = text.split()
        sentences  = [s for s in text.split(".") if s.strip()]
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        lower      = text.lower().split()
        vocab_div  = len(set(lower)) / max(1, len(lower))
        con_den    = sum(1 for w in lower if w and w[0].isupper()) / max(1, len(lower))
        return (
            min(1.0, len(text) / 3000.0)       * 0.25 +
            min(1.0, len(sentences) / 50.0)     * 0.25 +
            vocab_div                            * 0.20 +
            min(1.0, len(paragraphs) / 10.0)    * 0.15 +
            con_den                              * 0.15
        )

    def _csv_richness(self, chunk: dict) -> float:
        rows = chunk.get("rows", [])
        cols = chunk.get("columns", [])
        if not rows or not cols:
            return 0.0

        # Column diversity: how many distinct values per column on average
        diversity = sum(
            len({str(r.get(c.get("name", ""), "")) for r in rows if c.get("name", "") in r})
            / max(1, len(rows))
            for c in cols
        ) / max(1, len(cols))

        # Column richness: more columns → richer
        col_score = min(1.0, len(cols) / 8.0)

        # Row volume: more rows → richer
        row_score = min(1.0, len(rows) / 100.0)

        # Data completeness: penalise null/sentinel-heavy chunks
        null_penalty = 0.0
        for row in rows:
            nulls = sum(1 for v in row.values() if v is None or str(v).strip() == "")
            null_penalty += nulls / max(1, len(row))
        null_penalty = null_penalty / max(1, len(rows))   # avg null ratio per row
        completeness = max(0.0, 1.0 - null_penalty)

        return (
            col_score   * 0.30 +
            diversity   * 0.30 +
            row_score   * 0.20 +
            completeness * 0.20
        )

    # ── Q&A generation ────────────────────────────────────────────────────────

    @staticmethod
    def _lang_instruction(lang: str) -> str:
        labels = {"fr": "français", "en": "English", "ar": "العربية"}
        label = labels.get(lang, lang)
        return f"OUTPUT LANGUAGE: all Q&A must be written in {label}."

    def _generate_qa_for_csv_chunk(
        self, filename: str, chunk: dict, profile: dict,
        lang: str = "fr", user_context: str = "",
    ) -> list[QAPair]:
        # Prefer cleaned rows (sentinel values replaced, whitespace stripped)
        rows = chunk.get("cleaned_rows") or chunk.get("rows", [])
        if not rows:
            return []
        richness = self._csv_richness(chunk)
        # Minimum pairs scales with richness; no upper cap — prompt drives exhaustive coverage
        if richness < self._MIN_RICHNESS:
            min_qa = 1   # very sparse chunk: at least 1 pair
        else:
            min_qa = max(3, int(richness * 8))

        cid = chunk.get("chunk_id", 0)

        # Build column context from profile
        col_summaries = profile.get("column_summaries", [])
        col_context_lines = []
        for cs in col_summaries:
            parts = [f"  • {cs['name']} ({cs['type']}, null={cs['null_ratio']:.0%})"]
            if cs.get("range"):
                parts.append(f"range={cs['range']}, mean={cs.get('mean')}, std={cs.get('std')}")
            if cs.get("top_values"):
                parts.append(f"top values: {', '.join(str(v) for v in cs['top_values'][:5])}")
            col_context_lines.append(" | ".join(parts))
        col_context = "\n".join(col_context_lines) or "  (no column metadata)"

        # Quality flags
        qc  = profile.get("quality_checks", {})
        qc_notes: list[str] = []
        if qc.get("duplicate_row_ratio", 0) > 0.05:
            qc_notes.append(f"⚠ {qc['duplicate_row_ratio']:.0%} duplicate rows")
        if qc.get("high_null_columns"):
            qc_notes.append(f"⚠ high-null columns: {qc['high_null_columns']}")
        if qc.get("columns_with_outliers"):
            cols_out = [x["column"] for x in qc["columns_with_outliers"][:3]]
            qc_notes.append(f"⚠ outliers in: {cols_out}")
        qc_str = "\n".join(qc_notes) if qc_notes else "No major quality issues detected."

        # Format rows as compact table (limit to 4000 chars)
        rows_str = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))[:4000]

        prompt = f"""{self._lang_instruction(lang)}
You are an expert data analyst generating Q&A pairs for LLM fine-tuning from a structured dataset.

=== DATASET: {filename} — Segment #{cid + 1} (richness={richness:.2f}) ===
{f'User goal: {user_context}' if user_context else ''}

COLUMN SCHEMA:
{col_context}

DATA QUALITY NOTES:
{qc_str}

DATA (cleaned — None = missing value):
{rows_str}

=== GENERATION RULES ===
Generate AT LEAST {min_qa} high-quality Q&A pairs — no upper limit. Cover ALL of these question types:
1. STATISTICAL  — averages, totals, ranges, distributions (cite real numbers from data)
2. COMPARATIVE  — differences/similarities between rows, groups, or categories
3. PATTERN      — trends, correlations, or relationships between columns
4. ANOMALY      — outliers, missing values, or surprising data points
5. DOMAIN       — what the data implies about the real-world subject
6. PREDICTIVE   — what value or category might be expected given other column values

COVERAGE RULE: Extract a Q&A pair for EVERY interesting pattern, value, comparison,
or insight visible in the data. Do not skip any rows, columns, or relationships.
If there are 15 distinct insights in the data, generate 15 different Q&A pairs.

DIVERSITY RULE: Each Q&A pair must cover a DIFFERENT piece of information.
Never generate two questions about the same metric or the same row — vary the content.

QUALITY RULES:
- Every answer must cite REAL values from the data (column names + actual values)
- Minimum 20 words per answer
- Never ask questions whose answer is just "yes" or "no"
- Never invent values not present in the data
- Questions must be self-contained (reader does not need to see the table to understand)

STRICT FORMAT (JSON array only, no other text):
[{{"question":"...","answer":"...","confidence":0.0}}]"""

        try:
            raw   = self.llm_client.generate_response(prompt)
            pairs = []
            for it in self._parse_qa_json(raw):
                if "question" not in it or "answer" not in it:
                    continue
                conf = float(it.get("confidence", 0.5))
                pairs.append(QAPair(
                    question=it["question"],
                    answer=it["answer"],
                    source_file=f"{filename} (seg {cid + 1}, richness:{richness:.2f})",
                    confidence=conf if 0.0 <= conf <= 1.0 else 0.5,
                ))
            return self._filter_qa_pairs(pairs, f"{filename}:chunk{cid}")
        except Exception as exc:
            logger.error("csv_qa_failed file=%s chunk=%d error=%s", filename, cid, exc)
            return []

    def _generate_qa_for_text_chunk(
        self, filename: str, chunk: dict,
        lang: str = "fr", user_context: str = "",
    ) -> list[QAPair]:
        text = chunk.get("text", "")
        cid  = chunk.get("chunk_id", 0)
        if not text.strip():
            return []
        richness = self._text_richness(chunk)
        # Minimum pairs scales with richness; no upper cap — prompt drives exhaustive coverage
        if richness < self._MIN_RICHNESS:
            min_qa = 1   # very sparse (short OCR caption): at least 1 pair
        else:
            min_qa = max(3, int(richness * 8))
        prompt = f"""{self._lang_instruction(lang)}
You are an expert Q&A generator for LLM fine-tuning.
File: {filename} | Segment #{cid + 1} | Richness: {richness:.2f}
{f'User goal: {user_context}' if user_context else ''}

TEXT:
---
{text}
---

=== GENERATION RULES ===
Generate AT LEAST {min_qa} Q&A pairs EXCLUSIVELY from this text.
There is NO upper limit — if the content has 20 distinct concepts, generate 20 pairs.

COVERAGE RULE: You MUST extract a Q&A pair for EVERY distinct concept, fact, name,
date, number, claim, argument, phase, tool, step, or conclusion present in the text.
Do NOT skip any information, even if it seems minor. Every piece of content is valuable.

DIVERSITY RULE: Each Q&A pair must target a DIFFERENT piece of information.
Never generate two questions about the same fact, even if worded differently.
Count the distinct concepts in the text — generate exactly that many Q&A pairs.

QUALITY RULES:
- Every answer must be ≥15 words and cite specific content from the text
- No vague answers (yes/no, "it depends", "not mentioned")
- Questions must be self-contained (reader does not need to see the original text)

STRICT FORMAT (JSON array only, no other text):
[{{"question":"...","answer":"...","confidence":0.0}}]"""
        try:
            raw = self.llm_client.generate_response(prompt)
            pairs = []
            for it in self._parse_qa_json(raw):
                if "question" not in it or "answer" not in it:
                    continue
                c = float(it.get("confidence", 0.5))
                pairs.append(QAPair(
                    question=it["question"], answer=it["answer"],
                    source_file=f"{filename} (seg {cid+1})",
                    confidence=c if 0 <= c <= 1 else 0.5,
                ))
            return self._filter_qa_pairs(pairs, f"{filename}:chunk{cid}")
        except Exception as exc:
            logger.error("text_qa_failed file=%s chunk=%d error=%s", filename, cid, exc)
            return []

    # ── Q&A JSON helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _sanitize_json_string(raw: str) -> str:
        """Remove bare control characters that make json.loads fail.

        Some models embed literal newlines / tabs inside JSON string values.
        This replaces them with their escaped equivalents so the JSON is valid.
        """
        # Replace unescaped control chars inside what looks like a JSON array
        # Keep \n, \t, \r that are already escaped (i.e. preceded by \)
        result = []
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch == '\\' and i + 1 < len(raw):
                # already-escaped sequence — keep as-is
                result.append(ch)
                result.append(raw[i + 1])
                i += 2
                continue
            if ch == '\n':
                result.append('\\n')
            elif ch == '\r':
                result.append('\\r')
            elif ch == '\t':
                result.append('\\t')
            elif ord(ch) < 0x20:
                # other control chars — drop them
                pass
            else:
                result.append(ch)
            i += 1
        return "".join(result)

    def _parse_qa_json(self, raw: str) -> list[dict]:
        """Extract and parse the first JSON array from a model response.

        Handles:
        - Markdown code fences
        - Bare control characters inside string values
        - Single-quote fallback
        """
        cleaned = re.sub(r"```(?:json)?", "", raw).strip()
        m = re.search(r"\[[\s\S]*\]", cleaned)
        if not m:
            return []
        json_str = m.group(0)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(self._sanitize_json_string(json_str))
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(json_str.replace("'", '"'))
        except json.JSONDecodeError:
            return []

    # ── Q&A filtering & dedup ─────────────────────────────────────────────────

    def _sig_words(self, text: str) -> set[str]:
        return {w for w in re.findall(r'\b\w+\b', text.lower())
                if len(w) > 3 and w not in self._STOPWORDS}

    def _is_vague(self, answer: str) -> bool:
        s = answer.strip().rstrip(".!?").lower()
        return len(s.split()) < 5 or s in self._VAGUE_ANSWERS

    def _is_paraphrase(self, q: str, a: str) -> bool:
        aw = self._sig_words(a)
        return not aw or len(aw - self._sig_words(q)) / len(aw) < 0.40

    def _filter_qa_pairs(self, pairs: list[QAPair], src: str) -> list[QAPair]:
        kept = [p for p in pairs
                if not self._is_vague(p.answer) and not self._is_paraphrase(p.question, p.answer)]
        removed = len(pairs) - len(kept)
        if removed:
            logger.info("qa_filter [%s]: removed=%d kept=%d", src, removed, len(kept))
        return kept

    def _deduplicate_qa_pairs(self, pairs: list[QAPair]) -> list[QAPair]:
        seen_exact: set[str]       = set()
        seen_prefix: set[str]      = set()
        seen_sig: list[set[str]]   = []
        unique: list[QAPair]       = []
        for pair in pairs:
            norm = re.sub(r"[^\w\s]", "", pair.question.lower()).strip()
            if norm in seen_exact:
                continue
            prefix = norm[:60]
            if len(prefix) >= 30 and prefix in seen_prefix:
                continue
            sig = self._sig_words(pair.question)
            if sig and any(
                len(sig & ex) / max(len(sig | ex), 1) > 0.60
                for ex in seen_sig
            ):
                continue
            seen_exact.add(norm); seen_prefix.add(prefix); seen_sig.append(sig)
            unique.append(pair)
        removed = len(pairs) - len(unique)
        if removed:
            logger.info("qa_dedup: %d → %d (%d removed)", len(pairs), len(unique), removed)
        return unique

    # ── LLM judge / refinement ─────────────────────────────────────────────────

    def _evaluate_qa_batch(self, pairs: list[QAPair]) -> list[float]:
        if not pairs:
            return []
        results: list[float] = []
        for i in range(0, len(pairs), self._LLM_EVAL_BATCH):
            batch = pairs[i : i + self._LLM_EVAL_BATCH]
            numbered = "\n".join(
                f"{j+1}. Q: {p.question}\n   A: {p.answer}"
                for j, p in enumerate(batch)
            )
            prompt = (
                f"Score each Q&A pair 0.0–1.0 for LLM fine-tuning quality.\n"
                f"Return ONLY a JSON array of {len(batch)} floats.\n\nPAIRS:\n{numbered}"
            )
            try:
                raw = self.llm_client.generate_response(prompt)
                m = re.search(r"\[[\s\S]*?\]", raw)
                if m:
                    for s in json.loads(m.group(0)):
                        results.append(float(s) if isinstance(s, (int, float)) else 0.5)
                else:
                    results.extend([0.5] * len(batch))
            except Exception:
                results.extend([0.5] * len(batch))
        return results

    def _refine_qa_pair(self, pair: QAPair, score: float) -> QAPair | None:
        prompt = (
            f"Improve this Q&A pair (score {score:.2f}/1.0). "
            "Answer must be specific, ≥20 words, add new info.\n"
            f"Q: {pair.question}\nA: {pair.answer}\n"
            'Return ONLY JSON: {"question":"...","answer":"..."}'
        )
        try:
            raw = self.llm_client.generate_response(prompt)
            m = re.search(r"\{[\s\S]*?\}", raw)
            if not m:
                return None
            data = json.loads(m.group(0))
            if "question" not in data or "answer" not in data:
                return None
            return QAPair(
                question=data["question"], answer=data["answer"],
                source_file=pair.source_file + " [refined]",
                confidence=min(1.0, pair.confidence + 0.15),
            )
        except Exception:
            return None

    def _evaluate_and_refine(self, pairs: list[QAPair]) -> list[QAPair]:
        if not pairs:
            return pairs
        scores = self._evaluate_qa_batch(pairs)
        if len(scores) != len(pairs):
            return pairs
        kept: list[QAPair] = []
        for pair, score in zip(pairs, scores):
            if score >= self._SCORE_REFINE:
                kept.append(pair)
            elif score >= self._SCORE_DISCARD:
                refined = self._refine_qa_pair(pair, score)
                if (
                    refined
                    and not self._is_vague(refined.answer)
                    and not self._is_paraphrase(refined.question, refined.answer)
                ):
                    kept.append(refined)
            # else: discard
        logger.info(
            "qa_eval_refine total=%d kept=%d discarded=%d",
            len(pairs), len(kept), len(pairs) - len(kept),
        )
        return kept

    # ── Embedding dedup ───────────────────────────────────────────────────────

    def _get_sentence_model(self):
        if not _ST_AVAILABLE:
            return None
        if self._sentence_model is None:
            try:
                self._sentence_model = SentenceTransformer(self.settings.embedding_model)
            except Exception as exc:
                logger.warning("sentence_model_load_failed: %s", exc)
        return self._sentence_model

    def _semantic_dedup_embeddings(
        self, pairs: list[QAPair], threshold: float | None = None,
    ) -> list[QAPair]:
        if threshold is None:
            threshold = self._EMBED_SIM_THRESH
        if len(pairs) < 2:
            return pairs
        model = self._get_sentence_model()
        if model is None:
            return pairs
        try:
            questions  = [p.question for p in pairs]
            embeddings = np.array(
                model.encode(questions, convert_to_tensor=False, show_progress_bar=False),
                dtype=np.float32,
            )
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings /= np.maximum(norms, 1e-9)
            sim  = embeddings @ embeddings.T
            keep = [True] * len(pairs)
            for i in range(len(pairs)):
                if not keep[i]:
                    continue
                for j in range(i + 1, len(pairs)):
                    if keep[j] and sim[i, j] >= threshold:
                        keep[j] = False
            unique  = [p for p, k in zip(pairs, keep) if k]
            removed = len(pairs) - len(unique)
            if removed:
                logger.info("embed_dedup %d → %d (%d removed)", len(pairs), len(unique), removed)
            return unique
        except Exception as exc:
            logger.warning("embed_dedup_failed: %s", exc)
            return pairs