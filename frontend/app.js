// ── State ─────────────────────────────────────────────────────────────────────
const state = { files: [], result: null };

// Minimum Q&A pairs recommended for fine-tuning
const MIN_QA_FOR_FINETUNING = 200;

// ── Placeholder text per task type ────────────────────────────────────────────
const TASK_PLACEHOLDERS = {
  "":                      "Example: Classify customer reviews as positive or negative using the 'review_text' column…",
  "text-classification":   "Example: Classify support tickets as urgent, normal, or low priority based on the 'message' column.",
  "question-answering":    "Example: Create a chatbot that answers questions about Deep Agents and Claude architecture.",
  "summarization":         "Example: Summarize technical articles into a 3-sentence abstract for a developer audience.",
  "named-entity-recognition": "Example: Extract person names, organizations, and locations from news articles.",
  "sentiment-analysis":    "Example: Classify product reviews as positive, negative, or neutral using the 'review_text' column.",
  "translation":           "Example: Translate customer support messages from French to English while preserving tone.",
  "code-generation":       "Example: Generate Python functions from natural language descriptions of the task.",
  "instruction-following": "Example: Follow user instructions to rewrite, summarize, or transform text passages.",
  "other":                 "Describe your task in detail — what input does the model receive and what output is expected?",
};

// ── DOM refs ──────────────────────────────────────────────────────────────────
const dropZone            = document.getElementById("dropZone");
const fileInput           = document.getElementById("fileInput");
const runBtn              = document.getElementById("runBtn");
const queueList           = document.getElementById("queueList");
const globalStatus        = document.getElementById("globalStatus");
const userPrompt          = document.getElementById("userPrompt");
const taskType            = document.getElementById("taskType");
const domainField         = document.getElementById("domainField");
const outputLang          = document.getElementById("outputLang");
const targetColumn        = document.getElementById("targetColumn");
const targetColumnRow     = document.getElementById("targetColumnRow");
const responseTone        = document.getElementById("responseTone");
const responseLength      = document.getElementById("responseLength");

const stepperPanel        = document.getElementById("stepperPanel");
const profilingSection    = document.getElementById("profilingSection");
const qaSection           = document.getElementById("qaSection");
const feasibilitySection  = document.getElementById("feasibilitySection");
const jsonSection         = document.getElementById("jsonSection");
const volumeWarningSection    = document.getElementById("volumeWarningSection");
const coherenceWarningSection = document.getElementById("coherenceWarningSection");

// ── Helpers ───────────────────────────────────────────────────────────────────
function escapeHtml(t) {
  return String(t).replace(/[&<>"']/g, c =>
    ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;" }[c]));
}

function card(label, value, color) {
  const style = color ? `style="color:${color}"` : "";
  return `<div class="card"><div class="k">${label}</div><div class="v" ${style}>${value}</div></div>`;
}

function setStep(n, state) {
  const el = document.getElementById(`step${n}`);
  if (!el) return;
  el.className = `step step-${state}`;
}

function setStatus(kind, msg) {
  globalStatus.textContent = msg;
  globalStatus.className = `status-bar status-${kind}`;
}

// ── Dynamic placeholder by task type ─────────────────────────────────────────
taskType.addEventListener("change", () => {
  userPrompt.placeholder = TASK_PLACEHOLDERS[taskType.value] || TASK_PLACEHOLDERS[""];
});

// ── Show / hide target column row based on uploaded file types ────────────────
function updateTargetColumnVisibility() {
  const hasCsv = state.files.some(f => f.kind === "csv");
  targetColumnRow.style.display = hasCsv ? "" : "none";
}

// ── File queue ────────────────────────────────────────────────────────────────
function fileKind(name) {
  const ext = name.split(".").pop().toLowerCase();
  if (["xlsx","xls","xlsm"].includes(ext)) return "excel";
  return ["csv","pdf","txt"].includes(ext) ? ext : "other";
}

function renderQueue() {
  queueList.innerHTML = state.files.map(f => `
    <div class="queue-item">
      <span class="badge">${f.kind.toUpperCase()}</span>
      <strong>${escapeHtml(f.file.name)}</strong>
      <span class="dim">${Math.round(f.file.size / 1024)} KB</span>
    </div>`).join("");
  runBtn.disabled = state.files.length === 0;
  updateTargetColumnVisibility();
}

function addFiles(list) {
  Array.from(list).forEach(f => state.files.push({ file: f, kind: fileKind(f.name) }));
  renderQueue();
}

["dragenter","dragover"].forEach(ev =>
  dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.add("drag-over"); }));
["dragleave","drop"].forEach(ev =>
  dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.remove("drag-over"); }));
dropZone.addEventListener("drop",    e => addFiles(e.dataTransfer.files));
fileInput.addEventListener("change", e => addFiles(e.target.files));

// ── Coherence warning ─────────────────────────────────────────────────────────
function showCoherenceWarning(coherence) {
  if (!coherence) return;
  const score     = coherence.coherence_score ?? 1.0;
  const isBlocked = !coherence.coherent || score < 0.6;
  const isWarn    = !isBlocked && score < 0.8;

  coherenceWarningSection.hidden = !(isBlocked || isWarn);
  if (coherenceWarningSection.hidden) return;

  // Adjust colours for warning vs blocked
  if (isWarn) {
    coherenceWarningSection.style.borderColor = "#bc7a0c";
    coherenceWarningSection.style.background  = "#fef9ee";
    coherenceWarningSection.querySelector(".eyebrow").textContent = "Dataset Coherence — WARNING";
    coherenceWarningSection.querySelector(".eyebrow").style.color = "#6a4400";
    coherenceWarningSection.querySelector("h3").style.color = "#6a4400";
    coherenceWarningSection.querySelector("p:last-child").style.color = "#6a4400";
  }

  const domainPerFile = coherence.domain_per_file || {};
  const conflicting   = coherence.conflicting_files || [];
  const dominant      = coherence.dominant_domain || "—";

  document.getElementById("coherenceTitle").textContent =
    isBlocked
      ? `Incoherent dataset — score ${(score * 100).toFixed(0)}% — Q&A generation was stopped`
      : `Moderate coherence — score ${(score * 100).toFixed(0)}% — results may vary`;

  document.getElementById("coherenceReason").textContent =
    coherence.reason || "";

  const domainLines = Object.entries(domainPerFile).map(([file, domain]) => {
    const isConflict = conflicting.includes(file);
    const icon = isConflict ? "&#10060;" : "&#9989;";
    return `<div style="margin:3px 0">${icon} <strong>${escapeHtml(file)}</strong>
            — ${escapeHtml(String(domain))}
            ${isConflict ? '<span style="color:#c0392b;font-weight:600"> (does not match dominant domain)</span>' : ''}
            </div>`;
  });

  document.getElementById("coherenceDomains").innerHTML = `
    <div style="background:#fff;border:1px solid #e0b0b0;border-radius:6px;padding:10px">
      <div style="margin-bottom:6px">
        <strong>Dominant domain:</strong> ${escapeHtml(dominant)}
      </div>
      ${domainLines.join("")}
    </div>`;
}

// ── Sufficiency report ────────────────────────────────────────────────────────
const sufficiencySection = document.getElementById("sufficiencySection");

function scoreColor(score) {
  if (score >= 0.75) return "#166534";   // green
  if (score >= 0.55) return "#b45309";   // amber
  return "#c0392b";                      // red
}

const VERDICT_CONFIG = {
  insufficient: { color: "#c0392b", bg: "#fdf2f2", label: "Insufficient",  icon: "✗" },
  marginal:     { color: "#b45309", bg: "#fef9ee", label: "Marginal",       icon: "⚠" },
  good:         { color: "#166534", bg: "#f0fdf4", label: "Good",           icon: "✓" },
  excellent:    { color: "#1d4ed8", bg: "#eff6ff", label: "Excellent",      icon: "★" },
};

function renderSufficiency(dataset) {
  if (!dataset || !dataset.sufficiency) { sufficiencySection.hidden = true; return; }
  const s   = dataset.sufficiency;
  const vol = s.volume || {};
  const div = s.diversity || {};
  const aq  = s.answer_quality || {};
  const cfg = VERDICT_CONFIG[s.verdict] || VERDICT_CONFIG.marginal;

  sufficiencySection.hidden = false;
  sufficiencySection.style.borderColor = cfg.color;
  sufficiencySection.style.background  = cfg.bg;

  // Top cards
  document.getElementById("sufficiencyCards").innerHTML = [
    card("Verdict",
      `<span style="color:${cfg.color};font-weight:700">${cfg.icon} ${cfg.label}</span>`),
    card("Sufficiency Score",
      `<span style="color:${scoreColor(s.score)}">${(s.score * 100).toFixed(0)}%</span>`),
    card("Pairs Generated",
      `${vol.count} <span class="dim" style="font-size:.75rem">/ ${vol.threshold_good} recommended</span>`),
    card("Question Diversity",
      `${div.covered_types || 0} / ${div.total_types || 8} types`),
    card("Long Answers",
      `${((aq.long_pct || 0) * 100).toFixed(0)}%`),
    card("Ready for Training",
      s.ready_for_training
        ? '<span style="color:#166534;font-weight:700">Yes</span>'
        : '<span style="color:#c0392b;font-weight:700">Not yet</span>'),
  ].join("");

  // Volume bar
  const pct_good  = Math.min(100, (vol.count / Math.max(1, vol.threshold_good))  * 100);
  const pct_great = Math.min(100, (vol.count / Math.max(1, vol.threshold_great)) * 100);

  // Diversity bars
  const typeBars = Object.entries(div.type_counts || {}).map(([type, count]) => `
    <div style="display:flex;align-items:center;gap:8px;font-size:.8rem;margin-bottom:4px">
      <span style="width:110px;text-align:right;color:var(--ink-soft);text-transform:capitalize">${type.replace("_"," ")}</span>
      <div style="flex:1;background:#e5e7eb;border-radius:3px;height:8px">
        <div style="width:${Math.min(100, count * 10)}%;background:${count > 0 ? "#3b82f6" : "#e5e7eb"};height:8px;border-radius:3px"></div>
      </div>
      <span style="width:28px;color:${count > 0 ? "var(--ink)" : "var(--ink-soft)"}">${count}</span>
    </div>`).join("");

  // Recommendations
  const recs = (s.recommendations || []).map(r =>
    `<li style="margin-bottom:6px">${escapeHtml(r)}</li>`).join("") ||
    `<li style="color:#166534">No issues detected — dataset looks ready.</li>`;

  document.getElementById("sufficiencyDetails").innerHTML = `
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:18px">

      <div>
        <p class="eyebrow" style="margin-bottom:8px">Volume</p>
        <div style="font-size:.82rem;color:var(--ink-soft);margin-bottom:6px">
          ${vol.count} pairs &nbsp;|&nbsp;
          min <strong>${vol.threshold_min}</strong> &nbsp;
          good <strong>${vol.threshold_good}</strong> &nbsp;
          great <strong>${vol.threshold_great}</strong>
        </div>
        <div style="background:#e5e7eb;border-radius:4px;height:12px;position:relative;overflow:hidden">
          <div style="position:absolute;left:0;top:0;height:100%;width:${pct_good.toFixed(1)}%;
            background:${pct_good >= 100 ? "#166534" : pct_good >= 50 ? "#b45309" : "#c0392b"};
            border-radius:4px;transition:width .4s"></div>
        </div>
        <div style="font-size:.75rem;color:var(--ink-soft);margin-top:4px">
          ${pct_good.toFixed(0)}% of recommended · ${pct_great.toFixed(0)}% of great
        </div>
      </div>

      <div>
        <p class="eyebrow" style="margin-bottom:8px">Answer Length Distribution</p>
        <div style="font-size:.82rem;display:flex;gap:16px">
          <span style="color:#c0392b">Short (&lt;20w): ${((aq.short_pct||0)*100).toFixed(0)}%</span>
          <span style="color:#b45309">Medium: ${((aq.medium_pct||0)*100).toFixed(0)}%</span>
          <span style="color:#166534">Long (≥60w): ${((aq.long_pct||0)*100).toFixed(0)}%</span>
        </div>
        <div style="display:flex;height:12px;border-radius:4px;overflow:hidden;margin-top:6px">
          <div style="width:${((aq.short_pct||0)*100).toFixed(1)}%;background:#c0392b"></div>
          <div style="width:${((aq.medium_pct||0)*100).toFixed(1)}%;background:#f59e0b"></div>
          <div style="width:${((aq.long_pct||0)*100).toFixed(1)}%;background:#166534"></div>
        </div>
      </div>

    </div>

    <div style="margin-top:18px">
      <p class="eyebrow" style="margin-bottom:8px">Question Type Diversity</p>
      ${typeBars}
    </div>

    ${s.recommendations?.length ? `
    <div style="margin-top:18px;padding:12px 16px;background:rgba(0,0,0,.03);border-radius:8px">
      <p class="eyebrow" style="margin-bottom:8px;color:${cfg.color}">Recommendations</p>
      <ul style="margin:0;padding-left:18px;font-size:.85rem">${recs}</ul>
    </div>` : ""}`;
}

// ── Volume warning ────────────────────────────────────────────────────────────
function showVolumeWarning(pairsCount) {
  if (pairsCount >= MIN_QA_FOR_FINETUNING) {
    volumeWarningSection.hidden = true;
    return;
  }
  volumeWarningSection.hidden = false;
  document.getElementById("volumeWarningTitle").textContent =
    `Only ${pairsCount} Q&A pair${pairsCount !== 1 ? "s" : ""} generated — fine-tuning requires at least ${MIN_QA_FOR_FINETUNING}`;
  document.getElementById("volumeWarningMsg").textContent =
    pairsCount === 0
      ? "No pairs were generated. Check that your file contains readable text and try again."
      : `Add more source documents on the same topic to reach the minimum volume. `
      + `Current dataset covers approximately ${Math.round(pairsCount / MIN_QA_FOR_FINETUNING * 100)}% of the recommended minimum.`;
}

// ── Run pipeline ──────────────────────────────────────────────────────────────
runBtn.addEventListener("click", async () => {
  const basePrompt = userPrompt.value.trim();
  if (!state.files.length) return setStatus("warn", "Add at least one file first.");
  if (!basePrompt)          return setStatus("warn", "Enter a task description first.");

  // Enrich prompt with form metadata
  const parts = [basePrompt];
  if (taskType.value)     parts.push(`Task type: ${taskType.value}`);
  if (domainField.value)  parts.push(`Domain: ${domainField.value}`);
  if (targetColumn.value) parts.push(`Target column: ${targetColumn.value}`);
  if (responseTone.value) parts.push(`Tone: ${responseTone.value}`);
  if (responseLength.value) parts.push(`Response length: ${responseLength.value}`);
  state.enrichedPrompt = parts.join(" | ");

  // Reset visible sections
  [profilingSection, qaSection, feasibilitySection, jsonSection,
   volumeWarningSection, coherenceWarningSection, sufficiencySection,
   document.getElementById("orchTriggerSection")]
    .forEach(s => { if (s) s.hidden = true; });

  stepperPanel.hidden = false;
  [1,2,3,4].forEach(n => setStep(n, "pending"));
  runBtn.disabled = true;
  setStatus("info", "Running DataAgent — profiling, cleaning, Q&A generation…");
  setStep(1, "active"); setStep(2, "active"); setStep(3, "active");

  const fd = new FormData();
  fd.append("user_context",     state.enrichedPrompt);
  fd.append("tone",             responseTone.value || "conversational");
  fd.append("task_type",        taskType.value || "question-answering");
  if (outputLang.value) fd.append("output_lang", outputLang.value);
  state.files.forEach(f => fd.append("files", f.file));

  try {
    const res = await fetch("/api/v1/profiling/run", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(Array.isArray(err.detail)
        ? err.detail.map(e => e.msg).join(", ")
        : err.detail || "DataAgent failed");
    }

    const data = await res.json();
    state.profilingResult = data;

    const qaCount   = data.profiling_output?.total_qa_pairs_generated ?? 0;
    const coherence = data.coherence || {};
    const blocked   = coherence.coherent === false;

    setStep(1, "done"); setStep(2, "done");

    if (blocked) {
      // Coherence failed — pipeline stopped before Q&A generation
      setStep(3, "pending");
      setStatus("error",
        `Dataset blocked — incoherent files (coherence score: ${
          ((coherence.coherence_score ?? 0) * 100).toFixed(0)}%). No Q&A generated.`);
    } else {
      setStep(3, "done");
      setStatus("ok", `DataAgent complete — ${qaCount} Q&A pairs generated`);
    }

    // Always show coherence section (warning or blocked)
    showCoherenceWarning(coherence);

    const ps = buildProfilingSummary(data);
    state.profilingSummary = ps;
    renderProfiling(ps);
    if (!blocked) {
      renderQA(ps);
      showVolumeWarning(qaCount);
      renderSufficiency(data.dataset || null);
      document.getElementById("orchTriggerSection").hidden = false;
    }
    renderJson({ profiling: ps });

  } catch (err) {
    setStatus("error", `Error: ${err.message}`);
    [1,2,3].forEach(n => setStep(n, "pending"));
  } finally {
    runBtn.disabled = false;
  }
});

// ── Step 2: Orchestrator (on demand) ─────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  const orchBtn    = document.getElementById("orchBtn");
  const orchStatus = document.getElementById("orchStatus");
  if (!orchBtn) return;

  // Hide target column initially if no CSV
  updateTargetColumnVisibility();

  orchBtn.addEventListener("click", async () => {
    if (!state.files.length || !state.enrichedPrompt) return;

    orchBtn.disabled = true;
    orchStatus.textContent = "Running Orchestrator — feasibility analysis…";
    orchStatus.className = "status-bar status-info";
    setStep(4, "active");

    const fd = new FormData();
    fd.append("user_prompt", state.enrichedPrompt);
    if (outputLang.value) fd.append("output_lang", outputLang.value);
    state.files.forEach(f => fd.append("files", f.file));

    try {
      const res = await fetch("/api/v1/orchestrator/run", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(Array.isArray(err.detail)
          ? err.detail.map(e => e.msg).join(", ")
          : err.detail || "Orchestrator failed");
      }

      const data = await res.json();
      state.orchResult = data;
      setStep(4, "done");

      const feasStatus  = data.feasibility?.status;
      const statusLabel = {
        go:       "✅ GO",
        warning:  "⚠️ WARNING",
        blocked:  "🚫 BLOCKED",
        redirect: "↩️ REDIRECT",
      }[feasStatus] || feasStatus;

      orchStatus.textContent = `Feasibility: ${statusLabel}`;
      orchStatus.className   = `status-bar status-${
        feasStatus === "blocked"  ? "error" :
        feasStatus === "warning"  ? "warn"  : "ok"
      }`;

      renderFeasibility(data);
      renderJson({ profiling: state.profilingSummary, orchestrator: data });

    } catch (err) {
      setStep(4, "pending");
      orchStatus.textContent = `Error: ${err.message}`;
      orchStatus.className   = "status-bar status-error";
    } finally {
      orchBtn.disabled = false;
    }
  });
});

// ── Build profiling summary from raw DataAgent output ────────────────────────
function buildProfilingSummary(data) {
  const po      = data.profiling_output || {};
  const profile = data.artifacts?.["profile.json"] || {};
  const perFile = profile.per_file || [];

  const perFileSummaries = perFile.map(fp => {
    const meta    = fp.metadata || {};
    const prof    = fp.profile  || {};
    const quality = prof.quality_checks || {};
    const tr      = quality.training_readiness || {};
    const entry   = {
      filename:           meta.filename,
      file_kind:          meta.file_kind,
      status:             meta.status,
      size_bytes:         meta.size_bytes,
      semantic_summary:   fp.semantic_summary || "",
      warnings:           fp.warnings || [],
      risk_flags:         fp.risk_flags || [],
      detected_language:  meta.detected_language || tr.language,
      training_readiness: tr,
      cleaning:           prof.cleaning,
    };
    if (meta.file_kind === "csv") {
      const pm = prof.metadata     || {};
      const qc = prof.quality_checks || {};
      entry.csv_stats = {
        row_count:                  pm.row_count,
        column_count:               pm.column_count,
        duplicate_row_ratio:        qc.duplicate_row_ratio,
        high_null_columns:          qc.high_null_columns || [],
        possible_target_candidates: qc.possible_target_candidates || [],
        columns:                    (prof.columns || []).slice(0, 30),
      };
    } else {
      const pm = prof.metadata || {};
      entry.text_stats = {
        word_count:        pm.word_count,
        line_count:        pm.line_count,
        character_count:   pm.character_count,
        page_count:        pm.page_count,
        garbled_ratio:     quality.garbled_ratio,
        boilerplate_ratio: quality.boilerplate_ratio,
      };
    }
    return entry;
  });

  return {
    job_id:                data.job_id,
    status:                data.status,
    total_qa_pairs:        po.total_qa_pairs_generated || 0,
    qa_pairs:              (po.qa_pairs || []).slice(0, 100),
    data_cleaning_summary: po.data_cleaning_summary || "",
    cleaned_data_metadata: po.cleaned_data_metadata,
    per_file:              perFileSummaries,
    merged_summary:        profile.merged_summary || {},
    semantic_summary:      profile.semantic_summary || "",
  };
}

// ── Profiling results ─────────────────────────────────────────────────────────
function renderProfiling(ps) {
  if (!ps) return;
  profilingSection.hidden = false;

  const merged = ps.merged_summary || {};
  document.getElementById("profilingCards").innerHTML = [
    card("Files",      ps.per_file?.length ?? "—"),
    card("Status",     ps.status ?? "—"),
    card("CSV Rows",   merged.total_rows_csv ?? "—"),
    card("CSV Cols",   merged.total_columns_csv ?? "—"),
    card("Q&A Pairs",  ps.total_qa_pairs ?? "—"),
    card("Risks",      merged.top_risk_flags?.length ?? 0,
      merged.top_risk_flags?.length ? "var(--err)" : null),
  ].join("");

  const tabControls = document.getElementById("tabControls");
  const tabContent  = document.getElementById("tabContent");

  const tabs = [
    { key: "merged", label: "Merged Summary", render: () => mergedMarkup(ps) },
    ...(ps.per_file || []).map((fp, i) => ({
      key: `file-${i}`, label: fp.filename, render: () => fileMarkup(fp),
    })),
  ];

  tabControls.innerHTML = "";
  tabs.forEach((tab, i) => {
    const btn = document.createElement("button");
    btn.textContent = tab.label;
    btn.className   = i === 0 ? "active" : "";
    btn.onclick = () => {
      tabControls.querySelectorAll("button").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      tabContent.innerHTML = tab.render();
    };
    tabControls.appendChild(btn);
  });
  tabContent.innerHTML = tabs[0].render();
}

function mergedMarkup(ps) {
  const merged = ps.merged_summary || {};
  return `
    <h3>Global Summary</h3>
    <div class="merged-grid">
      <div class="merged-card"><span>Total Documents</span><strong>${merged.total_documents ?? "—"}</strong></div>
      <div class="merged-card"><span>CSV Rows</span><strong>${merged.total_rows_csv ?? "—"}</strong></div>
      <div class="merged-card"><span>CSV Columns</span><strong>${merged.total_columns_csv ?? "—"}</strong></div>
      <div class="merged-card"><span>Top Risks</span><strong>${merged.top_risk_flags?.length ?? 0}</strong></div>
    </div>
    <p class="merged-semantic">${escapeHtml(ps.semantic_summary || "")}</p>
    ${merged.top_risk_flags?.length ? `
      <p><strong>Risk flags:</strong>
        ${merged.top_risk_flags.map(f => `<span class="risk-tag">${escapeHtml(f)}</span>`).join(" ")}
      </p>` : ""}
    ${merged.warnings?.length ? `
      <p><strong>Warnings:</strong> ${escapeHtml(merged.warnings.slice(0,8).join(", "))}
        ${merged.warnings.length > 8
          ? `<span class="dim"> +${merged.warnings.length - 8} more</span>` : ""}
      </p>` : ""}
  `;
}

function fileMarkup(fp) {
  const tr  = fp.training_readiness || {};
  const cl  = fp.cleaning           || {};
  const suitColor = suitabilityColor(tr.training_suitability);

  let statsHtml = "";
  if (fp.file_kind === "csv" && fp.csv_stats) {
    const cs = fp.csv_stats;
    statsHtml = `
      <div class="info-grid">
        <div class="info-row"><span>Rows</span><strong>${cs.row_count ?? "—"}</strong></div>
        <div class="info-row"><span>Columns</span><strong>${cs.column_count ?? "—"}</strong></div>
        <div class="info-row"><span>Duplicate ratio</span><strong>${pct(cs.duplicate_row_ratio)}</strong></div>
        <div class="info-row"><span>High-null cols</span><strong>${cs.high_null_columns?.join(", ") || "none"}</strong></div>
        <div class="info-row"><span>Target candidates</span><strong>${cs.possible_target_candidates?.join(", ") || "—"}</strong></div>
      </div>
      ${cs.columns?.length ? `
        <table style="margin-top:10px">
          <thead>
            <tr><th>Column</th><th>Type</th><th>Null %</th><th>Unique %</th><th>Outliers</th></tr>
          </thead>
          <tbody>
            ${cs.columns.slice(0,20).map(c => `
              <tr>
                <td>${escapeHtml(c.name)}</td>
                <td><code>${escapeHtml(c.inferred_type)}</code></td>
                <td>${pct(c.null_ratio)}</td>
                <td>${pct(c.unique_ratio)}</td>
                <td>${c.outlier_count ?? "—"}</td>
              </tr>`).join("")}
          </tbody>
        </table>` : ""}`;
  } else if (fp.text_stats) {
    const ts = fp.text_stats;
    statsHtml = `
      <div class="info-grid">
        <div class="info-row"><span>Words</span><strong>${ts.word_count ?? "—"}</strong></div>
        <div class="info-row"><span>Lines</span><strong>${ts.line_count ?? "—"}</strong></div>
        ${ts.page_count ? `<div class="info-row"><span>Pages</span><strong>${ts.page_count}</strong></div>` : ""}
        <div class="info-row"><span>Garbled ratio</span><strong>${pct(ts.garbled_ratio)}</strong></div>
        <div class="info-row"><span>Boilerplate ratio</span><strong>${pct(ts.boilerplate_ratio)}</strong></div>
      </div>`;
  }

  const cleaningHtml = cl.removed_chars != null ? `
    <div class="cleaning-box">
      <span class="eyebrow" style="font-size:0.72rem">Phase 2 — Cleaning</span>
      <div class="info-grid" style="margin-top:6px">
        <div class="info-row"><span>Original chars</span><strong>${cl.original_chars?.toLocaleString()}</strong></div>
        <div class="info-row"><span>Cleaned chars</span><strong>${cl.cleaned_chars?.toLocaleString()}</strong></div>
        <div class="info-row"><span>Removed</span><strong>${cl.removed_chars?.toLocaleString()} (${pct(cl.cleanup_ratio)})</strong></div>
      </div>
    </div>` : "";

  const readinessHtml = Object.keys(tr).length ? `
    <div class="readiness-box">
      <div class="readiness-header">
        <span class="eyebrow" style="font-size:0.72rem">Training Readiness</span>
        <span class="readiness-score" style="background:${suitColor}">
          ${tr.training_suitability != null
            ? (tr.training_suitability * 100).toFixed(0) + "%" : "—"}
        </span>
      </div>
      <div class="info-grid" style="margin-top:8px">
        <div class="info-row"><span>Language</span><strong>${escapeHtml(tr.language || fp.detected_language || "—")}</strong></div>
        <div class="info-row"><span>Sentences</span><strong>${tr.sentence_count ?? "—"}</strong></div>
        <div class="info-row"><span>Avg sentence length</span><strong>${tr.avg_sentence_length ?? "—"} words</strong></div>
        <div class="info-row"><span>Lexical diversity</span><strong>${pct(tr.lexical_diversity)}</strong></div>
        <div class="info-row"><span>Short fragment ratio</span><strong>${pct(tr.short_sentence_ratio)}</strong></div>
      </div>
      ${tr.suitability_warnings?.length ? `
        <div style="margin-top:8px">
          ${tr.suitability_warnings.map(w =>
            `<span class="risk-tag">${escapeHtml(w)}</span>`).join(" ")}
        </div>` : ""}
    </div>` : "";

  return `
    <div style="display:grid;gap:12px">
      <div class="section-header" style="margin-bottom:0">
        <div>
          <h3 style="margin:0">${escapeHtml(fp.filename)}</h3>
          <span class="badge">${(fp.file_kind || "").toUpperCase()}</span>
          ${fp.detected_language
            ? `<span class="lang-badge">${fp.detected_language.toUpperCase()}</span>` : ""}
        </div>
        <span class="status-pill ${fp.status}">${fp.status}</span>
      </div>
      ${fp.semantic_summary
        ? `<p class="merged-semantic">${escapeHtml(fp.semantic_summary)}</p>` : ""}
      ${readinessHtml}
      ${cleaningHtml}
      ${statsHtml}
      ${fp.warnings?.length
        ? `<p class="dim" style="font-size:0.82rem"><strong>Warnings:</strong>
           ${escapeHtml(fp.warnings.slice(0,6).join(", "))}</p>` : ""}
      ${fp.risk_flags?.length
        ? `<p style="font-size:0.82rem">
           ${fp.risk_flags.map(r => `<span class="risk-tag">${escapeHtml(r)}</span>`).join(" ")}
           </p>` : ""}
    </div>`;
}

function suitabilityColor(score) {
  if (score == null) return "#aaa";
  if (score >= 0.7)  return "var(--ok)";
  if (score >= 0.4)  return "var(--warn)";
  return "var(--err)";
}

function pct(v) {
  if (v == null) return "—";
  return (v * 100).toFixed(1) + "%";
}

// ── Q&A section ───────────────────────────────────────────────────────────────
function renderQA(ps) {
  if (!ps || !ps.qa_pairs?.length) return;
  qaSection.hidden = false;

  document.getElementById("qaCounter").textContent = `${ps.total_qa_pairs} pairs`;

  const meta    = ps.cleaned_data_metadata;
  const statsEl = document.getElementById("cleaningStats");
  if (meta) {
    statsEl.innerHTML = `
      <div class="cleaning-stats">
        <span class="eyebrow" style="font-size:0.72rem">Data Cleaning Summary</span>
        <p style="margin:4px 0 8px;font-size:0.85rem;color:var(--ink-soft)">
          ${escapeHtml(ps.data_cleaning_summary || "")}
        </p>
        <div class="stats-grid">
          ${[
            ["Original",           meta.original_row_count],
            ["Cleaned",            meta.cleaned_row_count],
            ["Removed",            meta.rows_removed],
            ["Nulls Filled",       meta.null_values_filled],
            ["Duplicates Removed", meta.duplicates_removed],
            ["Quality Score",      meta.quality_improvement_score != null
              ? (meta.quality_improvement_score * 100).toFixed(1) + "%" : "—"],
          ].map(([l,v]) => `
            <div class="stat-card">
              <span class="stat-label">${l}</span>
              <span class="stat-value">${v}</span>
            </div>`).join("")}
        </div>
      </div>`;
  }

  // Group pairs by source file
  const groups = {};
  ps.qa_pairs.forEach(qa => {
    const key = qa.source_file || "unknown";
    (groups[key] = groups[key] || []).push(qa);
  });

  document.getElementById("qaContainer").innerHTML =
    Object.entries(groups).map(([src, pairs]) => `
      <div class="qa-file-group">
        <div class="qa-file-header">
          <span class="qa-file-name">${escapeHtml(src)}</span>
          <span class="qa-file-count">${pairs.length} pairs</span>
        </div>
        <div class="qa-pairs-list">
          ${pairs.map((qa, i) => `
            <div class="qa-pair">
              <div class="qa-pair-number">Q${i+1}</div>
              <div class="qa-pair-content">
                <div class="qa-question">
                  <strong>Question</strong>
                  <p>${escapeHtml(qa.question)}</p>
                </div>
                <div class="qa-answer">
                  <strong>Answer</strong>
                  <p>${escapeHtml(qa.answer)}</p>
                </div>
                <div class="qa-confidence">
                  Confidence: <strong>${(qa.confidence * 100).toFixed(0)}%</strong>
                </div>
              </div>
            </div>`).join("")}
        </div>
      </div>`).join("");
}

// ── Feasibility ───────────────────────────────────────────────────────────────
function renderFeasibility(data) {
  feasibilitySection.hidden = false;
  const intent  = data.user_intent       || {};
  const ds      = data.dataset_summary   || {};
  const cons    = data.constraints       || {};
  const routing = data.routing           || {};
  const feas    = data.feasibility       || {};

  document.getElementById("orchCards").innerHTML = [
    card("Task",       intent.detected_task || "—"),
    card("Domain",     intent.domain || "—"),
    card("Confidence", intent.task_confidence != null
      ? (intent.task_confidence * 100).toFixed(0) + "%" : "—"),
    card("Language",   (intent.detected_language || "—").toUpperCase()),
    card("Modality",   ds.modality || "—"),
    card("Quality",    ds.quality_score != null
      ? (ds.quality_score * 100).toFixed(0) + "%" : "—"),
  ].join("");

  const status = feas.status || "unknown";
  const bannerClass = {
    go: "feas-go", warning: "feas-warning",
    blocked: "feas-blocked", redirect: "feas-redirect",
  }[status] || "feas-redirect";
  const statusLabel = {
    go:       "✅ GO — Ready to proceed",
    warning:  "⚠️ WARNING — Proceed with caution",
    blocked:  "🚫 BLOCKED — Cannot proceed",
    redirect: "↩️ REDIRECT — Alternative suggested",
  }[status] || status;

  document.getElementById("feasibilityBanner").className =
    `feasibility-banner ${bannerClass}`;
  document.getElementById("feasibilityBanner").innerHTML = `
    <div class="feas-header">
      <span class="feas-status">${statusLabel}</span>
    </div>
    <p class="feas-message">${escapeHtml(feas.user_message || "")}</p>
    ${feas.blocking_reasons?.length ? `
      <div class="feas-list"><strong>Blocking reasons:</strong>
        <ul>${feas.blocking_reasons.map(r => `<li>${escapeHtml(r)}</li>`).join("")}</ul>
      </div>` : ""}
    ${feas.warnings?.length ? `
      <div class="feas-list"><strong>Warnings:</strong>
        <ul>${feas.warnings.map(w => `<li>${escapeHtml(w)}</li>`).join("")}</ul>
      </div>` : ""}
    ${feas.alternative_task ? `
      <div class="feas-alt">
        <strong>Alternative suggestion:</strong> ${escapeHtml(feas.alternative_task)}
      </div>` : ""}`;

  document.getElementById("orchDetails").innerHTML = `
    <div class="orch-block">
      <h4>User Intent</h4>
      <p><strong>Prompt:</strong> ${escapeHtml(intent.raw_prompt || "")}</p>
      <p><strong>Description:</strong> ${escapeHtml(intent.short_description || "")}</p>
    </div>
    <div class="orch-block">
      <h4>Dataset Summary</h4>
      <p><strong>Files:</strong> ${ds.total_files ?? "—"} | <strong>Rows:</strong> ${ds.total_rows ?? "N/A"}</p>
      <p><strong>Label column:</strong> ${ds.has_label_column
        ? (ds.label_column_name || "detected") : "None detected"}</p>
      <p><strong>Classes:</strong> ${ds.num_classes ?? "N/A"} |
         <strong>Language:</strong> ${ds.detected_language_in_data || "—"}</p>
    </div>
    <div class="orch-block">
      <h4>Constraints</h4>
      <p><strong>Max params:</strong> ${cons.max_model_params || "—"} |
         <strong>VRAM:</strong> ${cons.gpu_vram_gb ?? "—"} GB</p>
      <p><strong>Quantization:</strong> ${cons.quantization_required ? "Required" : "Optional"} |
         <strong>Method:</strong> ${cons.preferred_finetuning_method || "—"}</p>
    </div>
    <div class="orch-block">
      <h4>Routing</h4>
      <p><strong>Next agents:</strong> ${routing.next_agents?.join(", ") || "none"}</p>
      ${routing.warnings?.length
        ? `<p><strong>Warnings:</strong> ${escapeHtml(routing.warnings.join("; "))}</p>` : ""}
    </div>`;
}

// ── Raw JSON viewer ───────────────────────────────────────────────────────────
function renderJson(data) {
  jsonSection.hidden = false;
  const selector = document.getElementById("jsonSelector");
  const output   = document.getElementById("jsonOutput");

  const views = {
    full:        data,
    profiling:   data.profiling,
    feasibility: data.orchestrator
      ? {
          feasibility:     data.orchestrator.feasibility,
          user_intent:     data.orchestrator.user_intent,
          dataset_summary: data.orchestrator.dataset_summary,
        }
      : null,
  };

  function show() {
    output.textContent = JSON.stringify(views[selector.value] ?? null, null, 2);
  }
  selector.onchange = show;
  show();
}
