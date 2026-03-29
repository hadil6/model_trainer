const state = {
  files: [],
  artifacts: null,
  charts: { status: null, risk: null },
};

const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const runBtn = document.getElementById("runBtn");
const queueList = document.getElementById("queueList");
const globalStatus = document.getElementById("globalStatus");
const dashboard = document.getElementById("dashboard");
const summaryCards = document.getElementById("summaryCards");
const tabControls = document.getElementById("tabControls");
const tabContent = document.getElementById("tabContent");
const jsonPanel = document.getElementById("jsonPanel");
const jsonSelector = document.getElementById("jsonSelector");
const jsonOutput = document.getElementById("jsonOutput");

function fileKind(name) {
  const ext = name.split(".").pop().toLowerCase();
  return ["csv", "pdf", "txt"].includes(ext) ? ext : "unsupported";
}

function renderQueue() {
  queueList.innerHTML = "";
  state.files.forEach((item) => {
    const row = document.createElement("div");
    row.className = "queue-item";
    row.innerHTML = `
      <div>
        <strong>${item.file.name}</strong>
        <div>${Math.round(item.file.size / 1024)} KB</div>
      </div>
      <span class="badge">${item.kind.toUpperCase()}</span>
      <span class="status-pill ${item.status}">${item.status}</span>
    `;
    queueList.appendChild(row);
  });
  runBtn.disabled = state.files.length === 0;
}

function addFiles(fileList) {
  Array.from(fileList).forEach((file) => {
    state.files.push({ file, kind: fileKind(file.name), status: "pending" });
  });
  renderQueue();
}

["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
  });
});

dropZone.addEventListener("drop", (event) => addFiles(event.dataTransfer.files));
fileInput.addEventListener("change", (event) => addFiles(event.target.files));

async function runProfiling() {
  if (!state.files.length) return;

  state.files = state.files.map((item) => ({ ...item, status: "processing" }));
  renderQueue();
  globalStatus.textContent = "Profiling in progress...";

  const formData = new FormData();
  state.files.forEach((item) => formData.append("files", item.file));

  try {
    const response = await fetch("/api/v1/profiling/run", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorPayload = await response.json();
      throw new Error(errorPayload.detail || "Profiling failed");
    }

    const data = await response.json();
    state.artifacts = data.artifacts;

    const profileArtifact = data.artifacts["profile.json"];
    if (!profileArtifact) {
      throw new Error("Missing profile.json in API response");
    }

    const statusMap = new Map(
      profileArtifact.per_file.map((entry) => [entry.metadata.filename, entry.metadata.status])
    );
    state.files = state.files.map((item) => ({
      ...item,
      status: statusMap.get(item.file.name) || "failed",
    }));
    renderQueue();

    globalStatus.textContent = `Job ${data.job_id} completed with status: ${data.status}`;
    renderDashboard(data.artifacts);
  } catch (error) {
    state.files = state.files.map((item) => ({ ...item, status: "failed" }));
    renderQueue();
    globalStatus.textContent = `Error: ${error.message}`;
  }
}

function card(label, value) {
  return `<div class="card"><div class="k">${label}</div><div class="v">${value}</div></div>`;
}

function renderDashboard(artifacts) {
  const profile = artifacts["profile.json"];
  const preview = artifacts["profile_preview.json"];
  const execution = artifacts["execution_report.json"];

  if (!profile || !preview || !execution) {
    throw new Error("Missing expected artifact payloads in response");
  }

  dashboard.hidden = false;
  jsonPanel.hidden = false;

  summaryCards.innerHTML = [
    card("Files", profile.job_metadata.total_files),
    card("Status", profile.job_metadata.status),
    card("CSV Rows", profile.merged_summary.total_rows_csv),
    card("CSV Cols", profile.merged_summary.total_columns_csv),
    card("Duration (ms)", execution.total_duration_ms),
  ].join("");

  renderCharts(profile);
  renderTabs(profile);

  jsonSelector.onchange = () => {
    const value = jsonSelector.value;
    if (value === "profile") jsonOutput.textContent = JSON.stringify(profile, null, 2);
    if (value === "preview") jsonOutput.textContent = JSON.stringify(preview, null, 2);
    if (value === "execution") jsonOutput.textContent = JSON.stringify(execution, null, 2);
  };
  jsonSelector.value = "profile";
  jsonOutput.textContent = JSON.stringify(profile, null, 2);
}

function renderCharts(profile) {
  const statuses = profile.per_file.reduce((acc, p) => {
    acc[p.metadata.status] = (acc[p.metadata.status] || 0) + 1;
    return acc;
  }, {});

  if (state.charts.status) state.charts.status.destroy();
  if (state.charts.risk) state.charts.risk.destroy();

  state.charts.status = new Chart(document.getElementById("statusChart"), {
    type: "doughnut",
    data: {
      labels: Object.keys(statuses),
      datasets: [{ data: Object.values(statuses), backgroundColor: ["#1d884a", "#b3272d", "#f5b840"] }],
    },
    options: {
      maintainAspectRatio: false,
      cutout: "62%",
      plugins: { legend: { position: "bottom" } },
    },
  });

  const risks = profile.merged_summary.top_risk_flags.slice(0, 6);
  state.charts.risk = new Chart(document.getElementById("riskChart"), {
    type: "bar",
    data: {
      labels: risks,
      datasets: [{ label: "Risk flags", data: risks.map(() => 1), backgroundColor: "#e8682e" }],
    },
    options: {
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { display: false } },
    },
  });
}

function buildMergedInsights(profile) {
  const total = profile.per_file.length || 1;
  const successCount = profile.per_file.filter((p) => p.metadata.status === "success").length;
  const warningCount = profile.warnings.length;
  const riskCount = profile.risk_flags.length;

  const kinds = profile.per_file.reduce((acc, p) => {
    acc[p.metadata.file_kind] = (acc[p.metadata.file_kind] || 0) + 1;
    return acc;
  }, {});

  const kindSummary = Object.entries(kinds)
    .map(([kind, count]) => `${count} ${kind.toUpperCase()}`)
    .join(" | ");

  let readiness = "High";
  if (warningCount > 0 || riskCount > 0 || successCount < total) {
    readiness = "Medium";
  }
  if (successCount < total * 0.7 || riskCount >= 3) {
    readiness = "Low";
  }

  return {
    readiness,
    successRate: `${Math.round((successCount / total) * 100)}%`,
    composition: kindSummary || "No files",
    warnings: warningCount,
    risks: riskCount,
  };
}

function renderTabs(profile) {
  const tabs = [
    { key: "merged", label: "Merged Summary", render: () => mergedMarkup(profile) },
    ...profile.per_file.map((entry, idx) => ({
      key: `file-${idx}`,
      label: entry.metadata.filename,
      render: () => fileMarkup(entry),
    })),
  ];

  tabControls.innerHTML = "";
  tabs.forEach((tab, index) => {
    const btn = document.createElement("button");
    btn.textContent = tab.label;
    btn.className = index === 0 ? "active" : "";
    btn.onclick = () => {
      Array.from(tabControls.children).forEach((el) => el.classList.remove("active"));
      btn.classList.add("active");
      tabContent.innerHTML = tab.render();
    };
    tabControls.appendChild(btn);
  });

  tabContent.innerHTML = tabs[0].render();
}

function mergedMarkup(profile) {
  const insights = buildMergedInsights(profile);
  const topRisks = profile.risk_flags.length ? profile.risk_flags.join(", ") : "none";
  const warnings = profile.warnings.length ? profile.warnings.join(", ") : "none";

  return `
    <h3>Merged Summary</h3>
    <div class="merged-grid">
      <div class="merged-card"><span>Readiness</span><strong>${insights.readiness}</strong></div>
      <div class="merged-card"><span>Success Rate</span><strong>${insights.successRate}</strong></div>
      <div class="merged-card"><span>File Mix</span><strong>${insights.composition}</strong></div>
      <div class="merged-card"><span>Warnings / Risks</span><strong>${insights.warnings} / ${insights.risks}</strong></div>
    </div>
    <p class="merged-semantic">${profile.semantic_summary}</p>
    <p><strong>Warnings:</strong> ${warnings}</p>
    <p><strong>Top risks:</strong> ${topRisks}</p>
  `;
}

function fileMarkup(entry) {
  const columns = entry.profile.columns || [];
  const table = columns.length
    ? `
      <table>
        <thead>
          <tr><th>Column</th><th>Type</th><th>Null ratio</th><th>Unique ratio</th></tr>
        </thead>
        <tbody>
          ${columns
            .slice(0, 20)
            .map(
              (c) => `<tr><td>${c.name}</td><td>${c.inferred_type}</td><td>${c.null_ratio}</td><td>${c.unique_ratio}</td></tr>`
            )
            .join("")}
        </tbody>
      </table>
    `
    : `<pre>${JSON.stringify(entry.profile.samples || entry.profile, null, 2)}</pre>`;

  return `
    <h3>${entry.metadata.filename}</h3>
    <p><strong>Semantic summary:</strong> ${entry.semantic_summary}</p>
    ${table}
  `;
}

runBtn.addEventListener("click", runProfiling);
