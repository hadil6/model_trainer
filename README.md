# Profiling Agent (Standalone)

Production-style standalone Profiling Agent for multi-file ingestion (`CSV`, `PDF`, `TXT`) with:

- FastAPI backend
- Polars-first CSV profiling
- Robust PDF text extraction with fallback
- Encoding-safe TXT ingestion + normalization
- Azure AI Foundry semantic summaries with timeout/retry/fallback
- Strict schema-validated artifacts
- Modern drag-and-drop testing UI
- Unit + integration tests
- Dockerized run flow

## 1) Architecture Plan

### Core flow

1. Upload one or many files via `/api/v1/profiling/run`.
2. Agent detects type and routes each file to the appropriate profiler.
3. Each file is profiled independently and semantically summarized.
4. Agent merges global metadata, warnings, and risk flags.
5. Strictly validated artifacts are generated and persisted per job:
   - `profile.json`
   - `profile_preview.json`
   - `execution_report.json`

### Key modules

- `app/api/routes/profiling.py`: upload API
- `app/domain/profilers/`: `CsvProfiler`, `PdfProfiler`, `TxtProfiler`
- `app/domain/services/profiling_agent.py`: orchestration + aggregation + persistence
- `app/domain/services/llm_client.py`: Azure AI Foundry call, timeout, retries, graceful fallback
- `app/schemas/artifacts.py`: strict artifact schemas (`extra="forbid"`)
- `frontend/`: browser-based test console

## 2) Project Structure

```text
app/
  api/routes/profiling.py
  core/config.py
  core/logging_config.py
  domain/profilers/base.py
  domain/profilers/csv_profiler.py
  domain/profilers/pdf_profiler.py
  domain/profilers/txt_profiler.py
  domain/services/llm_client.py
  domain/services/profiling_agent.py
  schemas/artifacts.py
  utils/file_utils.py
  utils/text_utils.py
  main.py
frontend/
  index.html
  styles.css
  app.js
tests/
  fixtures/sample.csv
  fixtures/sample.pdf
  fixtures/sample.txt
  unit/*.py
  integration/*.py
Dockerfile
docker-compose.yml
requirements.txt
.env.example
README.md
```

## 3) Configuration

Copy `.env.example` to `.env` and set at least:

```bash
AZURE_API_KEY=your_key_here
AZURE_ENDPOINT=https://<your-resource>.<region>.services.ai.azure.com/models
AZURE_MODEL=grok-4.1-fast-reasoning
AZURE_API_VERSION=2024-05-01-preview
```

All runtime behavior is configurable via env vars:

- `APP_NAME`, `APP_ENV`, `APP_HOST`, `APP_PORT`
- `ARTIFACTS_DIR`
- `MAX_UPLOAD_MB`, `SAMPLE_SEED`
- `AZURE_API_KEY`, `AZURE_ENDPOINT`, `AZURE_MODEL`, `AZURE_API_VERSION`
- `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`
- `REQUEST_TIMEOUT_SECONDS`

## 4) Local Run

### Python

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

- UI: `http://localhost:8000/`
- Health: `http://localhost:8000/health`

### Docker

```bash
docker compose up --build
```

## 5) Quick Test with Fixtures

### Via UI

1. Open `http://localhost:8000/`
2. Drop these files from `tests/fixtures/`:
   - `sample.csv`
   - `sample.pdf`
   - `sample.txt`
3. Click **Run Profiling**
4. Inspect cards, tabs, charts, and raw artifact JSON viewers

### Via API

```bash
curl -X POST http://localhost:8000/api/v1/profiling/run \
  -F "files=@tests/fixtures/sample.csv" \
  -F "files=@tests/fixtures/sample.pdf" \
  -F "files=@tests/fixtures/sample.txt"
```

## 6) Testing

```bash
pytest tests -q
```

Included tests:

- Unit tests:
  - CSV profiler requirements
  - TXT/PDF profiler requirements
  - strict schema validation
- Integration test:
  - multi-file upload and artifact generation

## 7) Artifact Contracts

### `profile.json`
Contains:

- `job_metadata`
- `per_file[]` with file metadata, profile payload, semantic summary, warnings, risk flags
- `merged_summary`
- global `semantic_summary`
- global warnings/risk flags

### `profile_preview.json`
Lightweight summary for UI rendering.

### `execution_report.json`
Timings, status, per-file failures, and retry metadata.

## 8) Example `profile.json` (trimmed)

```json
{
  "job_metadata": {
    "job_id": "f58b6f4b-17f4-4c0f-a20d-c14a1adf19f2",
    "created_at": "2026-03-29T11:22:31.119901Z",
    "total_files": 3,
    "status": "success"
  },
  "per_file": [
    {
      "metadata": {
        "filename": "sample.csv",
        "file_kind": "csv",
        "size_bytes": 112,
        "status": "success",
        "duration_ms": 41.33
      },
      "profile": {
        "file_kind": "csv",
        "metadata": {
          "row_count": 6,
          "column_count": 4,
          "delimiter": ",",
          "encoding": "ascii"
        },
        "quality_checks": {
          "duplicate_row_ratio": 0.1667,
          "likely_id_columns": ["user_id"],
          "possible_target_candidates": ["target"]
        }
      },
      "semantic_summary": "..."
    }
  ],
  "merged_summary": {
    "total_rows_csv": 6,
    "total_columns_csv": 4,
    "total_documents": 3,
    "top_risk_flags": []
  },
  "semantic_summary": "..."
}
```

## 9) Notes for Multi-Agent Integration

- Outputs are modular and machine-consumable for orchestration.
- `profile_preview.json` is optimized for UX and quick checks.
- `profile.json` and `execution_report.json` are designed as contracts for downstream agent stages.
