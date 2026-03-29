from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def test_multi_file_upload_generates_artifacts() -> None:
    client = TestClient(app)

    files = [
        ("files", ("sample.csv", Path("tests/fixtures/sample.csv").read_bytes(), "text/csv")),
        ("files", ("sample.txt", Path("tests/fixtures/sample.txt").read_bytes(), "text/plain")),
        ("files", ("sample.pdf", Path("tests/fixtures/sample.pdf").read_bytes(), "application/pdf")),
    ]

    response = client.post("/api/v1/profiling/run", files=files)
    assert response.status_code == 200

    body = response.json()
    assert body["status"] in {"success", "partial_success"}
    assert "profile.json" in body["artifacts"]
    assert "profile_preview.json" in body["artifacts"]
    assert "execution_report.json" in body["artifacts"]

    profile = body["artifacts"]["profile.json"]
    assert profile["job_metadata"]["total_files"] == 3
    assert len(profile["per_file"]) == 3
