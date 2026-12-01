"""Automated unit tests for Panini API (Panini-1), language allowlist, cache, and prompt modes."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.engine import GenerationResult  # noqa: E402
from app.main import app, engine  # noqa: E402

client = TestClient(app)


def test_health_and_metrics() -> None:
    with patch.object(engine, "aresolve_active_backend", new=AsyncMock(return_value="llamacpp")):
        r_ok = client.get("/api/health")
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert data["ready"] is True
        assert data["languages_count"] == 15

    with patch.object(engine, "aresolve_active_backend", new=AsyncMock(side_effect=RuntimeError("unconfigured"))):
        r_deg = client.get("/api/health")
        assert r_deg.status_code == 503
        assert r_deg.json()["ready"] is False

    m = client.get("/api/metrics")
    assert m.status_code == 200
    assert "telemetry" in m.json()


def test_only_indian_languages_and_english_allowed() -> None:
    r = client.get("/api/languages")
    assert r.status_code == 200
    codes = {lang["code"] for lang in r.json()["languages"]}
    assert codes == {"en", "hi", "bn", "ta", "te", "mr", "gu", "ur", "pa", "kn", "ml", "or", "as", "sd", "sa"}

    bad = client.post(
        "/api/translate",
        json={"source_text": "Hello", "source_lang": "en", "target_lang": "fr"},
    )
    assert bad.status_code == 422


def test_translation_modes_and_history() -> None:
    fake_res = GenerationResult(
        text="भारत में आपका स्वागत है",
        backend="llamacpp",
        model="Panini-1-Q4_K_M.gguf",
        latency_ms=42.0,
    )
    with (
        patch.object(engine, "aresolve_active_backend", new=AsyncMock(return_value="llamacpp")),
        patch.object(engine, "generate", new=AsyncMock(return_value=fake_res)),
    ):
        r = client.post(
            "/api/translate",
            json={
                "source_text": "Welcome to India",
                "source_lang": "en",
                "target_lang": "hi",
                "mode": "terminology",
                "glossary": [{"source": "India", "target": "भारत"}],
                "use_cache": False,
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert "India translates to भारत" in body["prompt_used"]
    assert "X-Request-ID" in r.headers

    hist = client.get("/api/history?limit=5")
    assert hist.status_code == 200
    assert len(hist.json()["history"]) >= 1
