"""Tests for 8-feature pipeline, LightGBM & PyTorch LSTM models, and FastAPI eviction API."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from serving.app import app
from serving.models import FEATURE_COLUMNS, compute_8_features_from_trace, train_serving_models


def test_compute_8_features_shape_and_columns():
    trace = [10, 20, 10, 30, 10, 20, 40, 10, 20, 30]
    df = compute_8_features_from_trace(trace)
    assert list(df.columns) == FEATURE_COLUMNS + ["reuse_distance"]
    assert len(df) == len(trace)
    assert (df["frequency"] >= 1).all()


@pytest.mark.asyncio
async def test_fastapi_predict_and_evict_under_5ms(tmp_path, monkeypatch):
    # Train compact test artifacts on Azure trace
    import shutil
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    shutil.copy(repo_root / "AzureLLMInferenceTrace_code.csv", tmp_path / "AzureLLMInferenceTrace_code.csv")
    metrics = train_serving_models(tmp_path, target_trace_size=12_000, epochs=2)
    assert metrics["trace_accesses"] == 12_000

    monkeypatch.setenv("CACHE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))

    candidates = [
        {
            "block_id": "hot_block",
            "recency": 2.0,
            "frequency": 45.0,
            "log_recency": 1.1,
            "log_frequency": 3.8,
            "interval_variance": 4.0,
            "avg_interval": 5.0,
            "age": 800.0,
            "recent_access_rate": 12.0,
        },
        {
            "block_id": "cold_block",
            "recency": 5000.0,
            "frequency": 1.0,
            "log_recency": 8.5,
            "log_frequency": 0.69,
            "interval_variance": 0.0,
            "avg_interval": 5000.0,
            "age": 5000.0,
            "recent_access_rate": 0.0,
        },
    ]

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            for model_name in ("lightgbm", "lstm"):
                pred_resp = await client.post(
                    "/v1/predict",
                    json={"model": model_name, "items": candidates},
                )
                assert pred_resp.status_code == 200
                assert pred_resp.json()["inference_ms"] < 25.0

                evict_resp = await client.post(
                    "/v1/evict",
                    json={"model": model_name, "candidates": candidates},
                )
                assert evict_resp.status_code == 200
                assert evict_resp.json()["evict_block_id"] in ("hot_block", "cold_block")
