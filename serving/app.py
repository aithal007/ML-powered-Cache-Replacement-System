"""Low-latency asynchronous FastAPI microservice serving LightGBM and PyTorch LSTM cache models."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal

import joblib
import numpy as np
import orjson
import torch
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from serving.models import CacheReuseLSTM, FEATURE_COLUMNS


class CacheBlockFeatures(BaseModel):
    block_id: str
    recency: float = Field(..., ge=0.0)
    frequency: float = Field(..., ge=0.0)
    log_recency: float = Field(..., ge=0.0)
    log_frequency: float = Field(..., ge=0.0)
    interval_variance: float = Field(..., ge=0.0)
    avg_interval: float = Field(..., ge=0.0)
    age: float = Field(..., ge=0.0)
    recent_access_rate: float = Field(..., ge=0.0)


class PredictRequest(BaseModel):
    model: Literal["lightgbm", "lstm"] = "lightgbm"
    items: List[CacheBlockFeatures]


class EvictRequest(BaseModel):
    model: Literal["lightgbm", "lstm"] = "lightgbm"
    candidates: List[CacheBlockFeatures]


class ModelRegistry:
    def __init__(self, artifacts_dir: Path) -> None:
        torch.set_num_threads(1)
        self.lgbm = joblib.load(artifacts_dir / "cache_model_lgbm.pkl")
        self.lgbm_booster = self.lgbm.booster_
        self.scaler = joblib.load(artifacts_dir / "cache_model_lstm_scaler.pkl")
        self._sc_mean = self.scaler.mean_.astype(np.float32)
        self._sc_inv_std = (
            1.0 / np.where(self.scaler.scale_ == 0, 1.0, self.scaler.scale_)
        ).astype(np.float32)

        self.lstm = CacheReuseLSTM(input_dim=len(FEATURE_COLUMNS))
        state_dict = torch.load(
            artifacts_dir / "cache_model_lstm.pt", map_location="cpu", weights_only=True
        )
        self.lstm.load_state_dict(state_dict)
        self.lstm.eval()

    def predict_reuse_distances(
        self,
        items: List[CacheBlockFeatures],
        model_name: str = "lightgbm",
    ) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        mat = np.array(
            [
                [
                    it.recency,
                    it.frequency,
                    it.log_recency,
                    it.log_frequency,
                    it.interval_variance,
                    it.avg_interval,
                    it.age,
                    it.recent_access_rate,
                ]
                for it in items
            ],
            dtype=np.float32,
        )
        if model_name == "lstm":
            scaled = (mat - self._sc_mean) * self._sc_inv_std
            with torch.inference_mode():
                log_preds = self.lstm(torch.from_numpy(scaled[:, None, :])).numpy()
            preds = np.expm1(np.clip(log_preds, 0.0, 20.0))
        else:
            preds = self.lgbm_booster.predict(mat)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return preds, elapsed_ms


from typing import Tuple

registry: ModelRegistry | None = None
request_counter = 0


def get_artifacts_dir() -> Path:
    env_dir = os.environ.get("CACHE_ARTIFACTS_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[1] / "artifacts"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global registry
    registry = ModelRegistry(get_artifacts_dir())
    yield


app = FastAPI(
    title="ML-Powered Cache Replacement Microservice",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> Dict[str, object]:
    return {
        "status": "ok" if registry is not None else "initializing",
        "models_loaded": ["lightgbm", "pytorch_lstm"] if registry is not None else [],
    }


@app.get("/metrics")
async def metrics() -> Dict[str, int]:
    return {"requests_served": request_counter}


@app.post("/v1/predict")
async def predict(req: PredictRequest) -> Response:
    global request_counter
    if registry is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    if not req.items:
        raise HTTPException(status_code=400, detail="items cannot be empty")

    preds, inf_ms = registry.predict_reuse_distances(req.items, model_name=req.model)
    request_counter += 1
    payload = orjson.dumps(
        {
            "model": req.model,
            "inference_ms": round(inf_ms, 4),
            "predictions": [
                {"block_id": it.block_id, "predicted_reuse_distance": round(float(p), 2)}
                for it, p in zip(req.items, preds)
            ],
        }
    )
    return Response(content=payload, media_type="application/json")


@app.post("/v1/evict")
async def select_eviction_victim(req: EvictRequest) -> Response:
    """Predict reuse distances across cache candidates and return optimal eviction victim."""
    global request_counter
    if registry is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    if not req.candidates:
        raise HTTPException(status_code=400, detail="candidates cannot be empty")

    preds, inf_ms = registry.predict_reuse_distances(req.candidates, model_name=req.model)
    victim_idx = int(np.argmax(preds))
    request_counter += 1
    payload = orjson.dumps(
        {
            "model": req.model,
            "evict_block_id": req.candidates[victim_idx].block_id,
            "predicted_reuse_distance": round(float(preds[victim_idx]), 2),
            "inference_ms": round(inf_ms, 4),
        }
    )
    return Response(content=payload, media_type="application/json")
