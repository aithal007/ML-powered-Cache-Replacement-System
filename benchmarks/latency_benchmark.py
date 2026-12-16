"""Benchmark <5ms inference latency for LightGBM and PyTorch LSTM REST microservices."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np
from httpx import ASGITransport, AsyncClient

from serving.app import app


async def run_latency_benchmark(num_requests: int = 500) -> dict:
    sample_candidates = [
        {
            "block_id": f"blk_{i}",
            "recency": float(10 + i * 25),
            "frequency": float(max(1, 20 - i)),
            "log_recency": float(np.log1p(10 + i * 25)),
            "log_frequency": float(np.log1p(max(1, 20 - i))),
            "interval_variance": float(i * 12.5),
            "avg_interval": float(15 + i * 10),
            "age": float(500 + i * 40),
            "recent_access_rate": float(max(0, 8 - i // 2)),
        }
        for i in range(16)
    ]

    results = {}
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for model_name in ("lightgbm", "lstm"):
                payload = {"model": model_name, "candidates": sample_candidates}
                # Warmup
                for _ in range(25):
                    await client.post("/v1/evict", json=payload)

                inf_ms_list = []
                e2e_ms_list = []
                for _ in range(num_requests):
                    t0 = time.perf_counter()
                    resp = await client.post("/v1/evict", json=payload)
                    e2e_ms_list.append((time.perf_counter() - t0) * 1000.0)
                    assert resp.status_code == 200
                    inf_ms_list.append(resp.json()["inference_ms"])

                arr_inf = np.array(inf_ms_list)
                arr_e2e = np.array(e2e_ms_list)
                results[model_name] = {
                    "requests": num_requests,
                    "candidates_per_request": len(sample_candidates),
                    "inference_p50_ms": round(float(np.percentile(arr_inf, 50)), 4),
                    "inference_p95_ms": round(float(np.percentile(arr_inf, 95)), 4),
                    "inference_p99_ms": round(float(np.percentile(arr_inf, 99)), 4),
                    "e2e_p50_ms": round(float(np.percentile(arr_e2e, 50)), 4),
                    "e2e_p99_ms": round(float(np.percentile(arr_e2e, 99)), 4),
                }
    return results


if __name__ == "__main__":
    res = asyncio.run(run_latency_benchmark())
    out = Path(__file__).resolve().parents[1] / "artifacts" / "latency_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
