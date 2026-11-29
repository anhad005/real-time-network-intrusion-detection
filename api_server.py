"""
api_server.py  —  NIDS FastAPI Real-Time Prediction API
Run with:  uvicorn api_server:app --host 127.0.0.1 --port 8000 --reload

Endpoints:
  POST /predict      – Accept a raw packet dict, return prediction + action
  GET  /health       – Liveness check
  GET  /stats        – Aggregate session statistics
  POST /reset        – Reset session counters
"""

import os
import sys
import time
import threading
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

# ── Make sure local modules are importable ─────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from preprocessing import StreamPreprocessor
from model_inference import ModelInference
from decision_engine import DecisionEngine

# ── App Setup ──────────────────────────────────────────────────────────
app = FastAPI(
    title="NIDS Prediction API",
    description="Real-time Network Intrusion Detection System — ML inference endpoint",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

# ── Singleton model/engine state (loaded once at startup) ──────────────
_preprocessor: Optional[StreamPreprocessor] = None
_inference: Optional[ModelInference] = None
_decision_engine: Optional[DecisionEngine] = None
_lock = threading.Lock()

# ── Session statistics ─────────────────────────────────────────────────
_stats = {
    "total_packets": 0,
    "normal": 0,
    "attack": 0,
    "blocked": 0,
    "rate_limited": 0,
    "alerted": 0,
    "session_start": time.time(),
}


# ── Pydantic Models ────────────────────────────────────────────────────
class PacketData(BaseModel):
    """Raw network packet fields — matches demo_data.csv columns."""

    # Numeric features
    duration: float = 0.0
    src_bytes: float = 0.0
    dst_bytes: float = 0.0
    land: float = 0.0
    wrong_fragment: float = 0.0
    urgent: float = 0.0
    hot: float = 0.0
    num_failed_logins: float = 0.0
    logged_in: float = 0.0
    num_compromised: float = 0.0
    root_shell: float = 0.0
    su_attempted: float = 0.0
    num_root: float = 0.0
    num_file_creations: float = 0.0
    num_shells: float = 0.0
    num_access_files: float = 0.0
    num_outbound_cmds: float = 0.0
    is_host_login: float = 0.0
    is_guest_login: float = 0.0
    count: float = 0.0
    srv_count: float = 0.0
    serror_rate: float = 0.0
    srv_serror_rate: float = 0.0
    rerror_rate: float = 0.0
    srv_rerror_rate: float = 0.0
    same_srv_rate: float = 0.0
    diff_srv_rate: float = 0.0
    srv_diff_host_rate: float = 0.0
    dst_host_count: float = 0.0
    dst_host_srv_count: float = 0.0
    dst_host_same_srv_rate: float = 0.0
    dst_host_diff_srv_rate: float = 0.0
    dst_host_same_src_port_rate: float = 0.0
    dst_host_srv_diff_host_rate: float = 0.0
    dst_host_serror_rate: float = 0.0
    dst_host_srv_serror_rate: float = 0.0
    dst_host_rerror_rate: float = 0.0
    dst_host_srv_rerror_rate: float = 0.0

    # Categorical features
    protocol_type: str = "tcp"
    service: str = "http"
    flag: str = "SF"

    # Metadata (optional — used for enriched logging)
    label: str = "unknown"
    src_ip: str = "192.168.1.1"
    dst_ip: str = "10.0.0.1"
    packet_id: str = ""
    timestamp: float = 0.0

    class Config:
        extra = "allow"  # Accept unknown fields gracefully


class PredictionResponse(BaseModel):
    """Structured API response for /predict."""

    # Core outputs
    prediction: str              # "normal" | "attack"
    confidence: float            # 0.0 – 1.0
    action: str                  # ALLOW | ALERT | RATE_LIMIT | BLOCK
    severity: str                # LOW | MEDIUM | HIGH | CRITICAL

    # Model details
    rf_prediction: str           # "normal" | "attack"
    rf_confidence: float
    if_prediction: str           # "normal" | "anomaly"
    if_score: float

    # Context
    attack_category: str
    reason: str
    top_features: list
    timestamp: float
    packet_id: str


# ── Startup / Shutdown ─────────────────────────────────────────────────
@app.on_event("startup")
def _load_models():
    global _preprocessor, _inference, _decision_engine
    print("[api] Loading models …")
    _preprocessor = StreamPreprocessor(MODELS_DIR)
    _inference = ModelInference(MODELS_DIR)
    _decision_engine = DecisionEngine()

    if not _preprocessor.load():
        print("[api] ❌ Preprocessor failed to load — check models/ directory")
    if not _inference.load():
        print("[api] ❌ Inference models failed to load — check models/ directory")
    else:
        print("[api] ✅ Models ready. API is live.")


# ── Endpoints ──────────────────────────────────────────────────────────
@app.get("/health")
def health():
    models_ok = _inference is not None and _inference._loaded
    return {
        "status": "ok" if models_ok else "degraded",
        "models_loaded": models_ok,
        "uptime_seconds": round(time.time() - _stats["session_start"], 1),
        "packets_processed": _stats["total_packets"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(packet: PacketData):
    """
    Accept a raw network packet dict.
    Returns dual-model predictions + decision engine action.
    """
    if _preprocessor is None or _inference is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet. Try again shortly.")

    raw = packet.dict()

    with _lock:
        try:
            # 1. Preprocess
            X_scaled, meta = _preprocessor.transform(raw)

            # 2. Dual-model inference
            result = _inference.predict(X_scaled, feature_names=meta["feature_names"])
            result.attack_category = "attack" if result.is_attack else "normal"

            # 3. Decision engine
            src_ip = raw.get("src_ip", "0.0.0.0")
            decision = _decision_engine.decide(result, src_ip)

            # 4. Map ALERT_ONLY → ALERT for cleaner UI labelling
            action_label = decision.action
            if action_label == "ALERT_ONLY":
                action_label = "ALERT"

            # 5. Update session stats
            _stats["total_packets"] += 1
            if action_label == "ALLOW":
                _stats["normal"] += 1
            else:
                _stats["attack"] += 1
                if action_label == "BLOCK":
                    _stats["blocked"] += 1
                elif action_label == "RATE_LIMIT":
                    _stats["rate_limited"] += 1
                elif action_label == "ALERT":
                    _stats["alerted"] += 1

            # 6. Serialize top_features (list of tuples → list of dicts)
            top_feats = [
                {"name": f[0], "value": round(f[1], 4), "importance": round(f[2], 4)}
                for f in (result.top_features or [])
            ]

            return PredictionResponse(
                prediction=result.rf_label,
                confidence=round(result.rf_confidence, 4),
                action=action_label,
                severity=decision.severity,
                rf_prediction=result.rf_label,
                rf_confidence=round(result.rf_confidence, 4),
                if_prediction="anomaly" if result.if_is_anomaly else "normal",
                if_score=round(result.if_score, 4),
                attack_category=result.attack_category,
                reason=decision.reason,
                top_features=top_feats,
                timestamp=time.time(),
                packet_id=raw.get("packet_id", ""),
            )

        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}")


@app.get("/stats")
def get_stats():
    """Return aggregate session statistics."""
    elapsed = time.time() - _stats["session_start"]
    total = max(_stats["total_packets"], 1)
    return {
        **_stats,
        "uptime_seconds": round(elapsed, 1),
        "packets_per_second": round(_stats["total_packets"] / max(elapsed, 1), 2),
        "attack_rate": round(_stats["attack"] / total * 100, 1),
        "blocked_ips": _decision_engine.get_blocked_ips() if _decision_engine else [],
    }


@app.post("/reset")
def reset_stats():
    """Reset session counters and IP profiles."""
    global _decision_engine
    _decision_engine = DecisionEngine()
    _stats.update({
        "total_packets": 0, "normal": 0, "attack": 0,
        "blocked": 0, "rate_limited": 0, "alerted": 0,
        "session_start": time.time(),
    })
    return {"status": "reset", "message": "Session statistics and IP profiles cleared."}
