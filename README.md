# 🛡️ Real-Time Network Intrusion Detection System (NIDS) — v2.1

A production-style ML-powered NIDS that streams network traffic row-by-row,
makes live predictions via a FastAPI backend, and visualises everything on
a Streamlit dashboard.

---

## System Architecture

```
demo_data.csv
    │  (row-by-row)
    ▼
live_dashboard.py          ← Streamlit UI (simulation loop)
    │  POST /predict
    ▼
api_server.py              ← FastAPI (port 8000)
    │
    ├── StreamPreprocessor  (encode + scale)
    ├── ModelInference      (RandomForest + IsolationForest)
    └── DecisionEngine      (ALLOW / ALERT / RATE_LIMIT / BLOCK)
```

---

## Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### 2 — Start the FastAPI prediction server

```bash
cd nids_system
uvicorn api_server:app --host 127.0.0.1 --port 8000
```

You should see:
```
[api] ✅ Models ready. API is live.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### 3 — Launch the real-time Streamlit dashboard

Open a second terminal:

```bash
cd nids_system
streamlit run live_dashboard.py
```

Streamlit will open http://localhost:8501 in your browser.

### 4 — Start the simulation

Click ▶ Start in the dashboard.
Packets stream one-by-one and you see live predictions, actions, and charts every ~0.8 s.

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| /health  | GET    | Liveness check + model status |
| /predict | POST   | Predict on one raw packet (JSON) |
| /stats   | GET    | Session-level aggregate metrics |
| /reset   | POST   | Clear counters + IP block list |

### Example /predict request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"duration": 1, "src_bytes": 18314, "dst_bytes": 3206,
       "protocol_type": "tcp", "service": "ssh", "flag": "SF",
       "label": "normal", "src_ip": "192.168.1.10"}'
```

---

## Dashboard Components

| Panel | Description |
|-------|-------------|
| Pipeline banner | Data Stream → API → ML Model → Decision Engine → Action → Dashboard |
| Live Metrics | Packets processed, anomalies, blocks, alerts, anomaly rate |
| Incoming Traffic | Current packet fields |
| Prediction Output | RF + IF predictions with confidence bar |
| Action Taken | ALLOW / ALERT / RATE_LIMIT / BLOCK badge |
| Event Log | Scrolling colour-coded log |
| Anomalies Over Time | Line chart (last 60 packets) |
| Attack vs Normal | Bar chart of cumulative action counts |

---

## File Structure

```
nids_system/
├── api_server.py        ← NEW: FastAPI /predict endpoint
├── live_dashboard.py    ← NEW: Real-time Streamlit dashboard
├── dashboard.py         ← Original advanced dashboard
├── main.py              ← Terminal pipeline driver
├── preprocessing.py
├── model_inference.py
├── decision_engine.py
├── actions.py
├── data_stream.py
├── train_models.py
└── models/
    ├── demo_data.csv
    ├── random_forest.pkl
    └── ...
```
