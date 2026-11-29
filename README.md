# Real-Time Network Intrusion Detection System (NIDS)

A real-time network intrusion detection system: a **FastAPI** inference service and a live **Streamlit** dashboard that score streaming network traffic with a hybrid **Random Forest + Isolation Forest** model, then decide whether to allow, alert on, rate-limit or block each source IP.

## Live demo

| | Link | What you'll see |
|---|---|---|
| **Dashboard** (frontend) | [Open the dashboard](https://real-time-network-intrusion-detection-ys4eyyb2huk9dzrj3arztv.streamlit.app/) | Live traffic stream, attack detection, blocked IPs, explanations. Use **▶ Start / ⏸ Pause** in the sidebar. |
| **API** (backend) | [Swagger docs](https://real-time-network-intrusion-detection-4j39.onrender.com/docs) · [/health](https://real-time-network-intrusion-detection-4j39.onrender.com/health) | Interactive API docs. Try `POST /predict` from the browser. |

> Both run on free hosting tiers. If a link is slow or asleep, give it up to a minute to wake up. On Streamlit, click **"Yes, get this app back up"** if prompted.

<!-- Add a screenshot here: ![Dashboard](docs/dashboard.png) -->

---

## Features

- **Dual-model detection:** a supervised Random Forest classifies each record as attack or normal, and an Isolation Forest trained on normal traffic scores how anomalous it is.
- **Decision engine:** combines both scores into one of four actions, **ALLOW**, **ALERT_ONLY**, **RATE_LIMIT** or **BLOCK**, with a severity score from 1 to 5.
- **Per-IP escalation:** each source IP is tracked, and one that triggers 3 alerts within a 60-second sliding window is escalated to BLOCK.
- **Adaptive thresholds:** the dashboard monitors attack bursts and tracks a hostility profile for each IP.
- **Explainability:** shows the top contributing features for each BLOCK or RATE_LIMIT decision, mapped to MITRE ATT&CK techniques.
- **REST + WebSocket streaming:** a FastAPI service for predictions, plus a WebSocket broadcaster for live events.
- **Audit logging:** every decision is written as structured JSON lines.

## Architecture

```
                 Traffic stream (simulated, KDD Cup '99 format)
                                   │  row by row
          ┌────────────────────────┴────────────────────────┐
          ▼                                                 ▼
  dashboard.py  (live demo)                        api_server.py  (FastAPI)
  runs the pipeline in-process                     POST /predict  ◄── live_dashboard.py
          │                                                 │          or any client
          └───────────────────┬─────────────────────────────┘
                              ▼
        StreamPreprocessor   →  encode categorical fields + scale features
        ModelInference       →  Random Forest (attack?) + Isolation Forest (anomaly score)
        DecisionEngine       →  ALLOW / ALERT_ONLY / RATE_LIMIT / BLOCK, per-IP escalation
        ExplainabilityEngine →  top features + MITRE ATT&CK mapping
        ActionExecutor       →  alerts, JSONL audit log, WebSocket broadcast
```

## Tech stack

| Layer | Tools |
|---|---|
| Backend API | FastAPI, Uvicorn, Pydantic |
| Machine learning | scikit-learn (Random Forest, Isolation Forest), pandas, NumPy, joblib |
| Frontend | Streamlit, Plotly |
| Real-time | WebSockets, Python threading |
| Deployment | Streamlit Community Cloud (dashboard), Render (API) |

## API reference

Base URL: `https://real-time-network-intrusion-detection-4j39.onrender.com`

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service status, whether models are loaded, uptime |
| `/predict` | POST | Score one traffic record and return a decision |
| `/stats` | GET | Session metrics: packets, attack rate, blocked IPs |
| `/reset` | POST | Clear counters and the IP block list |
| `/docs` | GET | Interactive Swagger UI |

**Example request:** a record with SYN-flood-like characteristics:

```bash
curl -X POST https://real-time-network-intrusion-detection-4j39.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{
        "protocol_type": "tcp", "service": "private", "flag": "S0",
        "src_bytes": 0, "dst_bytes": 0, "count": 300, "srv_count": 15,
        "serror_rate": 1.0, "srv_serror_rate": 1.0, "same_srv_rate": 0.05,
        "dst_host_count": 255, "dst_host_srv_count": 15, "dst_host_serror_rate": 1.0,
        "src_ip": "203.0.113.7", "dst_ip": "10.0.0.5"
      }'
```

The response includes `prediction`, `confidence`, `action`, `severity`, both models' individual outputs (`rf_prediction`, `rf_confidence`, `if_prediction`, `if_score`), a human-readable `reason`, and `top_features`. Fields you leave out default to 0, or to typical values for the text fields.

## Run locally

```bash
git clone https://github.com/anhad005/real-time-network-intrusion-detection.git
cd real-time-network-intrusion-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Option 1: standalone dashboard** (same as the live demo):

```bash
streamlit run dashboard.py
```

**Option 2: API + API-driven dashboard** (two terminals, both from the repo root):

```bash
uvicorn api_server:app --host 127.0.0.1 --port 8000
streamlit run live_dashboard.py
```

The API docs are then at http://127.0.0.1:8000/docs.

**Other commands**

```bash
python main.py            # terminal pipeline with colour-coded decisions
python train_models.py    # retrain the models into models/
```

> The saved models were created with scikit-learn 1.7.2, which is pinned in `requirements.txt`. If you change versions, retrain with `python train_models.py`.

## Project structure

```
├── api_server.py           # FastAPI service: /predict, /health, /stats, /reset
├── dashboard.py            # Streamlit dashboard, runs the pipeline in-process (live demo)
├── live_dashboard.py       # Streamlit dashboard that calls the API
├── main.py                 # terminal pipeline
├── preprocessing.py        # encoding + scaling for streamed records
├── model_inference.py      # Random Forest + Isolation Forest inference
├── decision_engine.py      # actions, severity, per-IP escalation
├── adaptive_threshold.py   # burst detection, per-IP hostility profiles
├── explainability.py       # feature contributions + MITRE ATT&CK mapping
├── actions.py              # alerts, audit log, shared dashboard state
├── websocket_server.py     # WebSocket event broadcaster
├── data_stream.py          # traffic stream (CSV replay or synthetic)
├── mock_backend.py         # mock alert receiver
├── train_models.py         # training script
├── models/                 # trained models + demo data
└── requirements.txt
```

## Current scope

- Traffic is **simulated**: records follow the KDD Cup '99 feature format, and the models are trained on **synthetic data**. Detection results therefore demonstrate the pipeline, not real-world accuracy.
- Blocking is **simulated**: decisions are logged and shown on the dashboard, but no firewall rules are changed.
- The live demo has no authentication, so anyone can call `/reset`.

## Roadmap

- [ ] Live flow capture from a network interface (5-tuple flows with idle/active timeouts)
- [ ] Retraining on CIC-IDS2017 with a time-based train/test split, so training and live features match
- [ ] Real enforcement with nftables: dry-run by default, allowlist, expiring blocks
- [ ] API key authentication, rate limiting, database-backed event storage, Prometheus metrics
- [ ] Docker Compose deployment, automated tests and CI

## Team

Built by Anhadbani Anand ([@anhad005](https://github.com/anhad005)) and Priyanshu Raj as a team-of-two project.
<!-- Optional: add one line on which parts each person built. -->
