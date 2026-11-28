"""
live_dashboard.py  —  NIDS Real-Time Streaming Dashboard
=========================================================
Run with:
  # Terminal 1 — start the API
  uvicorn api_server:app --host 127.0.0.1 --port 8000

  # Terminal 2 — launch dashboard
  streamlit run live_dashboard.py

Features:
  • Row-by-row streaming from demo_data.csv via POST /predict
  • Live metrics: packets, anomalies, blocks
  • Scrolling log panel
  • Real-time bar chart (Attack vs Normal)
  • Anomaly-over-time line chart
  • Control buttons: ▶ Start / ⏸ Stop / 🔄 Reset
"""

import time
import random
import threading
from collections import deque
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

# ── Config ─────────────────────────────────────────────────────────────
API_URL   = "http://127.0.0.1:8000/predict"
HEALTH_URL = "http://127.0.0.1:8000/health"
RESET_URL  = "http://127.0.0.1:8000/reset"
DATA_PATH  = "models/demo_data.csv"
DELAY      = 0.8          # seconds between packets
MAX_LOG    = 80           # scrolling log length
MAX_CHART  = 60           # data points in time-series chart

# ── Page Config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🛡️ NIDS Live Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
.stApp { background: #07090f; color: #e0e6f0; }
section[data-testid="stSidebar"] { background: #0d1117; }
.block-container { padding: 1.2rem 2rem 2rem 2rem !important; }

/* ── Pipeline banner ── */
.pipeline-wrap {
    display: flex; align-items: center; justify-content: center;
    gap: 0; flex-wrap: wrap;
    background: linear-gradient(90deg, #0d1117 0%, #12192b 100%);
    border: 1px solid #1e2d4a; border-radius: 12px;
    padding: 14px 20px; margin-bottom: 18px;
}
.pipe-node {
    background: linear-gradient(135deg, #1a2744, #0f1a2e);
    border: 1px solid #2a4080; border-radius: 8px;
    padding: 8px 16px; font-size: 0.82em; font-weight: 700;
    color: #90b4f0; letter-spacing: 0.5px; white-space: nowrap;
}
.pipe-arrow { color: #2a4080; font-size: 1.3em; padding: 0 8px; }

/* ── Metric cards ── */
.metric-grid { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 16px; }
.metric-card {
    flex: 1; min-width: 130px;
    background: linear-gradient(135deg, #111827 0%, #0a0f1c 100%);
    border: 1px solid #1e2d4a; border-radius: 14px;
    padding: 20px 14px 14px 14px; text-align: center;
}
.metric-val  { font-size: 2.6em; font-weight: 900; line-height: 1; margin-bottom: 4px; }
.metric-lbl  { font-size: 0.72em; color: #6b7a99; text-transform: uppercase; letter-spacing: 1.5px; }
.c-blue   { color: #4fc3f7; }
.c-green  { color: #43d97a; }
.c-red    { color: #ff5252; }
.c-orange { color: #ffa726; }
.c-purple { color: #ce93d8; }

/* ── Packet card ── */
.packet-card {
    background: #0d1420; border: 1px solid #1e3060; border-radius: 10px;
    padding: 14px 16px; font-family: monospace; font-size: 0.78em;
    line-height: 1.8; color: #a0b4d0;
}
.packet-card .val { color: #e8f0ff; font-weight: 700; }

/* ── Prediction card ── */
.pred-card {
    background: #0d1420; border: 1px solid #1e3060; border-radius: 10px;
    padding: 14px 16px; margin-bottom: 10px;
}
.pred-label { font-size: 0.7em; color: #5a6a88; text-transform: uppercase; letter-spacing: 1px; }
.pred-val   { font-size: 1.3em; font-weight: 900; margin-top: 2px; }

/* ── Action badge ── */
.action-badge {
    display: inline-block; border-radius: 8px;
    padding: 10px 24px; font-size: 1.15em; font-weight: 900;
    letter-spacing: 1.5px; text-align: center; width: 100%;
    margin-bottom: 10px;
}
.action-ALLOW      { background: rgba(67,217,122,0.15); color: #43d97a; border: 2px solid #43d97a; }
.action-ALERT      { background: rgba(255,167,38,0.15); color: #ffa726; border: 2px solid #ffa726; }
.action-RATE_LIMIT { background: rgba(206,147,216,0.15); color: #ce93d8; border: 2px solid #ce93d8; }
.action-BLOCK      { background: rgba(255,82,82,0.15);  color: #ff5252; border: 2px solid #ff5252; }

/* ── Log panel ── */
.log-wrap {
    background: #060b12; border: 1px solid #1a2440; border-radius: 10px;
    padding: 12px 14px; height: 320px; overflow-y: auto;
    font-family: 'Courier New', monospace; font-size: 0.76em; line-height: 1.9;
}
.log-ALLOW      { color: #43d97a; }
.log-ALERT      { color: #ffa726; }
.log-RATE_LIMIT { color: #ce93d8; }
.log-BLOCK      { color: #ff5252; }
.log-ts         { color: #3a4a66; }

/* ── Section labels ── */
.sec-label {
    font-size: 0.72em; font-weight: 700; color: #3a5080;
    text-transform: uppercase; letter-spacing: 2px;
    margin-bottom: 8px; padding-bottom: 5px;
    border-bottom: 1px solid #1a2440;
}

/* ── Status pill ── */
.status-pill {
    display: inline-block; border-radius: 20px; padding: 4px 14px;
    font-size: 0.76em; font-weight: 700; letter-spacing: 0.5px;
}
.status-live   { background: rgba(67,217,122,0.15); color: #43d97a; border: 1px solid #43d97a; }
.status-paused { background: rgba(100,116,139,0.15); color: #94a3b8; border: 1px solid #475569; }
.status-error  { background: rgba(255,82,82,0.15);  color: #ff5252; border: 1px solid #ff5252; }

/* ── Confidence bar ── */
.conf-bar-bg { background: #1a2440; border-radius: 6px; height: 8px; margin-top: 6px; }
.conf-bar-fg { height: 8px; border-radius: 6px; transition: width 0.4s; }
</style>
""", unsafe_allow_html=True)


# ── Session State Init ─────────────────────────────────────────────────
def _init_state():
    defaults = {
        "running":        False,
        "packets":        0,
        "anomalies":      0,
        "blocked":        0,
        "log":            deque(maxlen=MAX_LOG),
        "chart_labels":   deque(maxlen=MAX_CHART),
        "chart_anomaly":  deque(maxlen=MAX_CHART),
        "chart_normal":   deque(maxlen=MAX_CHART),
        "action_counts":  {"ALLOW": 0, "ALERT": 0, "RATE_LIMIT": 0, "BLOCK": 0},
        "last_packet":    None,
        "last_response":  None,
        "api_ok":         False,
        "df_index":       0,
        "df":             None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Helper: API health check ───────────────────────────────────────────
def check_api():
    try:
        r = requests.get(HEALTH_URL, timeout=2)
        return r.status_code == 200 and r.json().get("models_loaded", False)
    except Exception:
        return False


# ── Helper: load CSV ───────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    try:
        df = pd.read_csv(DATA_PATH)
        # Fill NaN
        df = df.fillna(0)
        return df
    except Exception as e:
        st.error(f"Cannot load {DATA_PATH}: {e}")
        return pd.DataFrame()


# ── Helper: send one packet ────────────────────────────────────────────
def send_packet(row: dict):
    try:
        resp = requests.post(API_URL, json=row, timeout=5)
        if resp.status_code == 200:
            return resp.json()
        return None
    except Exception:
        return None


# ── Helper: action colour ─────────────────────────────────────────────
ACTION_ICONS = {
    "ALLOW":      "✅",
    "ALERT":      "⚠️",
    "RATE_LIMIT": "🔶",
    "BLOCK":      "🔴",
}


# ══════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════

# ── Title row ─────────────────────────────────────────────────────────
title_col, status_col = st.columns([4, 1])
with title_col:
    st.markdown("## 🛡️ NIDS  —  Real-Time Intrusion Detection Dashboard")

with status_col:
    api_ok = check_api()
    st.session_state["api_ok"] = api_ok
    status_html = (
        '<span class="status-pill status-live">⬤ API ONLINE</span>'
        if api_ok else
        '<span class="status-pill status-error">⬤ API OFFLINE</span>'
    )
    st.markdown(f"<div style='text-align:right;padding-top:14px'>{status_html}</div>",
                unsafe_allow_html=True)

# ── Pipeline banner ────────────────────────────────────────────────────
st.markdown("""
<div class="pipeline-wrap">
  <div class="pipe-node">📡 Data Stream</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-node">🔌 API /predict</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-node">🧠 ML Model</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-node">⚙️ Decision Engine</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-node">🚦 Action</div>
  <div class="pipe-arrow">→</div>
  <div class="pipe-node">📊 Dashboard</div>
</div>
""", unsafe_allow_html=True)

# ── Control buttons ────────────────────────────────────────────────────
btn_col1, btn_col2, btn_col3, btn_col4 = st.columns([1, 1, 1, 5])
with btn_col1:
    start_clicked = st.button("▶  Start", use_container_width=True,
                               type="primary", disabled=st.session_state["running"])
with btn_col2:
    stop_clicked  = st.button("⏸  Stop",  use_container_width=True,
                               disabled=not st.session_state["running"])
with btn_col3:
    reset_clicked = st.button("🔄  Reset", use_container_width=True,
                               disabled=st.session_state["running"])

if start_clicked:
    if not api_ok:
        st.error("⚠️ API is offline. Start the FastAPI server first:\n```\nuvicorn api_server:app --host 127.0.0.1 --port 8000\n```")
    else:
        st.session_state["running"] = True
        st.rerun()

if stop_clicked:
    st.session_state["running"] = False
    st.rerun()

if reset_clicked:
    try:
        requests.post(RESET_URL, timeout=2)
    except Exception:
        pass
    # Clear local state (preserve df cache)
    for k in ["packets", "anomalies", "blocked", "log",
              "chart_labels", "chart_anomaly", "chart_normal",
              "action_counts", "last_packet", "last_response", "df_index"]:
        del st.session_state[k]
    _init_state()
    st.rerun()

st.markdown("<hr style='border-color:#1a2440;margin:6px 0 14px 0'>", unsafe_allow_html=True)

# ── Live metrics row ───────────────────────────────────────────────────
m1, m2, m3, m4, m5 = st.columns(5)

def _metric(col, val, label, colour):
    col.markdown(
        f"""<div class="metric-card">
               <div class="metric-val {colour}">{val}</div>
               <div class="metric-lbl">{label}</div>
            </div>""",
        unsafe_allow_html=True,
    )

_metric(m1, st.session_state["packets"],   "Packets Processed",  "c-blue")
_metric(m2, st.session_state["anomalies"], "Anomalies Detected", "c-orange")
_metric(m3, st.session_state["blocked"],   "Blocked",            "c-red")
ac = st.session_state["action_counts"]
_metric(m4, ac.get("ALERT", 0) + ac.get("RATE_LIMIT", 0), "Alerted / Rate-Limited", "c-purple")
total = max(st.session_state["packets"], 1)
pct = round(st.session_state["anomalies"] / total * 100, 1)
_metric(m5, f"{pct}%", "Anomaly Rate", "c-green" if pct < 30 else "c-orange")

st.markdown("")  # spacer

# ── Main content: left feed | right log+charts ─────────────────────────
left_col, right_col = st.columns([2, 3])

# ── Left: incoming packet + prediction ────────────────────────────────
with left_col:
    st.markdown('<div class="sec-label">📡 Incoming Traffic (Live Feed)</div>', unsafe_allow_html=True)
    packet_ph = st.empty()

    st.markdown('<div class="sec-label" style="margin-top:16px">🧠 Prediction Output</div>', unsafe_allow_html=True)
    pred_ph = st.empty()

    st.markdown('<div class="sec-label" style="margin-top:16px">🚦 Action Taken</div>', unsafe_allow_html=True)
    action_ph = st.empty()

# ── Right: log + charts ────────────────────────────────────────────────
with right_col:
    st.markdown('<div class="sec-label">📜 Real-Time Event Log</div>', unsafe_allow_html=True)
    log_ph = st.empty()

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.markdown('<div class="sec-label" style="margin-top:16px">📈 Anomalies Over Time</div>', unsafe_allow_html=True)
        timechart_ph = st.empty()
    with chart_col2:
        st.markdown('<div class="sec-label" style="margin-top:16px">📊 Attack vs Normal</div>', unsafe_allow_html=True)
        barchart_ph = st.empty()


# ══════════════════════════════════════════════════════════════════════
# RENDER helpers (called every cycle)
# ══════════════════════════════════════════════════════════════════════

def render_packet(pkt: dict):
    if not pkt:
        packet_ph.markdown(
            '<div class="packet-card" style="color:#3a4a66;font-style:italic">Waiting for first packet…</div>',
            unsafe_allow_html=True)
        return
    rows = [
        ("src_ip",        pkt.get("src_ip",        "—")),
        ("dst_ip",        pkt.get("dst_ip",        "—")),
        ("protocol",      pkt.get("protocol_type", "—")),
        ("service",       pkt.get("service",       "—")),
        ("flag",          pkt.get("flag",          "—")),
        ("src_bytes",     pkt.get("src_bytes",      0)),
        ("dst_bytes",     pkt.get("dst_bytes",      0)),
        ("duration",      pkt.get("duration",       0)),
        ("ground truth (simulation only)", pkt.get("label", "?")),
    ]
    inner = "".join(
        f'<div><span style="color:#3a5a80">{k:<22}</span>'
        f'<span class="val">{v}</span></div>'
        for k, v in rows
    )
    packet_ph.markdown(f'<div class="packet-card">{inner}</div>', unsafe_allow_html=True)


def render_prediction(resp: dict):
    if not resp:
        pred_ph.markdown(
            '<div class="pred-card" style="color:#3a4a66;font-style:italic">No prediction yet.</div>',
            unsafe_allow_html=True)
        return

    rf_col  = "c-red" if resp["rf_prediction"] == "attack"  else "c-green"
    if_col  = "c-red" if resp["if_prediction"] == "anomaly" else "c-green"
    fin_col = "c-red" if resp["prediction"]    == "attack"  else "c-green"
    conf    = resp["confidence"]
    conf_w  = int(conf * 100)
    conf_c  = "#ff5252" if conf > 0.7 else ("#ffa726" if conf > 0.4 else "#43d97a")

    html = f"""
    <div class="pred-card">
      <div style="display:flex;gap:12px;margin-bottom:10px">
        <div style="flex:1">
          <div class="pred-label">Random Forest</div>
          <div class="pred-val {rf_col}">{resp["rf_prediction"].upper()}</div>
          <div style="font-size:0.72em;color:#5a6a88;margin-top:2px">conf: {resp["rf_confidence"]:.3f}</div>
        </div>
        <div style="flex:1">
          <div class="pred-label">Isolation Forest</div>
          <div class="pred-val {if_col}">{resp["if_prediction"].upper()}</div>
          <div style="font-size:0.72em;color:#5a6a88;margin-top:2px">score: {resp["if_score"]:.3f}</div>
        </div>
      </div>
      <div style="border-top:1px solid #1a2440;padding-top:10px">
        <div class="pred-label">Final Prediction</div>
        <div class="pred-val {fin_col}" style="font-size:1.6em">{resp["prediction"].upper()}</div>
        <div class="conf-bar-bg" style="margin-top:8px">
          <div class="conf-bar-fg" style="width:{conf_w}%;background:{conf_c}"></div>
        </div>
        <div style="font-size:0.72em;color:#5a6a88;margin-top:4px">
          Confidence: {conf:.1%} &nbsp;|&nbsp; Category: {resp["attack_category"]}
        </div>
      </div>
    </div>
    """
    pred_ph.markdown(html, unsafe_allow_html=True)


def render_action(resp: dict):
    if not resp:
        action_ph.markdown(
            '<div class="action-badge action-ALLOW" style="opacity:0.3">—</div>',
            unsafe_allow_html=True)
        return
    action = resp.get("action", "ALLOW")
    icon   = ACTION_ICONS.get(action, "❓")
    sev    = resp.get("severity", "LOW")
    reason = resp.get("reason", "")[:90]

    html = f"""
    <div class="action-badge action-{action}">{icon}  {action}</div>
    <div style="background:#0a1020;border:1px solid #1a2440;border-radius:8px;
                padding:10px 12px;font-size:0.76em;color:#6a7a99">
      <span style="color:#3a5080;text-transform:uppercase;font-size:0.85em;letter-spacing:1px">
        Severity:</span>
      <span style="color:#e0e6f0;font-weight:700;margin-left:6px">{sev}</span>
      <br>
      <span style="color:#3a5080;text-transform:uppercase;font-size:0.85em;letter-spacing:1px">
        Reason:</span>
      <span style="color:#8090b0;margin-left:6px">{reason}</span>
    </div>
    """
    action_ph.markdown(html, unsafe_allow_html=True)


def render_log():
    log = list(st.session_state["log"])
    if not log:
        log_ph.markdown(
            '<div class="log-wrap" style="color:#2a3a55;font-style:italic">Awaiting events…</div>',
            unsafe_allow_html=True)
        return
    lines = ""
    for entry in reversed(log):
        a   = entry["action"]
        cls = f"log-{a}"
        ico = ACTION_ICONS.get(a, "❓")
        lines += (
            f'<div>'
            f'<span class="log-ts">[{entry["time"]}]</span> '
            f'<span class="{cls}">{ico} {entry["label"]:<10} → {a}</span>'
            f'</div>'
        )
    log_ph.markdown(f'<div class="log-wrap">{lines}</div>', unsafe_allow_html=True)


def render_charts():
    labels   = list(st.session_state["chart_labels"])
    anomaly  = list(st.session_state["chart_anomaly"])
    normal_c = list(st.session_state["chart_normal"])

    # Anomaly over time
    fig1 = go.Figure()
    if labels:
        fig1.add_trace(go.Scatter(
            x=labels, y=anomaly,
            mode="lines+markers",
            line=dict(color="#ff5252", width=2),
            marker=dict(size=4),
            fill="tozeroy",
            fillcolor="rgba(255,82,82,0.1)",
            name="Anomalies",
        ))
    fig1.update_layout(
        paper_bgcolor="#060b12", plot_bgcolor="#060b12",
        margin=dict(l=10, r=10, t=10, b=30),
        height=200,
        xaxis=dict(showticklabels=False, gridcolor="#1a2440", color="#3a4a66"),
        yaxis=dict(gridcolor="#1a2440", color="#3a4a66"),
        showlegend=False,
    )
    timechart_ph.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})

    # Attack vs Normal bar
    ac = st.session_state["action_counts"]
    cats   = ["ALLOW", "ALERT", "RATE_LIMIT", "BLOCK"]
    vals   = [ac.get(c, 0) for c in cats]
    colors = ["#43d97a", "#ffa726", "#ce93d8", "#ff5252"]

    fig2 = go.Figure(go.Bar(
        x=cats, y=vals,
        marker_color=colors,
        text=vals,
        textposition="outside",
        textfont=dict(color="#e0e6f0", size=11),
    ))
    fig2.update_layout(
        paper_bgcolor="#060b12", plot_bgcolor="#060b12",
        margin=dict(l=10, r=10, t=10, b=30),
        height=200,
        xaxis=dict(gridcolor="#1a2440", color="#5a7090", tickfont=dict(size=10)),
        yaxis=dict(gridcolor="#1a2440", color="#3a4a66"),
        showlegend=False,
    )
    barchart_ph.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════
# STREAMING LOOP
# ══════════════════════════════════════════════════════════════════════

# Initial render (static / last state)
render_packet(st.session_state["last_packet"])
render_prediction(st.session_state["last_response"])
render_action(st.session_state["last_response"])
render_log()
render_charts()

if st.session_state["running"]:
    # Load dataframe (cached)
    if st.session_state["df"] is None:
        df = load_data()
        if df.empty:
            st.error("Could not load demo_data.csv. Check the models/ directory.")
            st.session_state["running"] = False
            st.stop()
        st.session_state["df"] = df

    df  = st.session_state["df"]
    idx = st.session_state["df_index"]

    # Loop back when we reach the end
    if idx >= len(df):
        st.session_state["df_index"] = 0
        idx = 0

    row = df.iloc[idx].to_dict()
    st.session_state["df_index"] = idx + 1

    # Enrich with a fake source IP for variety
    src_ips = [
        "192.168.1.10", "10.0.0.55", "172.16.0.22",
        "192.168.2.100", "10.0.1.8", "203.0.113.42",
        "198.51.100.7",  "192.168.3.1",
    ]
    row["src_ip"]   = src_ips[idx % len(src_ips)]
    row["dst_ip"]   = "10.0.0.1"
    row["packet_id"] = f"PKT-{idx:06d}"
    row["timestamp"] = time.time()

    # POST to API
    resp = send_packet(row)

    if resp:
        # Update session state
        st.session_state["last_packet"]   = row
        st.session_state["last_response"] = resp
        st.session_state["packets"]      += 1

        action = resp.get("action", "ALLOW")
        st.session_state["action_counts"][action] = (
            st.session_state["action_counts"].get(action, 0) + 1
        )

        if action != "ALLOW":
            st.session_state["anomalies"] += 1
        if action == "BLOCK":
            st.session_state["blocked"] += 1

        # Log entry
        ts_str = datetime.now().strftime("%H:%M:%S")
        label  = resp.get("prediction", "?").upper()
        st.session_state["log"].append({
            "time":   ts_str,
            "label":  label,
            "action": action,
        })

        # Chart data
        t_label = datetime.now().strftime("%H:%M:%S")
        st.session_state["chart_labels"].append(t_label)
        st.session_state["chart_anomaly"].append(
            1 if action != "ALLOW" else 0
        )
        st.session_state["chart_normal"].append(
            1 if action == "ALLOW" else 0
        )

        # Re-render components
        render_packet(row)
        render_prediction(resp)
        render_action(resp)
        render_log()
        render_charts()

    else:
        st.warning("⚠️ API did not respond. Is the server running?")
        st.session_state["running"] = False

    # Wait then trigger next cycle via rerun
    time.sleep(DELAY)
    st.rerun()

else:
    # Show idle hint
    if st.session_state["packets"] == 0:
        if not api_ok:
            st.info(
                "**API server is not running.**\n\n"
                "Start it in a terminal:\n"
                "```bash\ncd nids_system\nuvicorn api_server:app --host 127.0.0.1 --port 8000\n```\n"
                "Then click **▶ Start** above."
            )
        else:
            st.info("API is online. Click **▶ Start** to begin the real-time simulation.")
