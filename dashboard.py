"""
dashboard.py  v2.0
Real-Time Network Anomaly Detection & Response Dashboard — Enhanced Edition
Panels: Adaptive Thresholds, Explainability, IP Profiling, WebSocket Status

Run with: streamlit run dashboard.py
"""

import time
import threading
import sys
import os

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

from actions import shared_state
from data_stream import get_stream
from preprocessing import StreamPreprocessor
from model_inference import ModelInference
from decision_engine import DecisionEngine
from actions import ActionExecutor, file_logger
from adaptive_threshold import adaptive_engine
from explainability import ExplainabilityEngine, ATTACK_SIGNATURES

st.set_page_config(
    page_title="🛡️ NIDS Live Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
body, .main { background: #0a0e1a; }
.block-container { padding-top: 1rem; }
.metric-card {
    background: linear-gradient(135deg, #1a1f35 0%, #0d1117 100%);
    border: 1px solid #2a3555; border-radius: 12px;
    padding: 18px 12px; text-align: center;
}
.metric-value { font-size: 2.2em; font-weight: 900; margin: 0; line-height: 1.1; }
.metric-label { font-size: 0.78em; color: #8892aa; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }
.metric-blue   { color: #4fc3f7; } .metric-green  { color: #66bb6a; }
.metric-red    { color: #ef5350; } .metric-orange { color: #ffa726; }
.metric-purple { color: #ab47bc; } .metric-cyan   { color: #26c6da; }
.section-header {
    font-size: 0.85em; font-weight: 700; color: #8892aa;
    text-transform: uppercase; letter-spacing: 2px;
    padding: 8px 0 6px 0; border-bottom: 1px solid #2a3555; margin-bottom: 10px;
}
.backend-alert-box {
    background: linear-gradient(135deg,#1a0808 0%,#2d1010 100%);
    border: 2px solid #ef5350; border-radius: 8px;
    padding: 12px; font-family: monospace; font-size: 0.80em;
    color: #ff8a80; margin-bottom: 8px;
}
.feat-bar-wrap { background: #1a2035; border-radius: 6px; padding: 8px 12px; margin: 4px 0; }
.feat-name { color: #90caf9; font-size: 0.82em; font-weight: 600; }
.feat-val  { color: #fff; font-weight: 700; font-size: 0.85em; }
.adaptive-pill {
    display: inline-block; background: #1a2035;
    border: 1px solid #4fc3f7; border-radius: 6px;
    padding: 4px 12px; font-size: 0.80em; color: #4fc3f7; margin: 3px;
}
.adaptive-pill.changed { border-color: #ffa726; color: #ffa726; }
.blocked-ip-tag {
    display: inline-block; background: rgba(239,83,80,0.2); color: #ef5350;
    border: 1px solid #ef5350; padding: 2px 8px; border-radius: 4px;
    font-family: monospace; font-size: 0.78em; margin: 2px;
}
</style>
""", unsafe_allow_html=True)

_MAX_EXPLAIN = 5


class PipelineController:
    """One pipeline per server process. Streamlit re-runs this script on every
    refresh, so anything stored in plain module globals would be reset; this
    object is cached with st.cache_resource and survives re-runs."""

    def __init__(self):
        self.engine = DecisionEngine()
        self.explainer = None
        self.explanations = []
        self.running = threading.Event()   # set = streaming, clear = paused
        self.thread = None
        self.error = None
        self.lock = threading.Lock()

    def start(self, models_dir="models", delay=0.08):
        self.running.set()
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.error = None
                self.thread = threading.Thread(
                    target=_run_pipeline, args=(self, models_dir, delay), daemon=True
                )
                self.thread.start()

    def pause(self):
        self.running.clear()
        shared_state.set_stream_active(False)


@st.cache_resource
def get_controller() -> PipelineController:
    return PipelineController()


_ctl = get_controller()
_decision_engine = _ctl.engine
_recent_explanations = _ctl.explanations


def _run_pipeline(ctl, models_dir="models", delay=0.08):
    try:
        preprocessor = StreamPreprocessor(models_dir)
        inference = ModelInference(models_dir)
        loaded = preprocessor.load() and inference.load()
    except Exception as e:  # e.g. scikit-learn version mismatch when unpickling
        loaded = False
        ctl.error = f"Model loading failed: {type(e).__name__}: {e}"
    if not loaded:
        ctl.error = ctl.error or f"Model files not found in '{models_dir}/'"
        print(f"[pipeline] {ctl.error}")
        shared_state.set_stream_active(False)
        return
    _decision_engine = ctl.engine
    ctl.explainer = _explainer = ExplainabilityEngine.from_model(
        feature_names=preprocessor.feature_names,
        rf_model=inference.rf,
    )
    try:
        from websocket_server import start_ws_server
        start_ws_server()
    except Exception as e:
        print(f"[ws] WebSocket server unavailable: {e}")
    shared_state.set_stream_active(True)
    csv_path = os.path.join(models_dir, "demo_data.csv")
    stream = get_stream(delay=delay, csv_path=csv_path)
    for packet in stream:
        if not ctl.running.is_set():
            shared_state.set_stream_active(False)
            ctl.running.wait()
            shared_state.set_stream_active(True)
        try:
            src_ip = packet.get("src_ip", "")
            blocked = _decision_engine.get_blocked_ips()
            if src_ip in blocked:
                shared_state.record_event({
                    "event_type": "BLOCKED_FLOW", "timestamp": time.time(),
                    "timestamp_str": datetime.now().strftime("%H:%M:%S"),
                    "src_ip": src_ip, "dst_ip": packet.get("dst_ip", ""),
                    "action": "BLOCK", "severity": "CRITICAL", "severity_score": 5,
                    "reason": "Pre-blocked IP dropped", "prediction": "blocked",
                    "attack_category": "blocked", "rf_confidence": 1.0, "if_score": -1.0,
                    "escalated": False, "is_repeated_offender": True,
                    "top_features": [], "src_bytes": 0, "dst_bytes": 0,
                    "protocol": "", "service": "",
                })
                continue
            X_scaled, meta = preprocessor.transform(packet)
            result = inference.predict(X_scaled, feature_names=meta["feature_names"])
            result.attack_category = "attack" if result.is_attack else "normal"
            decision = _decision_engine.decide(result, src_ip)
            adaptive_engine.record(src_ip, result.rf_confidence, result.if_score, decision.action)
            event = ActionExecutor.execute(decision, meta, result, _decision_engine.get_blocked_ips())
            file_logger.log(event)
            if decision.action in ("BLOCK", "RATE_LIMIT") and _explainer:
                try:
                    exp = _explainer.explain(X_scaled, meta, decision, result)
                    ctl.explanations.insert(0, exp)
                    del ctl.explanations[_MAX_EXPLAIN:]
                except Exception:
                    pass
            try:
                from websocket_server import ws_hub
                ws_hub.broadcast(event)
            except Exception:
                pass
        except Exception as e:
            print(f"[pipeline] Error: {e}")


def render_sidebar():
    st.sidebar.markdown("## ⚙️ Dashboard Controls")
    c1, c2 = st.sidebar.columns(2)
    if c1.button("▶ Start", use_container_width=True, disabled=_ctl.running.is_set()):
        _ctl.start()
        st.rerun()
    if c2.button("⏸ Pause", use_container_width=True, disabled=not _ctl.running.is_set()):
        _ctl.pause()
        st.rerun()
    st.sidebar.caption("Streaming simulated traffic" if _ctl.running.is_set() else "Simulation paused")
    st.sidebar.slider("Refresh Rate (s)", 1, 5, 2, key="refresh_rate")
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 🔗 Services")
    st.sidebar.markdown("| Service | Endpoint |\n|---------|----------|\n| Dashboard | :8501 |\n| WebSocket | ws://:8765 |\n| Mock Backend | :8001 |")
    st.sidebar.markdown("---")
    st.sidebar.markdown("## 📖 Action Legend")
    st.sidebar.markdown("🔴 **BLOCK** — dropped immediately\n🟡 **RATE_LIMIT** — throttled\n🟠 **ALERT_ONLY** — monitored\n🟢 **ALLOW** — normal traffic\n⬆️ **ESCALATED** — repeat offense")
    st.sidebar.markdown("---")
    adaptive_stats = adaptive_engine.get_stream_stats()
    if adaptive_stats.get("burst_active"):
        st.sidebar.error("🚨 ATTACK BURST DETECTED\nThresholds auto-tightened!")
    else:
        st.sidebar.success("🛡️ System: Normal Operation")


def render_metrics(metrics, blocked_ips):
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    cards = [
        (c1, f"{metrics['total_packets']:,}", "📦 Packets", "metric-blue"),
        (c2, f"{metrics['normal_count']:,}", "🟢 Normal", "metric-green"),
        (c3, f"{metrics['attack_count']:,}", "⚠️ Attacks", "metric-orange"),
        (c4, f"{metrics['blocked_count']:,}", "🔴 Blocked", "metric-red"),
        (c5, f"{len(blocked_ips)}", "🚫 IPs Blocked", "metric-purple"),
        (c6, f"{metrics.get('alert_count', 0):,}", "🔔 Alerts", "metric-cyan"),
    ]
    for col, val, label, cls in cards:
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-value {cls}">{val}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)


def render_adaptive_panel():
    st.markdown('<div class="section-header">🧠 Adaptive Threshold Engine — Live Tuning</div>', unsafe_allow_html=True)
    stats = adaptive_engine.get_stream_stats()
    hist = adaptive_engine.get_threshold_history()
    burst = stats.get("burst_active", False)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        cls = "changed" if burst else ""
        st.markdown(f'<div class="adaptive-pill {cls}">{"🚨 BURST MODE" if burst else "✅ Normal Mode"}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="adaptive-pill">RF Block thresh: <b>{stats["current_rf_block"]}</b></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="adaptive-pill">IF Block thresh: <b>{stats["current_if_block"]}</b></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="adaptive-pill">Escalate @ <b>{stats["repeat_escalate"]}</b> alerts</div>', unsafe_allow_html=True)
    with c5:
        h = stats.get("hostile_ips", 0)
        total_p = stats.get("total_ips_profiled", 0)
        cls2 = "changed" if h > 0 else ""
        st.markdown(f'<div class="adaptive-pill {cls2}">{h} hostile / {total_p} profiled IPs</div>', unsafe_allow_html=True)
    if hist:
        rows = []
        for h in reversed(hist[-8:]):
            ts = datetime.fromtimestamp(h["ts"]).strftime("%H:%M:%S")
            rows.append({"Time": ts, "Direction": "🔺 Tightened" if h["trigger"] == "tighten" else "🔻 Relaxed",
                         "Old RF": h["old_rf_block"], "New RF": h["new_rf_block"],
                         "Attack Rate": f"{h['attack_rate']:.1%}", "Reason": h.get("reason", "")})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=150)
    else:
        st.caption("Auto-tuning every 10s based on rolling attack rate. History will appear here.")


def render_charts(timeline, events):
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="section-header">📈 Live Traffic Stream (5s buckets)</div>', unsafe_allow_html=True)
        if timeline:
            df_tl = pd.DataFrame(timeline)
            df_tl["ts"] = pd.to_datetime(df_tl["ts"], unit="s")
            df_tl["bucket"] = df_tl["ts"].dt.floor("5s")
            counts = df_tl.groupby(["bucket", "action"]).size().reset_index(name="count")
            colors = {"ALLOW": "#66bb6a", "ALERT_ONLY": "#ffee58", "RATE_LIMIT": "#ffa726", "BLOCK": "#ef5350"}
            fig = go.Figure()
            for action in ["ALLOW", "ALERT_ONLY", "RATE_LIMIT", "BLOCK"]:
                sub = counts[counts["action"] == action]
                if not sub.empty:
                    fig.add_trace(go.Bar(x=sub["bucket"], y=sub["count"], name=action, marker_color=colors[action], opacity=0.88))
            fig.update_layout(barmode="stack", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.9)",
                              font_color="#c5cee0", legend=dict(orientation="h", y=1.08, font=dict(size=10)),
                              margin=dict(l=5, r=5, t=5, b=30), height=220,
                              xaxis=dict(gridcolor="#2a3555", tickfont=dict(size=9)), yaxis=dict(gridcolor="#2a3555"))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Waiting for data stream...")
    with col2:
        st.markdown('<div class="section-header">📉 IsolationForest Anomaly Score</div>', unsafe_allow_html=True)
        if events:
            df_ev = pd.DataFrame(events)
            if "if_score" in df_ev.columns:
                df_ev_f = df_ev[df_ev["action"] != "ALLOW"].tail(120).copy()
                if not df_ev_f.empty:
                    df_ev_f["ts"] = pd.to_datetime(df_ev_f["timestamp"], unit="s")
                    sv = df_ev_f.get("severity_score", pd.Series([1] * len(df_ev_f)))
                    fig3 = go.Figure()
                    fig3.add_hline(y=-0.15, line_dash="dash", line_color="#ef5350", annotation_text="BLOCK", annotation_font_size=9, annotation_font_color="#ef5350")
                    fig3.add_hline(y=-0.05, line_dash="dot", line_color="#ffa726", annotation_text="ALERT", annotation_font_size=9, annotation_font_color="#ffa726")
                    fig3.add_trace(go.Scatter(x=df_ev_f["ts"], y=df_ev_f["if_score"], mode="markers+lines",
                        marker=dict(color=sv, colorscale=[[0,"#66bb6a"],[0.5,"#ffa726"],[1,"#ef5350"]], size=6, showscale=False),
                        line=dict(color="#4fc3f7", width=1, dash="dot")))
                    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.9)",
                        font_color="#c5cee0", margin=dict(l=5, r=5, t=5, b=25), height=220, showlegend=False,
                        xaxis=dict(gridcolor="#2a3555", tickfont=dict(size=9)),
                        yaxis=dict(gridcolor="#2a3555", title=dict(text="IF Score", font=dict(size=10))))
                    st.plotly_chart(fig3, use_container_width=True)


def render_explainability():
    st.markdown('<div class="section-header">🔍 Packet Explainability — Why Was This Flagged?</div>', unsafe_allow_html=True)
    if not _recent_explanations:
        st.info("Explanations for BLOCK/RATE_LIMIT events will appear here as they are detected.")
        return
    for exp in _recent_explanations[:3]:
        expanded = exp == _recent_explanations[0]
        with st.expander(
            f"🔴 {exp.packet_id} | {exp.src_ip} | {exp.attack_category.upper()} | {exp.severity} ({exp.severity_score}/5) | RF={exp.rf_confidence:.3f}",
            expanded=expanded,
        ):
            col_l, col_r = st.columns([3, 2])
            with col_l:
                st.markdown("**📖 Narrative**")
                st.markdown(f"_{exp.narrative}_")
                st.markdown(f"**🎯 Attack Type:** {exp.attack_description}")
                if exp.mitre_technique:
                    st.code(exp.mitre_technique, language=None)
                st.markdown(f"**💊 Remediation:** {exp.remediation}")
                if exp.indicators_matched:
                    st.markdown("**🔎 Indicators Matched:**")
                    for ind in exp.indicators_matched:
                        st.markdown(f"- ⚡ {ind}")
                st.caption(exp.if_narrative)
            with col_r:
                st.markdown("**📊 Top Feature Contributions:**")
                for feat in exp.top_features[:5]:
                    bar_w = min(100, int(abs(feat["scaled_value"]) * 35))
                    bar_c = "#ef5350" if feat["scaled_value"] > 0 else "#4fc3f7"
                    st.markdown(f'<div class="feat-bar-wrap"><span class="feat-name">{feat["label"]}</span>'
                                f'<span style="float:right;color:{bar_c}" class="feat-val">{feat["direction"]}</span><br>'
                                f'<div style="background:{bar_c};width:{bar_w}%;height:3px;border-radius:2px;margin:3px 0;"></div>'
                                f'<span style="color:#78909c;font-size:0.75em">scaled={feat["scaled_value"]:.3f}</span></div>',
                                unsafe_allow_html=True)


def render_ip_profiling():
    st.markdown('<div class="section-header">🌐 IP Behavioral Profiling</div>', unsafe_allow_html=True)
    profiles = adaptive_engine.get_all_profiles()
    if not profiles:
        st.info("IP profiles will appear here as traffic is processed.")
        return
    rows = []
    for ip, p in sorted(profiles.items(), key=lambda x: x[1].threat_level, reverse=True)[:15]:
        rows.append({
            "IP": ip, "Threat": p.get_threat_label(), "Threat Lvl": f"{p.threat_level:.2f}",
            "Alerts": p.total_alerts, "Blocks": p.total_blocks,
            "Hostile": "🔴 YES" if p.is_hostile else "✅ No",
            "RF Thresh": f"{p.personal_rf_threshold:.3f}", "IF Thresh": f"{p.personal_if_threshold:.3f}",
            "Last Seen": datetime.fromtimestamp(p.last_seen).strftime("%H:%M:%S"),
        })
    if rows:
        df_p = pd.DataFrame(rows)
        def color_threat(row):
            c = {"CRITICAL": "background: rgba(239,83,80,0.2)", "HIGH": "background: rgba(255,167,38,0.18)",
                 "MEDIUM": "background: rgba(255,238,88,0.12)", "LOW": ""}
            return [c.get(row["Threat"], "")] * len(row)
        st.dataframe(df_p.style.apply(color_threat, axis=1), use_container_width=True, height=250)


def render_alerts_and_blocked(alerts, blocked_ips):
    col_al, col_bl = st.columns([3, 2])
    with col_al:
        st.markdown('<div class="section-header">🚨 Live Alert Feed</div>', unsafe_allow_html=True)
        if shared_state.last_backend_alert:
            ba = shared_state.last_backend_alert
            st.markdown(f'<div class="backend-alert-box">⚡ BACKEND ALERT &nbsp;|&nbsp; {ba.get("event_type")} &nbsp;|&nbsp; {ba.get("severity_level")} &nbsp;|&nbsp; src={ba.get("source_ip")} &nbsp;|&nbsp; action={ba.get("action_taken")} &nbsp;|&nbsp; {ba.get("timestamp")}</div>', unsafe_allow_html=True)
        if alerts:
            rows = []
            for ev in reversed(alerts[-30:]):
                rows.append({"Time": ev.get("timestamp_str",""), "Src IP": ev.get("src_ip",""),
                             "Action": ev.get("action",""), "Severity": ev.get("severity",""),
                             "Category": ev.get("attack_category",""),
                             "RF": f"{ev.get('rf_confidence',0):.3f}", "IF": f"{ev.get('if_score',0):.3f}",
                             "⬆️": "⬆️" if ev.get("escalated") else ""})
            df_a = pd.DataFrame(rows)
            def color_row(row):
                c = {"CRITICAL": "background: rgba(239,83,80,0.2)", "HIGH": "background: rgba(255,167,38,0.18)",
                     "MEDIUM": "background: rgba(255,238,88,0.12)", "LOW": "background: rgba(102,187,106,0.10)"}
                return [c.get(row["Severity"], "")] * len(row)
            st.dataframe(df_a.style.apply(color_row, axis=1), use_container_width=True, height=300)
        else:
            st.info("No alerts yet — monitoring traffic...")
    with col_bl:
        st.markdown('<div class="section-header">🚫 Blocked IP Registry</div>', unsafe_allow_html=True)
        if blocked_ips:
            st.markdown(f"**{len(blocked_ips)} IP(s) permanently blocked**")
            tags = "".join(f'<span class="blocked-ip-tag">🔴 {ip}</span>' for ip in blocked_ips[-30:])
            st.markdown(tags, unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            target = st.selectbox("Unblock an IP:", ["— select —"] + blocked_ips)
            if target != "— select —":
                if st.button(f"🔓 Unblock {target}", type="secondary"):
                    _decision_engine.unblock_ip(target)
                    st.success(f"✅ {target} unblocked")
                    st.rerun()
            block_rows = [{"IP": ip, "Alerts": _decision_engine.get_profile(ip).total_alerts,
                           "Blocks": _decision_engine.get_profile(ip).total_blocks} for ip in blocked_ips[-12:]]
            if block_rows:
                st.dataframe(pd.DataFrame(block_rows), use_container_width=True, height=200)
        else:
            st.markdown('<div style="text-align:center;color:#4caf50;padding:30px 10px"><div style="font-size:2.5em">✅</div>No IPs currently blocked</div>', unsafe_allow_html=True)


def render_status_bar(metrics):
    st.markdown('<div class="section-header">⚙️ System Status</div>', unsafe_allow_html=True)
    cols = st.columns(6)
    stream_ok = metrics.get("stream_active", False)
    uptime = int(time.time() - metrics.get("start_time", time.time()))
    det_rate = round(metrics["attack_count"] / max(1, metrics["total_packets"]) * 100, 1)
    last_ts = metrics.get("last_alert_ts")
    last_str = datetime.fromtimestamp(last_ts).strftime("%H:%M:%S") if last_ts else "—"
    try:
        from websocket_server import ws_hub
        ws_info = f"🔗 {ws_hub.client_count} clients | {ws_hub.total_sent} sent"
    except Exception:
        ws_info = "ws://localhost:8765"
    items = [("Models", "RF + IF ✓" if stream_ok else "❌ Not loaded"),
             ("Stream", "🟢 Active" if stream_ok else "🔴 Stopped"),
             ("WebSocket", ws_info), ("Uptime", f"⏱️ {uptime}s"),
             ("Last Alert", f"🕐 {last_str}"), ("Detection Rate", f"📊 {det_rate}%")]
    for col, (label, val) in zip(cols, items):
        with col:
            st.markdown(f"**{label}**\n\n{val}")


def main():
    if "auto_started" not in st.session_state:   # start once per visitor session
        st.session_state.auto_started = True
        _ctl.start()
    render_sidebar()
    if _ctl.error:
        st.error(f"⚠️ Pipeline could not start: {_ctl.error}")
    st.markdown("""
    <div style="background:linear-gradient(90deg,#0d1117 0%,#1a2035 50%,#0d1117 100%);
                border-bottom:2px solid #2a3555;padding:16px 24px;margin-bottom:16px;border-radius:0 0 12px 12px;">
      <h1 style="margin:0;font-size:1.5em;letter-spacing:2px;">🛡️ Real-Time Network Anomaly Detection &amp; Response System</h1>
      <p style="margin:4px 0 0 0;color:#8892aa;font-size:0.82em;">
        KDD Cup 1999 &nbsp;|&nbsp; RandomForest + IsolationForest &nbsp;|&nbsp;
        Adaptive Blocking &nbsp;|&nbsp; Explainability &nbsp;|&nbsp; WebSocket Streaming
      </p>
    </div>""", unsafe_allow_html=True)

    metrics = shared_state.get_metrics()
    alerts = shared_state.get_alerts(n=100)
    timeline = shared_state.get_timeline()
    events = shared_state.get_events(n=200)
    blocked_ips = _decision_engine.get_blocked_ips()

    render_metrics(metrics, blocked_ips)
    st.markdown("---")
    render_adaptive_panel()
    st.markdown("---")
    render_charts(timeline, events)
    st.markdown("---")
    render_explainability()
    st.markdown("---")
    render_ip_profiling()
    st.markdown("---")
    render_alerts_and_blocked(alerts, blocked_ips)
    st.markdown("---")
    render_status_bar(metrics)
    st.markdown('<div style="text-align:center;color:#2a3555;font-size:0.72em;margin-top:20px;padding:8px;border-top:1px solid #2a3555;">NIDS v2.0 — KDD 1999 | RF+IF | Adaptive Thresholds | Explainability | MITRE ATT&amp;CK | WebSocket</div>', unsafe_allow_html=True)

    refresh = st.session_state.get("refresh_rate", 2)
    time.sleep(refresh)
    st.rerun()


if __name__ == "__main__":
    main()
