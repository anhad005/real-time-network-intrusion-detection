"""
mock_backend.py
FastAPI mock backend that receives structured JSON alerts from the NIDS pipeline.
Run with: uvicorn mock_backend:app --port 8001

The NIDS will POST to this endpoint if BACKEND_URL is set in actions.py.
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from datetime import datetime
from collections import deque
import uvicorn
import json

app = FastAPI(title="NIDS Mock Backend", version="1.0")

# In-memory alert store
alert_store: deque = deque(maxlen=500)
stats = {
    "total_received": 0,
    "blocks": 0,
    "attacks": 0,
    "critical": 0,
}


@app.post("/alert")
async def receive_alert(request: Request):
    """Receive a structured JSON alert from the NIDS pipeline."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"status": "error", "msg": "invalid JSON"}, status_code=400)

    payload["received_at"] = datetime.now().isoformat()
    alert_store.append(payload)

    stats["total_received"] += 1
    if payload.get("action_taken") == "BLOCK":
        stats["blocks"] += 1
    if payload.get("event_type") == "ATTACK":
        stats["attacks"] += 1
    if payload.get("severity_level") == "CRITICAL":
        stats["critical"] += 1

    print(f"\n🔔 BACKEND RECEIVED ALERT:")
    print(f"   Type     : {payload.get('event_type')}")
    print(f"   Severity : {payload.get('severity_level')}")
    print(f"   Src IP   : {payload.get('source_ip')}")
    print(f"   Action   : {payload.get('action_taken')}")
    print(f"   RF Conf  : {payload.get('rf_confidence')}")

    return JSONResponse({"status": "ok", "alert_id": stats["total_received"]})


@app.get("/alerts")
async def get_alerts(limit: int = 50):
    """Get recent alerts."""
    return JSONResponse({
        "stats": stats,
        "alerts": list(alert_store)[-limit:],
    })


@app.get("/stats")
async def get_stats():
    return JSONResponse(stats)


@app.get("/", response_class=HTMLResponse)
async def index():
    """Simple HTML dashboard for the mock backend."""
    alerts_html = ""
    for a in reversed(list(alert_store)[-20:]):
        sev = a.get("severity_level", "LOW")
        color = {"CRITICAL": "#ef5350", "HIGH": "#ffa726", "MEDIUM": "#ffee58", "LOW": "#66bb6a"}.get(sev, "#888")
        alerts_html += f"""
        <tr>
          <td>{a.get('received_at', '')[:19]}</td>
          <td style="color:{color}"><b>{sev}</b></td>
          <td>{a.get('event_type', '')}</td>
          <td><code>{a.get('source_ip', '')}</code></td>
          <td><b>{a.get('action_taken', '')}</b></td>
          <td>{a.get('rf_confidence', 0):.3f}</td>
        </tr>"""

    return f"""<!DOCTYPE html>
<html>
<head>
  <title>NIDS Mock Backend</title>
  <meta http-equiv="refresh" content="2">
  <style>
    body {{ font-family: monospace; background: #0a0e1a; color: #c5cee0; padding: 20px; }}
    h1 {{ color: #4fc3f7; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th {{ background: #1a2035; padding: 8px; text-align: left; }}
    td {{ padding: 6px 8px; border-bottom: 1px solid #2a3555; }}
    .stat {{ display: inline-block; background: #1a2035; border: 1px solid #2a3555;
             border-radius: 8px; padding: 12px 20px; margin: 6px; min-width: 120px; text-align: center; }}
    .stat-val {{ font-size: 2em; font-weight: bold; color: #4fc3f7; }}
  </style>
</head>
<body>
  <h1>🛡️ NIDS Mock Backend — Alert Receiver</h1>
  <div>
    <div class="stat"><div class="stat-val">{stats['total_received']}</div>Total Alerts</div>
    <div class="stat"><div class="stat-val" style="color:#ef5350">{stats['blocks']}</div>Blocks</div>
    <div class="stat"><div class="stat-val" style="color:#ffa726">{stats['attacks']}</div>Attacks</div>
    <div class="stat"><div class="stat-val" style="color:#ab47bc">{stats['critical']}</div>Critical</div>
  </div>
  <br>
  <h3>Recent Alerts (auto-refresh 2s)</h3>
  <table>
    <tr><th>Time</th><th>Severity</th><th>Type</th><th>Source IP</th><th>Action</th><th>RF Conf</th></tr>
    {alerts_html}
  </table>
</body>
</html>"""


if __name__ == "__main__":
    print("🚀 Starting NIDS Mock Backend on http://localhost:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)
