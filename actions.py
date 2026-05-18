"""
actions.py
Implements:
  - IP blocking (in-memory global blocked list)
  - Rate limiting (token bucket per IP)
  - Structured logging (in-memory + file)
  - Backend alert dispatch (terminal + optional HTTP POST)
"""

import time
import json
import threading
from collections import defaultdict, deque
from typing import Dict, List, Any, Optional
from datetime import datetime


# ─────────────────────────────────────────────────────────
# Global shared state (thread-safe)
# ─────────────────────────────────────────────────────────
class SharedState:
    """Thread-safe shared state between pipeline and dashboard."""

    def __init__(self, max_log=1000):
        self._lock = threading.Lock()
        self.event_log: deque = deque(maxlen=max_log)
        self.alert_log: deque = deque(maxlen=200)
        self.metrics = {
            "total_packets": 0,
            "normal_count": 0,
            "attack_count": 0,
            "blocked_count": 0,
            "alert_count": 0,
            "stream_active": False,
            "last_alert_ts": None,
            "start_time": time.time(),
        }
        # Time-series for charts
        self.timeline: deque = deque(maxlen=500)
        self.last_backend_alert: Optional[dict] = None

    def record_event(self, event: dict):
        with self._lock:
            self.event_log.append(event)
            self.metrics["total_packets"] += 1
            if event.get("action") == "ALLOW":
                self.metrics["normal_count"] += 1
            else:
                self.metrics["attack_count"] += 1
                if event.get("action") == "BLOCK":
                    self.metrics["blocked_count"] += 1
                self.metrics["alert_count"] += 1
                self.metrics["last_alert_ts"] = event.get("timestamp")
                self.alert_log.append(event)

            self.timeline.append({
                "ts": event.get("timestamp", time.time()),
                "action": event.get("action", "ALLOW"),
                "severity": event.get("severity", "LOW"),
            })

    def get_metrics(self):
        with self._lock:
            return dict(self.metrics)

    def get_events(self, n=50):
        with self._lock:
            return list(self.event_log)[-n:]

    def get_alerts(self, n=50):
        with self._lock:
            return list(self.alert_log)[-n:]

    def get_timeline(self):
        with self._lock:
            return list(self.timeline)

    def set_stream_active(self, active: bool):
        with self._lock:
            self.metrics["stream_active"] = active


# Singleton shared state
shared_state = SharedState()


# ─────────────────────────────────────────────────────────
# Rate Limiter (token bucket per IP)
# ─────────────────────────────────────────────────────────
class RateLimiter:
    def __init__(self, max_per_window: int = 5, window_seconds: int = 10):
        self.max_per_window = max_per_window
        self.window = window_seconds
        self._buckets: Dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def is_rate_limited(self, ip: str) -> bool:
        with self._lock:
            now = time.time()
            bucket = self._buckets[ip]
            cutoff = now - self.window
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_per_window:
                return True
            bucket.append(now)
            return False


rate_limiter = RateLimiter(max_per_window=8, window_seconds=10)


# ─────────────────────────────────────────────────────────
# Action Executor
# ─────────────────────────────────────────────────────────
class ActionExecutor:
    """
    Executes security actions and dispatches alerts.
    """

    BACKEND_URL: Optional[str] = None  # Set to FastAPI URL if running

    @staticmethod
    def execute(
        decision,
        meta: dict,
        result,
        blocked_ips: List[str],
    ) -> dict:
        """
        Execute the decision action and build a structured event log entry.
        Returns the event dict.
        """
        action = decision.action
        severity = decision.severity
        src_ip = meta.get("src_ip", "0.0.0.0")
        dst_ip = meta.get("dst_ip", "0.0.0.0")
        now = time.time()
        ts_str = datetime.fromtimestamp(now).strftime("%H:%M:%S.%f")[:-3]

        # ── Build structured event ─────────────────────────────────
        event = {
            "event_type": "BLOCKED_FLOW" if action == "BLOCK"
                          else ("ATTACK" if action in ("ALERT_ONLY", "RATE_LIMIT") else "NORMAL"),
            "packet_id": meta.get("packet_id", ""),
            "timestamp": now,
            "timestamp_str": ts_str,
            "src_ip": src_ip,
            "dst_ip": dst_ip,
            "protocol": meta.get("protocol", "?"),
            "service": meta.get("service", "?"),
            "prediction": result.rf_label,
            "attack_category": decision.attack_category or result.attack_category,
            "rf_confidence": round(result.rf_confidence, 4),
            "if_score": round(result.if_score, 4),
            "severity": severity,
            "severity_score": decision.severity_score,
            "action": action,
            "reason": decision.reason,
            "escalated": decision.escalated,
            "is_repeated_offender": decision.is_repeated_offender,
            "top_features": decision.top_features,
            "src_bytes": meta.get("src_bytes", 0),
            "dst_bytes": meta.get("dst_bytes", 0),
        }

        # ── Execute action ─────────────────────────────────────────
        if action == "BLOCK":
            if src_ip not in blocked_ips:
                blocked_ips.append(src_ip)
            ActionExecutor._terminal_alert(event, "🔴 BLOCKED")
            ActionExecutor._send_backend_alert(event)

        elif action == "RATE_LIMIT":
            _ = rate_limiter.is_rate_limited(src_ip)
            ActionExecutor._terminal_alert(event, "🟡 RATE-LIMITED")
            ActionExecutor._send_backend_alert(event)

        elif action == "ALERT_ONLY":
            ActionExecutor._terminal_alert(event, "🟠 ALERT")
            ActionExecutor._send_backend_alert(event)

        else:
            if meta.get("packet_id", "")[-2:] == "00":  # log 1% of normal
                ActionExecutor._terminal_normal(event)

        # Record to shared state
        shared_state.record_event(event)

        return event

    @staticmethod
    def _terminal_alert(event: dict, prefix: str):
        sep = "═" * 70
        print(f"\n{sep}")
        print(f"  {prefix}  [{event['timestamp_str']}]")
        print(f"  Src: {event['src_ip']}  →  Dst: {event['dst_ip']}")
        print(f"  Prediction : {event['prediction'].upper()}  |  Category: {event['attack_category']}")
        print(f"  RF Conf    : {event['rf_confidence']:.3f}  |  IF Score: {event['if_score']:.3f}")
        print(f"  Severity   : {event['severity']} ({event['severity_score']}/5)")
        print(f"  Action     : {event['action']}")
        print(f"  Reason     : {event['reason']}")
        if event.get("escalated"):
            print(f"  ⚠️  ESCALATED: Repeat offender auto-promoted to BLOCK")
        if event.get("top_features"):
            feats = ", ".join(f"{f[0]}={f[1]:.2f}" for f in event["top_features"])
            print(f"  Top Feats  : {feats}")
        print(f"{sep}")

    @staticmethod
    def _terminal_normal(event: dict):
        print(f"🟢 [{event['timestamp_str']}] NORMAL  src={event['src_ip']}  "
              f"RF={event['rf_confidence']:.2f}")

    @staticmethod
    def _send_backend_alert(event: dict):
        """
        Simulate sending to a backend system.
        Prints JSON-style BACKEND ALERT and optionally POSTs to FastAPI.
        """
        alert_payload = {
            "event_type": event["event_type"],
            "severity_level": event["severity"],
            "severity_score": event["severity_score"],
            "source_ip": event["src_ip"],
            "destination_ip": event["dst_ip"],
            "action_taken": event["action"],
            "prediction": event["prediction"],
            "rf_confidence": event["rf_confidence"],
            "if_anomaly_score": event["if_score"],
            "attack_category": event["attack_category"],
            "timestamp": event["timestamp_str"],
            "reason": event["reason"],
        }

        # Store in shared state for dashboard
        shared_state.last_backend_alert = alert_payload
        shared_state.metrics["last_alert_ts"] = event["timestamp"]

        print(f"\n  ╔══ BACKEND ALERT ══════════════════════════════════════╗")
        print(f"  ║  {json.dumps(alert_payload, indent=None)[:120]}")
        print(f"  ╚═══════════════════════════════════════════════════════╝")

        # Optional: HTTP POST to FastAPI mock backend
        if ActionExecutor.BACKEND_URL:
            try:
                import requests
                requests.post(
                    f"{ActionExecutor.BACKEND_URL}/alert",
                    json=alert_payload,
                    timeout=1,
                )
            except Exception:
                pass  # Silently ignore if backend not running


# ─────────────────────────────────────────────────────────
# File Logger (optional, append-only JSON lines)
# ─────────────────────────────────────────────────────────
class FileLogger:
    def __init__(self, path: str = "nids_log.jsonl"):
        self.path = path
        self._lock = threading.Lock()

    def log(self, event: dict):
        with self._lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(event) + "\n")


file_logger = FileLogger()
