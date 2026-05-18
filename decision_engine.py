"""
decision_engine.py
Combines RF + IF outputs into a unified, aggressive security decision.
Implements adaptive thresholds, severity computation, and IP profiling.
"""

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, Deque
from model_inference import InferenceResult


# ─────────────────────────────────────────────────────────
# Thresholds (tune for aggressiveness)
# ─────────────────────────────────────────────────────────
class Thresholds:
    RF_BLOCK        = 0.85   # RF confidence → BLOCK
    RF_RATE_LIMIT   = 0.50   # RF confidence → RATE_LIMIT
    IF_BLOCK        = -0.15  # IF score below this → anomalous
    IF_ALERT        = -0.05  # IF score below this → suspicious
    REPEAT_ESCALATE = 3      # # of alerts before escalation to BLOCK
    WINDOW_SECONDS  = 60     # time window for repeat tracking


@dataclass
class Decision:
    action: str = "ALLOW"              # BLOCK | RATE_LIMIT | ALERT_ONLY | ALLOW
    severity: str = "LOW"             # LOW | MEDIUM | HIGH | CRITICAL
    severity_score: int = 0           # 1–5 numeric
    reason: str = ""
    rf_confidence: float = 0.0
    if_score: float = 0.0
    is_repeated_offender: bool = False
    top_features: list = field(default_factory=list)
    attack_category: str = "normal"
    escalated: bool = False           # True if severity was boosted by repeat behavior


class IPProfile:
    """Tracks per-IP alert and block history."""

    def __init__(self):
        self.alert_times: Deque[float] = deque()
        self.total_alerts: int = 0
        self.total_blocks: int = 0
        self.is_blocked: bool = False
        self.first_seen: float = time.time()
        self.last_seen: float = time.time()

    def record_alert(self):
        now = time.time()
        self.alert_times.append(now)
        self.total_alerts += 1
        self.last_seen = now
        # Keep only alerts within window
        cutoff = now - Thresholds.WINDOW_SECONDS
        while self.alert_times and self.alert_times[0] < cutoff:
            self.alert_times.popleft()

    def recent_alert_count(self) -> int:
        now = time.time()
        cutoff = now - Thresholds.WINDOW_SECONDS
        return sum(1 for t in self.alert_times if t >= cutoff)

    def record_block(self):
        self.total_blocks += 1
        self.is_blocked = True


class DecisionEngine:
    """
    Combines RF + IF outputs into one aggressive, intelligent decision.
    Maintains per-IP state for escalation.
    """

    def __init__(self):
        self.ip_profiles: Dict[str, IPProfile] = defaultdict(IPProfile)
        self.th = Thresholds()

    def decide(self, result: InferenceResult, src_ip: str) -> Decision:
        """
        Given inference results and source IP, return a Decision.
        """
        profile = self.ip_profiles[src_ip]
        profile.last_seen = time.time()

        d = Decision(
            rf_confidence=result.rf_confidence,
            if_score=result.if_score,
            top_features=result.top_features,
            attack_category=result.attack_category,
        )

        # ── 1. Check if already permanently blocked ────────────────
        if profile.is_blocked:
            d.action = "BLOCK"
            d.severity = "CRITICAL"
            d.severity_score = 5
            d.reason = "IP permanently blocked (prior offense)"
            d.is_repeated_offender = True
            return d

        # ── 2. Core scoring ───────────────────────────────────────
        rf_conf = result.rf_confidence
        if_sc = result.if_score
        rf_attack = result.rf_prediction == 1
        if_anomaly = result.if_is_anomaly

        # ── 3. Determine base action ──────────────────────────────
        if rf_conf >= self.th.RF_BLOCK and if_sc <= self.th.IF_BLOCK:
            d.action = "BLOCK"
            d.reason = f"RF={rf_conf:.2f} + IF={if_sc:.3f}: both models flag as threat"
        elif rf_conf >= self.th.RF_BLOCK:
            d.action = "BLOCK"
            d.reason = f"RF high confidence attack ({rf_conf:.2f})"
        elif if_sc <= self.th.IF_BLOCK and if_anomaly:
            d.action = "RATE_LIMIT"
            d.reason = f"IF anomaly score critical ({if_sc:.3f})"
        elif rf_conf >= self.th.RF_RATE_LIMIT or (if_sc <= self.th.IF_ALERT and if_anomaly):
            d.action = "RATE_LIMIT"
            d.reason = f"Suspicious traffic (RF={rf_conf:.2f}, IF={if_sc:.3f})"
        elif rf_attack or if_anomaly:
            d.action = "ALERT_ONLY"
            d.reason = f"Possible anomaly (RF={rf_conf:.2f}, IF={if_sc:.3f})"
        else:
            d.action = "ALLOW"
            d.reason = "Traffic appears normal"
            d.severity = "LOW"
            d.severity_score = 1
            return d

        # ── 4. Severity calculation ───────────────────────────────
        d.severity, d.severity_score = self._compute_severity(rf_conf, if_sc, result.attack_category)

        # ── 5. Repeat offender escalation ────────────────────────
        if d.action in ("ALERT_ONLY", "RATE_LIMIT"):
            profile.record_alert()
            recent = profile.recent_alert_count()
            if recent >= self.th.REPEAT_ESCALATE:
                # Escalate to BLOCK
                d.action = "BLOCK"
                d.severity = "CRITICAL"
                d.severity_score = 5
                d.escalated = True
                d.is_repeated_offender = True
                d.reason += f" | ESCALATED: {recent} alerts in {self.th.WINDOW_SECONDS}s window"

        # ── 6. Finalize block ─────────────────────────────────────
        if d.action == "BLOCK":
            profile.record_block()

        return d

    def _compute_severity(self, rf_conf: float, if_sc: float, attack_cat: str) -> tuple:
        """Map scores to severity label and numeric score (1-5)."""
        # High-impact attack categories
        high_impact = {"u2r", "r2l"}
        medium_impact = {"dos", "probe"}

        base = rf_conf * 0.6 + max(0, -if_sc) * 2.0  # combine both signals

        # Boost for dangerous categories
        if attack_cat in high_impact:
            base *= 1.5
        elif attack_cat in medium_impact:
            base *= 1.2

        if base >= 1.5:
            return "CRITICAL", 5
        elif base >= 1.0:
            return "HIGH", 4
        elif base >= 0.6:
            return "MEDIUM", 3
        elif base >= 0.3:
            return "LOW", 2
        else:
            return "LOW", 1

    def get_profile(self, src_ip: str) -> IPProfile:
        return self.ip_profiles[src_ip]

    def get_blocked_ips(self):
        return [ip for ip, p in self.ip_profiles.items() if p.is_blocked]

    def unblock_ip(self, ip: str):
        if ip in self.ip_profiles:
            self.ip_profiles[ip].is_blocked = False
            self.ip_profiles[ip].total_blocks = 0

    def get_stats(self):
        profiles = self.ip_profiles
        return {
            "total_ips_seen": len(profiles),
            "blocked_ips": len(self.get_blocked_ips()),
            "total_alerts": sum(p.total_alerts for p in profiles.values()),
        }
