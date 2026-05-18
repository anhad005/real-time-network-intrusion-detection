"""
adaptive_threshold.py  v2.0
Adaptive threshold engine for the NIDS pipeline.

Features:
  - Per-IP behavioral profiling (threat level, personal thresholds)
  - Stream-level adaptive thresholds (tighten/relax based on rolling attack rate)
  - Burst detection (rapid attack spike → emergency tighten)
  - Full history of threshold changes for dashboard display
"""

import time
import threading
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional


# ─────────────────────────────────────────────────────────
# Base defaults
# ─────────────────────────────────────────────────────────
BASE_RF_BLOCK       = 0.85
BASE_RF_RATE_LIMIT  = 0.50
BASE_IF_BLOCK       = -0.15
BASE_IF_ALERT       = -0.05
REPEAT_ESCALATE     = 3
TUNE_INTERVAL_S     = 10      # re-evaluate thresholds every N seconds
BURST_WINDOW_S      = 5       # burst = >BURST_THRESHOLD attacks in this window
BURST_THRESHOLD     = 8       # attack count in burst window → emergency mode
ROLLING_WINDOW_S    = 60      # rolling window for attack rate calculation


# ─────────────────────────────────────────────────────────
# Per-IP Behavioral Profile
# ─────────────────────────────────────────────────────────
@dataclass
class IPBehaviorProfile:
    ip: str
    total_alerts: int = 0
    total_blocks: int = 0
    rf_scores: deque = field(default_factory=lambda: deque(maxlen=30))
    if_scores: deque = field(default_factory=lambda: deque(maxlen=30))
    threat_level: float = 0.0          # 0.0 – 1.0
    personal_rf_threshold: float = BASE_RF_BLOCK
    personal_if_threshold: float = BASE_IF_BLOCK
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    is_hostile: bool = False

    def update(self, rf_conf: float, if_score: float, action: str):
        now = time.time()
        self.last_seen = now
        self.rf_scores.append(rf_conf)
        self.if_scores.append(if_score)

        if action in ("BLOCK", "RATE_LIMIT", "ALERT_ONLY"):
            self.total_alerts += 1
        if action == "BLOCK":
            self.total_blocks += 1

        # Compute threat level from recent scores
        if self.rf_scores:
            avg_rf = sum(self.rf_scores) / len(self.rf_scores)
            avg_if = sum(abs(s) for s in self.if_scores) / max(1, len(self.if_scores))
            raw = avg_rf * 0.6 + min(avg_if * 2.0, 0.4)
            self.threat_level = min(1.0, raw)

        # Adjust personal thresholds based on threat level
        # Hostile IPs get much tighter personal thresholds
        if self.threat_level > 0.7:
            self.is_hostile = True
            self.personal_rf_threshold = max(0.50, BASE_RF_BLOCK - 0.25)
            self.personal_if_threshold = min(-0.05, BASE_IF_BLOCK + 0.05)
        elif self.threat_level > 0.4:
            self.personal_rf_threshold = max(0.65, BASE_RF_BLOCK - 0.10)
            self.personal_if_threshold = min(-0.10, BASE_IF_BLOCK + 0.02)
        else:
            # Cool down toward base
            self.personal_rf_threshold = BASE_RF_BLOCK
            self.personal_if_threshold = BASE_IF_BLOCK

    def get_threat_label(self) -> str:
        if self.threat_level >= 0.75:
            return "CRITICAL"
        elif self.threat_level >= 0.50:
            return "HIGH"
        elif self.threat_level >= 0.25:
            return "MEDIUM"
        else:
            return "LOW"


# ─────────────────────────────────────────────────────────
# Stream-Level Adaptive Threshold Engine
# ─────────────────────────────────────────────────────────
class AdaptiveThresholdEngine:
    """
    Monitors stream-level attack rate and adjusts global blocking
    thresholds in real time.  Also profiles each IP individually.
    """

    def __init__(self):
        self._lock = threading.Lock()

        # Global adaptive thresholds
        self.current_rf_block: float = BASE_RF_BLOCK
        self.current_rf_rate_limit: float = BASE_RF_RATE_LIMIT
        self.current_if_block: float = BASE_IF_BLOCK
        self.current_if_alert: float = BASE_IF_ALERT
        self.repeat_escalate: int = REPEAT_ESCALATE

        # Rolling event log for rate calculation
        self._event_times: deque = deque()        # timestamps of all events
        self._attack_times: deque = deque()       # timestamps of attack events
        self._burst_times: deque = deque()        # timestamps in burst window

        # IP profiles
        self._profiles: Dict[str, IPBehaviorProfile] = defaultdict(
            lambda: IPBehaviorProfile(ip="")
        )

        # Threshold change history
        self._history: List[dict] = []

        # Background tuning thread
        self._last_tune: float = time.time()
        self._burst_active: bool = False

        # Start background tuning
        self._tuner = threading.Thread(target=self._background_tune, daemon=True)
        self._tuner.start()

    # ── Public API ────────────────────────────────────────

    def record(self, src_ip: str, rf_conf: float, if_score: float, action: str):
        """Record an event for adaptive tuning."""
        with self._lock:
            now = time.time()
            self._event_times.append(now)
            if action in ("BLOCK", "RATE_LIMIT", "ALERT_ONLY"):
                self._attack_times.append(now)
                self._burst_times.append(now)

            # Prune old entries
            cutoff_roll = now - ROLLING_WINDOW_S
            cutoff_burst = now - BURST_WINDOW_S
            while self._event_times and self._event_times[0] < cutoff_roll:
                self._event_times.popleft()
            while self._attack_times and self._attack_times[0] < cutoff_roll:
                self._attack_times.popleft()
            while self._burst_times and self._burst_times[0] < cutoff_burst:
                self._burst_times.popleft()

            # Per-IP profile
            if src_ip not in self._profiles:
                self._profiles[src_ip] = IPBehaviorProfile(ip=src_ip)
            self._profiles[src_ip].update(rf_conf, if_score, action)

            # Check burst
            burst_count = len(self._burst_times)
            self._burst_active = burst_count >= BURST_THRESHOLD

    def get_thresholds_for_ip(self, src_ip: str) -> Tuple[float, float]:
        """
        Return (rf_block_thresh, if_block_thresh) for a specific IP.
        Uses tighter personal thresholds if the IP is hostile.
        """
        with self._lock:
            profile = self._profiles.get(src_ip)
            if profile and profile.is_hostile:
                return profile.personal_rf_threshold, profile.personal_if_threshold
            return self.current_rf_block, self.current_if_block

    def get_profile(self, src_ip: str) -> Optional[IPBehaviorProfile]:
        with self._lock:
            return self._profiles.get(src_ip)

    def get_stream_stats(self) -> dict:
        with self._lock:
            total = len(self._event_times)
            attacks = len(self._attack_times)
            rate = attacks / max(1, total)
            hostile = sum(1 for p in self._profiles.values() if p.is_hostile)
            return {
                "current_rf_block":    round(self.current_rf_block, 3),
                "current_if_block":    round(self.current_if_block, 3),
                "current_rf_rate_limit": round(self.current_rf_rate_limit, 3),
                "repeat_escalate":     self.repeat_escalate,
                "attack_rate":         round(rate, 3),
                "total_events":        total,
                "total_attacks":       attacks,
                "burst_active":        self._burst_active,
                "burst_count":         len(self._burst_times),
                "hostile_ips":         hostile,
                "total_ips_profiled":  len(self._profiles),
            }

    def get_threshold_history(self) -> List[dict]:
        with self._lock:
            return list(self._history)

    def get_all_profiles(self) -> Dict[str, IPBehaviorProfile]:
        with self._lock:
            return dict(self._profiles)

    # ── Background Tuning ─────────────────────────────────

    def _background_tune(self):
        """Runs in background thread; adjusts thresholds every TUNE_INTERVAL_S."""
        while True:
            time.sleep(TUNE_INTERVAL_S)
            self._tune()

    def _tune(self):
        with self._lock:
            total = len(self._event_times)
            attacks = len(self._attack_times)
            if total < 5:
                return  # Not enough data yet

            attack_rate = attacks / total

            old_rf = self.current_rf_block
            old_if = self.current_if_block

            # Burst mode: emergency tighten
            if self._burst_active:
                new_rf = max(0.55, self.current_rf_block - 0.08)
                new_if = min(-0.05, self.current_if_block + 0.04)
                trigger = "tighten"
                reason = "BURST DETECTED"

            # High attack rate: tighten
            elif attack_rate > 0.60:
                new_rf = max(0.60, self.current_rf_block - 0.05)
                new_if = min(-0.08, self.current_if_block + 0.03)
                trigger = "tighten"
                reason = f"High attack rate ({attack_rate:.1%})"

            # Moderate attack rate: slight tighten
            elif attack_rate > 0.35:
                new_rf = max(0.70, self.current_rf_block - 0.02)
                new_if = min(-0.10, self.current_if_block + 0.01)
                trigger = "tighten"
                reason = f"Moderate attack rate ({attack_rate:.1%})"

            # Low attack rate: relax toward base
            elif attack_rate < 0.10:
                new_rf = min(BASE_RF_BLOCK, self.current_rf_block + 0.03)
                new_if = max(BASE_IF_BLOCK, self.current_if_block - 0.02)
                trigger = "relax"
                reason = f"Low attack rate ({attack_rate:.1%})"

            else:
                return  # No change needed

            # Apply only if there's a meaningful change
            if abs(new_rf - old_rf) >= 0.005 or abs(new_if - old_if) >= 0.005:
                self.current_rf_block = round(new_rf, 3)
                self.current_if_block = round(new_if, 3)
                self.current_rf_rate_limit = round(max(0.35, self.current_rf_block - 0.20), 3)

                entry = {
                    "ts":           time.time(),
                    "trigger":      trigger,
                    "reason":       reason,
                    "old_rf_block": old_rf,
                    "new_rf_block": self.current_rf_block,
                    "old_if_block": old_if,
                    "new_if_block": self.current_if_block,
                    "attack_rate":  round(attack_rate, 3),
                    "burst":        self._burst_active,
                }
                self._history.append(entry)
                # Keep history bounded
                if len(self._history) > 100:
                    self._history = self._history[-100:]


# ─────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────
adaptive_engine = AdaptiveThresholdEngine()
