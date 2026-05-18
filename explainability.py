"""
explainability.py  v2.0
Provides packet-level explainability for BLOCK/RATE_LIMIT decisions.

Features:
  - Top feature contributions (RF feature importances × scaled values)
  - Human-readable narrative generation per attack category
  - MITRE ATT&CK technique mapping
  - Attack signature / indicator matching
  - Remediation suggestions
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

# ─────────────────────────────────────────────────────────
# Attack Signatures & MITRE Mappings
# ─────────────────────────────────────────────────────────
ATTACK_SIGNATURES: Dict[str, Dict[str, Any]] = {
    "dos": {
        "description": "Denial-of-Service attack flooding the target with traffic",
        "mitre": "T1498 – Network Denial of Service",
        "indicators": [
            "Very high src_bytes relative to dst_bytes",
            "Elevated serror_rate (connection failure rate)",
            "High count of connections to same host",
            "Short duration with large byte volume",
        ],
        "remediation": "Rate-limit source IP. Enable SYN-cookie protection. Deploy upstream scrubbing.",
        "color": "#ef5350",
    },
    "probe": {
        "description": "Reconnaissance / port-scanning activity mapping network topology",
        "mitre": "T1595 – Active Scanning",
        "indicators": [
            "High diff_srv_rate (connections to many services)",
            "Elevated dst_host_diff_srv_rate",
            "Low duration per connection",
            "Multiple destination ports probed",
        ],
        "remediation": "Block scanning IP. Enable port-scan detection. Review firewall ACLs.",
        "color": "#ffa726",
    },
    "r2l": {
        "description": "Remote-to-Local: unauthorised access from remote host",
        "mitre": "T1110 – Brute Force / T1078 – Valid Accounts",
        "indicators": [
            "Repeated login failures (num_failed_logins elevated)",
            "Non-zero su_attempted flag",
            "Unusual service (ftp, telnet, smtp)",
            "Low logged_in ratio despite many attempts",
        ],
        "remediation": "Lock account after N failures. Enforce MFA. Block IP immediately.",
        "color": "#ab47bc",
    },
    "u2r": {
        "description": "User-to-Root: local privilege escalation attempt",
        "mitre": "T1068 – Exploitation for Privilege Escalation",
        "indicators": [
            "root_shell flag set to 1",
            "num_root > 0 (root file accesses)",
            "num_file_creations elevated",
            "num_shells > 0",
        ],
        "remediation": "Isolate host immediately. Revoke user credentials. Audit sudo logs.",
        "color": "#ef5350",
    },
    "attack": {
        "description": "Generic attack pattern detected by anomaly model",
        "mitre": "T1059 – Command and Scripting Interpreter",
        "indicators": [
            "Anomalous IsolationForest score",
            "High RandomForest confidence of attack",
            "Unusual feature value combination",
        ],
        "remediation": "Monitor closely. Consider blocking if repeated.",
        "color": "#ffa726",
    },
    "normal": {
        "description": "Normal traffic",
        "mitre": None,
        "indicators": [],
        "remediation": "No action required.",
        "color": "#66bb6a",
    },
}

# Human-readable feature labels
FEATURE_LABELS: Dict[str, str] = {
    "duration":                    "Connection Duration (s)",
    "protocol_type":               "Protocol Type",
    "service":                     "Service",
    "flag":                        "Connection Flag",
    "src_bytes":                   "Bytes Sent (src→dst)",
    "dst_bytes":                   "Bytes Received (dst→src)",
    "land":                        "Same src/dst (land attack)",
    "wrong_fragment":              "Wrong Fragments",
    "urgent":                      "Urgent Packets",
    "hot":                         "Hot Indicators",
    "num_failed_logins":           "Failed Login Attempts",
    "logged_in":                   "Login Successful",
    "num_compromised":             "Compromised Conditions",
    "root_shell":                  "Root Shell Obtained",
    "su_attempted":                "su Attempted",
    "num_root":                    "Root File Accesses",
    "num_file_creations":          "File Creations",
    "num_shells":                  "Shell Prompts",
    "num_access_files":            "Access to Sensitive Files",
    "count":                       "Connections to Same Host (2s)",
    "srv_count":                   "Connections to Same Service (2s)",
    "serror_rate":                 "SYN Error Rate",
    "rerror_rate":                 "REJ Error Rate",
    "same_srv_rate":               "Same-Service Rate",
    "diff_srv_rate":               "Different-Service Rate",
    "dst_host_count":              "Dest Host Connection Count",
    "dst_host_srv_count":          "Dest Host Same-Service Count",
    "dst_host_same_srv_rate":      "Dest Host Same-Srv Rate",
    "dst_host_diff_srv_rate":      "Dest Host Diff-Srv Rate",
    "dst_host_same_src_port_rate": "Same Src-Port Rate",
    "dst_host_serror_rate":        "Dest Host SYN-Error Rate",
    "dst_host_rerror_rate":        "Dest Host REJ-Error Rate",
}


# ─────────────────────────────────────────────────────────
# Explanation dataclass
# ─────────────────────────────────────────────────────────
@dataclass
class Explanation:
    packet_id: str
    src_ip: str
    attack_category: str
    severity: str
    severity_score: int
    rf_confidence: float
    if_score: float
    top_features: List[Dict]           # [{name, label, raw_value, scaled_value, direction, importance}]
    narrative: str
    attack_description: str
    mitre_technique: Optional[str]
    indicators_matched: List[str]
    remediation: str
    if_narrative: str
    action: str


# ─────────────────────────────────────────────────────────
# ExplainabilityEngine
# ─────────────────────────────────────────────────────────
class ExplainabilityEngine:
    """
    Generates per-packet explanations for flagged events.
    Uses RF feature importances and scaled values to rank contributions.
    """

    def __init__(
        self,
        feature_names: List[str],
        feature_importances: Optional[np.ndarray] = None,
    ):
        self.feature_names = feature_names
        self.importances = feature_importances  # May be None for IF-only

    @classmethod
    def from_model(cls, feature_names: List[str], rf_model=None) -> "ExplainabilityEngine":
        importances = None
        if rf_model is not None:
            try:
                importances = rf_model.feature_importances_
            except AttributeError:
                pass
        return cls(feature_names=feature_names, feature_importances=importances)

    def explain(
        self,
        X_scaled: np.ndarray,
        meta: dict,
        decision,
        result,
        top_n: int = 6,
    ) -> Explanation:
        """Generate a full explanation for a flagged packet."""
        attack_cat = getattr(decision, "attack_category", result.attack_category) or "attack"
        sig = ATTACK_SIGNATURES.get(attack_cat, ATTACK_SIGNATURES["attack"])

        # ── Top features ──────────────────────────────────────────
        top_features = self._compute_top_features(X_scaled, top_n)

        # ── Indicator matching ───────────────────────────────────
        indicators_matched = self._match_indicators(
            meta=meta,
            X_scaled=X_scaled,
            attack_cat=attack_cat,
            top_features=top_features,
        )

        # ── Narratives ───────────────────────────────────────────
        narrative = self._build_narrative(
            meta=meta,
            attack_cat=attack_cat,
            decision=decision,
            result=result,
            top_features=top_features,
        )
        if_narrative = self._if_narrative(result.if_score)

        return Explanation(
            packet_id=meta.get("packet_id", "—"),
            src_ip=meta.get("src_ip", "—"),
            attack_category=attack_cat,
            severity=decision.severity,
            severity_score=decision.severity_score,
            rf_confidence=result.rf_confidence,
            if_score=result.if_score,
            top_features=top_features,
            narrative=narrative,
            attack_description=sig["description"],
            mitre_technique=sig["mitre"],
            indicators_matched=indicators_matched,
            remediation=sig["remediation"],
            if_narrative=if_narrative,
            action=decision.action,
        )

    # ── Internal helpers ──────────────────────────────────

    def _compute_top_features(self, X_scaled: np.ndarray, top_n: int) -> List[Dict]:
        vals = X_scaled.flatten()
        n_feats = min(len(vals), len(self.feature_names))

        if self.importances is not None and len(self.importances) == n_feats:
            # Rank by importance × |scaled_value|  (contribution proxy)
            scores = np.abs(vals[:n_feats]) * self.importances[:n_feats]
        else:
            scores = np.abs(vals[:n_feats])

        top_idx = np.argsort(scores)[::-1][:top_n]

        result = []
        for i in top_idx:
            name = self.feature_names[i] if i < len(self.feature_names) else f"feat_{i}"
            sv = float(vals[i])
            result.append({
                "name":         name,
                "label":        FEATURE_LABELS.get(name, name.replace("_", " ").title()),
                "scaled_value": round(sv, 3),
                "direction":    "↑ HIGH" if sv > 0.5 else ("↓ LOW" if sv < -0.5 else "≈ NORMAL"),
                "importance":   round(float(self.importances[i]), 4) if self.importances is not None else None,
                "score":        round(float(scores[i]), 4),
            })
        return result

    def _match_indicators(
        self,
        meta: dict,
        X_scaled: np.ndarray,
        attack_cat: str,
        top_features: List[Dict],
    ) -> List[str]:
        sig = ATTACK_SIGNATURES.get(attack_cat, ATTACK_SIGNATURES["attack"])
        matched = []

        top_names = {f["name"] for f in top_features[:4]}

        # Match by feature presence in top contributors
        indicator_map = {
            "src_bytes":          "Very high src_bytes relative to dst_bytes",
            "serror_rate":        "Elevated serror_rate (connection failure rate)",
            "count":              "High count of connections to same host",
            "diff_srv_rate":      "High diff_srv_rate (connections to many services)",
            "dst_host_diff_srv_rate": "Elevated dst_host_diff_srv_rate",
            "num_failed_logins":  "Repeated login failures (num_failed_logins elevated)",
            "su_attempted":       "Non-zero su_attempted flag",
            "root_shell":         "root_shell flag set to 1",
            "num_root":           "num_root > 0 (root file accesses)",
            "num_file_creations": "num_file_creations elevated",
            "num_shells":         "num_shells > 0",
        }

        for feat_name, indicator_text in indicator_map.items():
            if feat_name in top_names and indicator_text in sig.get("indicators", []):
                matched.append(indicator_text)

        # Always add a generic one if none matched
        if not matched and sig.get("indicators"):
            matched.append(sig["indicators"][0])

        return matched[:3]

    def _build_narrative(
        self,
        meta: dict,
        attack_cat: str,
        decision,
        result,
        top_features: List[Dict],
    ) -> str:
        src = meta.get("src_ip", "unknown")
        proto = meta.get("protocol", "tcp")
        svc = meta.get("service", "?")
        action = decision.action
        rf = result.rf_confidence
        if_sc = result.if_score

        feat_summary = ""
        if top_features:
            parts = [f"{f['label']} ({f['direction']})" for f in top_features[:3]]
            feat_summary = f" Key contributors: {', '.join(parts)}."

        cat_desc = {
            "dos":    "denial-of-service flood",
            "probe":  "reconnaissance/scanning activity",
            "r2l":    "remote-to-local intrusion attempt",
            "u2r":    "privilege escalation attempt",
            "attack": "anomalous traffic pattern",
        }.get(attack_cat, "suspicious traffic")

        escalated_note = " This IP was escalated due to repeated offenses." if getattr(decision, "escalated", False) else ""

        narrative = (
            f"Traffic from {src} over {proto.upper()}/{svc} was classified as a "
            f"{cat_desc} with {rf:.1%} RandomForest confidence "
            f"and IsolationForest anomaly score of {if_sc:.3f}."
            f"{feat_summary}"
            f" Action taken: {action}."
            f"{escalated_note}"
        )
        return narrative

    def _if_narrative(self, if_score: float) -> str:
        if if_score < -0.3:
            return f"🔴 IsolationForest: Extreme outlier ({if_score:.3f}) — highly anomalous vs. training distribution."
        elif if_score < -0.15:
            return f"🟠 IsolationForest: Strong anomaly ({if_score:.3f}) — well outside normal range."
        elif if_score < -0.05:
            return f"🟡 IsolationForest: Mild anomaly ({if_score:.3f}) — slightly abnormal."
        else:
            return f"🟢 IsolationForest: Near-normal ({if_score:.3f}) — flagged by RF only."
