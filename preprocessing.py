"""
preprocessing.py
Applies label encoding, StandardScaler normalization, and feature selection
to incoming streaming packets. Loads saved artifacts from training.
"""

import numpy as np
import pandas as pd
import joblib
import os
from typing import Dict, Any, Tuple, List


class StreamPreprocessor:
    """
    Loads saved preprocessing artifacts and transforms raw packets
    into model-ready feature vectors.
    """

    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.scaler = None
        self.encoders = None
        self.feature_names: List[str] = []
        self.attack_categories: Dict[str, str] = {}
        self._loaded = False

    def load(self) -> bool:
        """Load all preprocessing artifacts. Returns True on success."""
        try:
            self.scaler = joblib.load(os.path.join(self.models_dir, "scaler.pkl"))
            self.encoders = joblib.load(os.path.join(self.models_dir, "encoders.pkl"))
            self.feature_names = joblib.load(os.path.join(self.models_dir, "feature_names.pkl"))
            self.attack_categories = joblib.load(os.path.join(self.models_dir, "attack_categories.pkl"))
            self._loaded = True
            print(f"[preprocessing] ✅ Loaded artifacts. Features: {self.feature_names}")
            return True
        except FileNotFoundError as e:
            print(f"[preprocessing] ❌ Could not load artifacts: {e}")
            return False

    def transform(self, packet: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Transform a raw packet dict into a scaled feature vector.
        Returns (X_scaled, enriched_meta).
        """
        if not self._loaded:
            raise RuntimeError("Preprocessor not loaded. Call .load() first.")

        row = dict(packet)

        # ── Encode categorical columns ─────────────────────────────
        categorical_cols = ["protocol_type", "service", "flag"]
        for col in categorical_cols:
            if col in self.encoders:
                le = self.encoders[col]
                val = str(row.get(col, "other"))
                if val in le.classes_:
                    row[col] = int(le.transform([val])[0])
                else:
                    row[col] = 0  # unknown → 0

        # ── Build feature vector ───────────────────────────────────
        feature_vec = []
        for feat in self.feature_names:
            val = row.get(feat, 0)
            try:
                feature_vec.append(float(val))
            except (ValueError, TypeError):
                feature_vec.append(0.0)

        X = pd.DataFrame([feature_vec], columns=self.feature_names)

        # ── Scale ─────────────────────────────────────────────────
        X_scaled = self.scaler.transform(X)

        # ── Build enriched metadata for logging/display ───────────
        meta = {
            "packet_id": packet.get("packet_id", ""),
            "timestamp": packet.get("timestamp", 0),
            "src_ip": packet.get("src_ip", "0.0.0.0"),
            "dst_ip": packet.get("dst_ip", "0.0.0.0"),
            "true_label": packet.get("label", "unknown"),
            "protocol": packet.get("protocol_type", "?"),
            "service": packet.get("service", "?"),
            "flag": packet.get("flag", "?"),
            "src_bytes": packet.get("src_bytes", 0),
            "dst_bytes": packet.get("dst_bytes", 0),
            "feature_names": self.feature_names,
            "feature_values": feature_vec,
        }

        return X_scaled, meta

    def get_attack_category(self, label: str) -> str:
        """Map raw label to attack category (normal/dos/probe/r2l/u2r)."""
        return self.attack_categories.get(label.lower(), "attack")

    def get_top_features(self, X_scaled: np.ndarray, n: int = 3) -> List[Tuple[str, float]]:
        """
        Return top-N features by absolute value (proxy for contribution).
        """
        vals = X_scaled.flatten()
        indices = np.argsort(np.abs(vals))[::-1][:n]
        return [
            (self.feature_names[i], float(vals[i]))
            for i in indices
            if i < len(self.feature_names)
        ]
