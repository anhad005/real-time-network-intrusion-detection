"""
model_inference.py
Loads RandomForestClassifier and IsolationForest models.
Runs dual-model inference for each incoming packet.
"""

import numpy as np
import joblib
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class InferenceResult:
    """Structured output from dual-model inference."""
    # RF outputs
    rf_prediction: int = 0          # 0=normal, 1=attack
    rf_confidence: float = 0.0      # probability of attack class
    rf_label: str = "normal"

    # IF outputs
    if_score: float = 0.0           # decision_function score (lower = more anomalous)
    if_is_anomaly: bool = False      # True if IF says anomaly

    # Derived
    is_attack: bool = False
    attack_category: str = "normal"
    top_features: list = field(default_factory=list)


class ModelInference:
    """
    Manages loading and running inference for both
    RandomForestClassifier (supervised) and IsolationForest (unsupervised).
    """

    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.rf = None
        self.iso = None
        self._loaded = False

    def load(self) -> bool:
        """Load both models from disk. Returns True on success."""
        try:
            self.rf = joblib.load(os.path.join(self.models_dir, "random_forest.pkl"))
            self.iso = joblib.load(os.path.join(self.models_dir, "isolation_forest.pkl"))
            self._loaded = True
            print("[model_inference] ✅ RandomForest + IsolationForest loaded.")
            return True
        except FileNotFoundError as e:
            print(f"[model_inference] ❌ Model load failed: {e}")
            return False

    def predict(self, X_scaled: np.ndarray, feature_names: list = None) -> InferenceResult:
        """
        Run both models on a preprocessed feature vector.
        Returns a rich InferenceResult object.
        """
        if not self._loaded:
            raise RuntimeError("Models not loaded. Call .load() first.")

        result = InferenceResult()

        # ── Random Forest ──────────────────────────────────────────
        rf_pred = self.rf.predict(X_scaled)[0]
        rf_proba = self.rf.predict_proba(X_scaled)[0]
        result.rf_prediction = int(rf_pred)
        result.rf_confidence = float(rf_proba[1]) if len(rf_proba) > 1 else float(rf_proba[0])
        result.rf_label = "attack" if rf_pred == 1 else "normal"

        # ── Isolation Forest ──────────────────────────────────────
        if_score = self.iso.decision_function(X_scaled)[0]
        if_pred = self.iso.predict(X_scaled)[0]
        result.if_score = float(if_score)
        result.if_is_anomaly = (if_pred == -1)

        # ── Combined verdict ──────────────────────────────────────
        result.is_attack = (rf_pred == 1) or result.if_is_anomaly

        # ── Top contributing features (importance × value) ─────────
        if feature_names and hasattr(self.rf, "feature_importances_"):
            importances = self.rf.feature_importances_
            values = X_scaled.flatten()
            n = min(len(importances), len(values), len(feature_names))
            contributions = np.abs(importances[:n] * values[:n])
            top_idx = np.argsort(contributions)[::-1][:3]
            result.top_features = [
                (feature_names[i], float(values[i]), float(importances[i]))
                for i in top_idx
            ]

        return result
