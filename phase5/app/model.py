"""
SecOpsAI — Phase 5
Model wrapper — loads the hardened XGBoost model and exposes predict().

Returns ONLY binary verdict + severity tier — never raw probability scores
(STRIDE Information Disclosure / AI Inference mitigation).
"""

import logging
from pathlib import Path
from typing import List

import numpy as np

from app.config import settings
from app.schemas import FlowFeatures, DetectionVerdict

logger = logging.getLogger("secopsai.model")


class DetectionModel:
    def __init__(self):
        self.model = None
        self.version = "unloaded"
        self._load()

    def _load(self):
        import xgboost as xgb

        model_path = settings.MODEL_PATH
        if not model_path.exists():
            logger.warning(f"Hardened model not found at {model_path}")
            model_path = Path(__file__).resolve().parent.parent / "models" / "xgboost_detector.json"
            self.version = "xgboost-v1-unhardened"
        else:
            self.version = "xgboost-v2-hardened"

        if not model_path.exists():
            raise FileNotFoundError(
                f"No model file found. Checked: {settings.MODEL_PATH} and {model_path}"
            )

        self.model = xgb.XGBClassifier()
        self.model.load_model(str(model_path))
        logger.info(f"Model loaded: {self.version} from {model_path}")

    def is_loaded(self) -> bool:
        return self.model is not None

    def _features_to_array(self, features: FlowFeatures) -> np.ndarray:
        return np.array([[getattr(features, col) for col in settings.FEATURE_COLS]], dtype=np.float32)

    def _severity_from_features(self, features: FlowFeatures, verdict: int) -> str:
        """
        Derives a severity tier from feature values WITHOUT exposing the
        raw model probability. Heuristic based on engineered features
        documented in Phase 2/3 (e.g. very low IAT std = strong C2 signal).
        """
        if verdict == 0:
            return "none"

        # High-confidence indicators (documented attack signatures)
        strong_signals = 0
        if features.flow_iat_std < 50_000:
            strong_signals += 1   # beaconing signature
        if features.down_up_ratio < 0.5:
            strong_signals += 1   # exfil signature
        if features.fwd_packet_length_mean > 200:
            strong_signals += 1   # DNS tunnelling signature

        if strong_signals >= 2:
            return "high"
        elif strong_signals == 1:
            return "medium"
        return "low"

    def predict_one(self, features: FlowFeatures, flow_id: str | None) -> DetectionVerdict:
        import time
        start = time.perf_counter()

        X = self._features_to_array(features)
        pred = int(self.model.predict(X)[0])
        verdict = "malicious" if pred == 1 else "benign"
        severity = self._severity_from_features(features, pred)

        latency_ms = (time.perf_counter() - start) * 1000

        return DetectionVerdict(
            flow_id=flow_id,
            verdict=verdict,
            severity=severity,
            model_version=self.version,
            latency_ms=round(latency_ms, 3),
        )

    def predict_batch(self, requests: List[tuple]) -> List[DetectionVerdict]:
        """requests: list of (flow_id, FlowFeatures)"""
        import time
        results = []
        for flow_id, features in requests:
            start = time.perf_counter()
            X = self._features_to_array(features)
            pred = int(self.model.predict(X)[0])
            verdict = "malicious" if pred == 1 else "benign"
            severity = self._severity_from_features(features, pred)
            latency_ms = (time.perf_counter() - start) * 1000
            results.append(DetectionVerdict(
                flow_id=flow_id,
                verdict=verdict,
                severity=severity,
                model_version=self.version,
                latency_ms=round(latency_ms, 3),
            ))
        return results


detection_model = DetectionModel()
