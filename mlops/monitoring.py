"""Structured logging and simple metrics for the API."""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class Monitor:
    """Counter (total predictions / errors), gauge (share of the last 100 cancel-risk predictions flagged)
    and a latency distribution."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_flags = deque(maxlen=100)
        self.latencies_ms = []

    def record_prediction(self, latency_ms, flagged=None):
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))
            if flagged is not None:
                self.recent_flags.append(int(bool(flagged)))

    def record_error(self):
        with self._lock:
            self.total_errors += 1

    def flagged_share(self):
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        p50, p95, p99 = np.percentile(self.latencies_ms, [50, 95, 99])
        return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), "latency_ms": self.latency_percentiles()}


MONITOR = Monitor()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms, path=LOG_PATH):
    """Write ONE JSON line per prediction. It never contains the request body, personal data or any key."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3)}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")