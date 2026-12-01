"""Unit tests for Telemanom stacked LSTM + Non-Parametric Dynamic Thresholding."""

import numpy as np
from spaceops.telemetry import (
    DetectorConfig,
    NonParametricDynamicThresholding,
)


def test_lstm_ndt_anomaly_detection():
    t = np.linspace(0, 50, 1000)
    nominal = 28.0 + 2.0 * np.sin(t)
    faulty = nominal.copy()
    faulty[450:500] += 12.0

    detector = NonParametricDynamicThresholding(DetectorConfig(use_lstm=True, epochs=6))
    anoms = detector.detect_anomalies(faulty, "TEST_TEMP")

    assert len(anoms) >= 1
    detected = anoms[0]
    assert not (detected.end_idx < 450 or detected.start_idx > 500)
    assert detected.anomaly_score > 2.0
