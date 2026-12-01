"""Multi-channel spacecraft telemetry health monitoring pipeline.

Aggregates detections across all spacecraft subsystems and computes
telemetry health status, anomaly severity, and detection precision/recall.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from spaceops.telemetry.generator import TelemetryChannelDataset, AnomalyLabel
from spaceops.telemetry.detector import (
    NonParametricDynamicThresholding,
    DetectorConfig,
    AnomalySequence
)


@dataclass
class ChannelHealthReport:
    channel_id: str
    status: str              # 'NOMINAL', 'WARNING', 'ANOMALOUS'
    num_anomalies: int
    anomalies: list[AnomalySequence]
    peak_score: float = 0.0


@dataclass
class TelemetryAuditResult:
    system_status: str       # 'ALL_NOMINAL', 'DEGRADED', 'CRITICAL'
    total_anomalies_detected: int
    channel_reports: dict[str, ChannelHealthReport]
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0


class TelemetryMonitoringEngine:
    def __init__(self, config: DetectorConfig = DetectorConfig()):
        self.detector = NonParametricDynamicThresholding(config)

    def analyze_dataset(self, dataset: TelemetryChannelDataset) -> TelemetryAuditResult:
        channel_reports: dict[str, ChannelHealthReport] = {}
        total_detected = 0

        for ch_name in dataset.channel_names:
            series = dataset.get_channel(ch_name)
            anoms = self.detector.detect_anomalies(series, ch_name)
            total_detected += len(anoms)

            peak_s = max([a.anomaly_score for a in anoms]) if anoms else 0.0
            if len(anoms) == 0:
                status = "NOMINAL"
            elif peak_s > 4.0:
                status = "CRITICAL"
            else:
                status = "WARNING"

            channel_reports[ch_name] = ChannelHealthReport(
                channel_id=ch_name,
                status=status,
                num_anomalies=len(anoms),
                anomalies=anoms,
                peak_score=round(peak_s, 2)
            )

        # Overall system status
        statuses = [r.status for r in channel_reports.values()]
        if "CRITICAL" in statuses:
            sys_status = "CRITICAL"
        elif "WARNING" in statuses:
            sys_status = "DEGRADED"
        else:
            sys_status = "ALL_NOMINAL"

        # Evaluate against ground truth if labels exist
        tp, fp, fn = 0, 0, 0
        if dataset.labels:
            matched_labels = set()
            for ch_name, rep in channel_reports.items():
                for det in rep.anomalies:
                    hit = False
                    for idx, lab in enumerate(dataset.labels):
                        if lab.channel_id == ch_name:
                            # Check overlap
                            if not (det.end_idx < lab.start_index or det.start_idx > lab.end_index):
                                hit = True
                                matched_labels.add(idx)
                                break
                    if hit:
                        tp += 1
                    else:
                        fp += 1
            fn = len(dataset.labels) - len(matched_labels)

        prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2.0 * prec * rec) / max(1e-6, prec + rec)

        return TelemetryAuditResult(
            system_status=sys_status,
            total_anomalies_detected=total_detected,
            channel_reports=channel_reports,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=round(prec, 3),
            recall=round(rec, 3),
            f1_score=round(f1, 3)
        )
