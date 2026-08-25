"""
anomaly_detector.py

Pure rule-based anomaly detection over synthetic VM metrics. This module
has zero dependency on any AI/network call -- it works entirely from the
raw metrics arrays (or their summary stats) using static thresholds and a
simple rolling-average spike test. It is the "ground truth" signal that
ai_analyzer.py either narrates via an LLM or falls back to directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

# Sustained-threshold rules. "sustained" means at least this fraction of
# samples in the window are above the threshold (not just a single blip).
THRESHOLDS = {
    "cpu_pct": {"limit": 75.0, "sustained_fraction": 0.15, "label": "CPU usage"},
    "memory_pct": {"limit": 85.0, "sustained_fraction": 0.15, "label": "Memory usage"},
    "disk_pct": {"limit": 80.0, "sustained_fraction": 0.10, "label": "Disk usage"},
    "disk_io_pct": {"limit": 60.0, "sustained_fraction": 0.15, "label": "Disk I/O utilization"},
    "network_mbps": {"limit": 800.0, "sustained_fraction": 0.05, "label": "Network throughput"},
}

# Spike detection: a point is a "spike" if it exceeds SPIKE_MULTIPLIER times
# the trailing rolling average (computed over SPIKE_WINDOW samples).
SPIKE_WINDOW = 12
SPIKE_MULTIPLIER = 2.5

# Process-level thresholds. These are intentionally different from the
# VM-level ones above: a single process pinning one core looks very
# different from overall VM CPU being high, and a growing RSS on one
# process is the sharpest available memory-leak signal -- it's usually
# visible here well before it's obvious at the VM level.
PROCESS_THRESHOLDS = {
    "cpu_pct": {"limit": 60.0, "sustained_fraction": 0.15, "label": "process CPU usage"},
    "rss_mb": {"limit": 800.0, "sustained_fraction": 0.15, "label": "process resident memory"},
    "fd_count": {"limit": 200.0, "sustained_fraction": 0.15, "label": "process open file descriptors"},
}

# A process's RSS is flagged as a likely leak if it grows by at least this
# many MB from the first tenth of the window to the last tenth -- a much
# more direct leak signal than a static threshold, since some processes
# simply run with a high baseline RSS.
PROCESS_RSS_GROWTH_MB = 150.0

SEVERITY_ORDER = {"critical": 3, "warning": 2, "info": 1}


@dataclass
class Anomaly:
    metric: str
    subsystem: str
    kind: str  # "threshold" | "spike"
    severity: str  # "info" | "warning" | "critical"
    message: str
    value: float
    threshold: float = field(default=0.0)

    def to_dict(self) -> Dict:
        return {
            "metric": self.metric,
            "subsystem": self.subsystem,
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "value": round(self.value, 2),
            "threshold": round(self.threshold, 2),
        }


def _severity_for_excess(value: float, limit: float) -> str:
    excess_ratio = (value - limit) / limit if limit else 0.0
    if excess_ratio >= 0.25:
        return "critical"
    if excess_ratio >= 0.05:
        return "warning"
    return "info"


def _check_threshold(name: str, subsystem: str, series: np.ndarray, rule: Dict = None) -> List[Anomaly]:
    rule = rule or THRESHOLDS[name]
    limit = rule["limit"]
    if len(series) == 0:
        return []
    above = series > limit
    fraction_above = float(np.mean(above))
    if fraction_above < rule["sustained_fraction"]:
        return []
    peak = float(np.max(series))
    severity = _severity_for_excess(peak, limit)
    message = (
        f"{rule['label']} on {subsystem} exceeded {limit:g} "
        f"for {fraction_above * 100:.0f}% of the window (peak {peak:.1f})."
    )
    return [Anomaly(
        metric=name, subsystem=subsystem, kind="threshold",
        severity=severity, message=message, value=peak, threshold=limit,
    )]


def _check_spikes(name: str, subsystem: str, series: np.ndarray, rule: Dict = None) -> List[Anomaly]:
    anomalies: List[Anomaly] = []
    n = len(series)
    if n < SPIKE_WINDOW + 1:
        return anomalies

    rule = rule or THRESHOLDS.get(name, {"label": name})
    rolling_avg = np.convolve(series, np.ones(SPIKE_WINDOW) / SPIKE_WINDOW, mode="valid")
    # rolling_avg[i] corresponds to series[i + SPIKE_WINDOW - 1]
    offset = SPIKE_WINDOW - 1
    flagged_any = False
    peak_value = 0.0
    peak_ratio = 0.0
    for i, avg in enumerate(rolling_avg):
        idx = i + offset
        current = series[idx]
        if avg <= 0.01:
            continue
        ratio = current / avg
        if ratio >= SPIKE_MULTIPLIER:
            flagged_any = True
            if current > peak_value:
                peak_value = float(current)
                peak_ratio = float(ratio)

    if flagged_any:
        severity = "critical" if peak_ratio >= SPIKE_MULTIPLIER * 1.5 else "warning"
        message = (
            f"{rule['label']} on {subsystem} spiked to {peak_ratio:.1f}x "
            f"its rolling average (value {peak_value:.1f})."
        )
        anomalies.append(Anomaly(
            metric=name, subsystem=subsystem, kind="spike",
            severity=severity, message=message, value=peak_value,
            threshold=SPIKE_MULTIPLIER,
        ))
    return anomalies


def detect_anomalies(metrics) -> List[Anomaly]:
    """
    Run all threshold + spike rules against a VMMetrics object
    (see metrics_generator.VMMetrics). Returns a flat list of Anomaly
    instances, most severe first.
    """
    anomalies: List[Anomaly] = []

    anomalies += _check_threshold("cpu_pct", "cpu", metrics.cpu_pct)
    anomalies += _check_spikes("cpu_pct", "cpu", metrics.cpu_pct)

    anomalies += _check_threshold("memory_pct", "memory", metrics.memory_pct)
    anomalies += _check_spikes("memory_pct", "memory", metrics.memory_pct)

    anomalies += _check_threshold("disk_io_pct", "disk_io", metrics.disk_io_pct)
    anomalies += _check_spikes("disk_io_pct", "disk_io", metrics.disk_io_pct)

    for mount, series in metrics.disk_pct.items():
        anomalies += _check_threshold("disk_pct", f"disk{mount}", series)

    for iface, series in metrics.network_mbps.items():
        anomalies += _check_threshold("network_mbps", f"network:{iface}", series)
        anomalies += _check_spikes("network_mbps", f"network:{iface}", series)

    anomalies.sort(key=lambda a: SEVERITY_ORDER.get(a.severity, 0), reverse=True)
    return anomalies


def _check_rss_growth(process: str, series: np.ndarray) -> List[Anomaly]:
    """Flag a process whose RSS grew substantially over the window -- the
    clearest available signature of a memory leak, and independent of
    whatever a process's baseline RSS happens to be."""
    n = len(series)
    if n < 10:
        return []
    head = float(np.mean(series[: max(1, n // 10)]))
    tail = float(np.mean(series[-max(1, n // 10):]))
    growth = tail - head
    if growth < PROCESS_RSS_GROWTH_MB:
        return []
    severity = "critical" if growth >= PROCESS_RSS_GROWTH_MB * 2.5 else "warning"
    message = (
        f"Resident memory on process '{process}' grew by {growth:.0f} MB "
        f"over the window ({head:.0f} MB -> {tail:.0f} MB) -- consistent with a memory leak."
    )
    return [Anomaly(
        metric="rss_mb", subsystem=f"process:{process}", kind="growth",
        severity=severity, message=message, value=tail, threshold=head + PROCESS_RSS_GROWTH_MB,
    )]


def detect_process_anomalies(metrics) -> List[Anomaly]:
    """
    Run process-level threshold, spike, and RSS-growth checks across every
    process in a VMMetrics object's process_metrics. This is what lets an
    investigation go from "this VM looks unhealthy" to "specifically this
    process is the reason" before ever looking at application logs.
    """
    anomalies: List[Anomaly] = []
    for process, series_by_metric in getattr(metrics, "process_metrics", {}).items():
        subsystem = f"process:{process}"
        for metric_name in ("cpu_pct", "rss_mb", "fd_count"):
            series = series_by_metric.get(metric_name)
            if series is None:
                continue
            rule = PROCESS_THRESHOLDS[metric_name]
            anomalies += _check_threshold(metric_name, subsystem, series, rule=rule)
            anomalies += _check_spikes(metric_name, subsystem, series, rule=rule)
        rss_series = series_by_metric.get("rss_mb")
        if rss_series is not None:
            anomalies += _check_rss_growth(process, rss_series)

    anomalies.sort(key=lambda a: SEVERITY_ORDER.get(a.severity, 0), reverse=True)
    return anomalies


def anomalies_to_dicts(anomalies: List[Anomaly]) -> List[Dict]:
    return [a.to_dict() for a in anomalies]


def overall_health(anomalies: List[Anomaly]) -> str:
    """Roll up a list of anomalies into a single health label."""
    if not anomalies:
        return "healthy"
    top_severity = max((SEVERITY_ORDER.get(a.severity, 0) for a in anomalies), default=0)
    for label, rank in SEVERITY_ORDER.items():
        if rank == top_severity:
            return label
    return "healthy"
