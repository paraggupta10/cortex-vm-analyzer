"""
data_processor.py

Aggregation, summarization, and adaptive downsampling for VM metrics
time-series produced by metrics_generator.py.

Two responsibilities:
  1. summarize() -- reduce a raw metrics DataFrame to per-metric
     min/max/avg/p95 statistics, cheap enough to hand to an LLM prompt.
  2. downsample() -- if a series has more than MAX_POINTS points, resample
     it down (via simple bucket-averaging) so chart payloads and any
     downstream AI prompt stay small regardless of the requested window.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

# Above this many rows, adaptive downsampling kicks in for chart/prompt use.
MAX_POINTS = 2000


def downsample(df: pd.DataFrame, max_points: int = MAX_POINTS) -> pd.DataFrame:
    """
    Bucket-average a time-indexed DataFrame down to at most `max_points`
    rows. Non-numeric columns (e.g. the timestamp column itself, if kept as
    a column rather than the index) are preserved by taking the bucket's
    first value.
    """
    n = len(df)
    if n <= max_points:
        return df.reset_index(drop=True)

    bucket_size = int(np.ceil(n / max_points))
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    other_cols = [c for c in df.columns if c not in numeric_cols]

    bucket_ids = np.arange(n) // bucket_size
    grouped = df.groupby(bucket_ids)

    agg: Dict[str, pd.Series] = {}
    for col in numeric_cols:
        agg[col] = grouped[col].mean()
    for col in other_cols:
        agg[col] = grouped[col].first()

    result = pd.DataFrame(agg).reset_index(drop=True)
    # Keep original column order.
    return result[[c for c in df.columns if c in result.columns]]


def _series_stats(values: np.ndarray) -> Dict[str, float]:
    if len(values) == 0:
        return {"min": 0.0, "max": 0.0, "avg": 0.0, "p95": 0.0}
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "avg": float(np.mean(values)),
        "p95": float(np.percentile(values, 95)),
    }


def summarize(metrics) -> Dict[str, Dict]:
    """
    Build a compact summary-statistics dict from a VMMetrics object
    (see metrics_generator.VMMetrics). Shape:

    {
      "hostname": str,
      "window": str,
      "cpu_pct": {min, max, avg, p95},
      "memory_pct": {min, max, avg, p95},
      "disk_io_pct": {min, max, avg, p95},
      "disk_pct": {"/": {...}, "/data": {...}},
      "network_mbps": {"eth0": {...}, "eth1": {...}},
      "point_count": int,
    }
    """
    summary: Dict[str, Dict] = {
        "hostname": metrics.hostname,
        "window": metrics.metadata.get("window"),
        "start": metrics.start.isoformat(),
        "end": metrics.end.isoformat(),
        "point_count": len(metrics.timestamps),
        "cpu_pct": _series_stats(metrics.cpu_pct),
        "memory_pct": _series_stats(metrics.memory_pct),
        "disk_io_pct": _series_stats(metrics.disk_io_pct),
        "disk_pct": {
            mount: _series_stats(series) for mount, series in metrics.disk_pct.items()
        },
        "network_mbps": {
            iface: _series_stats(series) for iface, series in metrics.network_mbps.items()
        },
    }
    return summary


def summarize_processes(metrics) -> Dict[str, Dict]:
    """
    Build per-process summary statistics from a VMMetrics object's
    process_metrics. Shape:

    {
      "app-server": {"cpu_pct": {...}, "rss_mb": {...}, "fd_count": {...}},
      "worker": {...},
      ...
    }
    """
    return {
        process: {
            metric_name: _series_stats(series)
            for metric_name, series in series_by_metric.items()
        }
        for process, series_by_metric in getattr(metrics, "process_metrics", {}).items()
    }


def process_summary_table(process_summary: Dict[str, Dict]) -> pd.DataFrame:
    """Flatten a summarize_processes() result into a display-friendly DataFrame."""
    rows: List[Dict] = []
    for process, stats_by_metric in process_summary.items():
        for metric_name, stats in stats_by_metric.items():
            rows.append({
                "process": process,
                "metric": metric_name,
                "min": round(stats["min"], 2),
                "avg": round(stats["avg"], 2),
                "p95": round(stats["p95"], 2),
                "max": round(stats["max"], 2),
            })
    return pd.DataFrame(rows)


def compare_process_summaries(process_summaries_by_host: Dict[str, Dict]) -> pd.DataFrame:
    """
    Build a cross-host process comparison table: one row per
    (process, metric), one column per host (that host's average value),
    plus a 'spread' column (max - min across hosts), sorted so the
    largest spread comes first.

    This is the core "is the difference between a healthy and an
    unhealthy host already visible at the process level" view -- a large
    spread on one process's rss_mb or cpu_pct is exactly the kind of
    signal that points at a resource bottleneck or leak in a specific
    process before ever opening application logs.
    """
    hosts = list(process_summaries_by_host.keys())
    processes: List[str] = []
    for host_summary in process_summaries_by_host.values():
        for proc in host_summary.keys():
            if proc not in processes:
                processes.append(proc)

    metric_names = ["cpu_pct", "rss_mb", "fd_count"]
    rows: List[Dict] = []
    for proc in processes:
        for metric_name in metric_names:
            row: Dict = {"process": proc, "metric": metric_name}
            values = []
            for host in hosts:
                stats = process_summaries_by_host.get(host, {}).get(proc, {}).get(metric_name)
                avg = stats["avg"] if stats else None
                row[host] = round(avg, 2) if avg is not None else None
                if avg is not None:
                    values.append(avg)
            row["spread"] = round(max(values) - min(values), 2) if len(values) >= 2 else 0.0
            rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("spread", ascending=False).reset_index(drop=True)
    return df


def summary_table(summary: Dict) -> pd.DataFrame:
    """Flatten a summary dict into a display-friendly DataFrame."""
    rows: List[Dict] = []

    def add_row(metric_name: str, stats: Dict[str, float]):
        rows.append({
            "metric": metric_name,
            "min": round(stats["min"], 2),
            "avg": round(stats["avg"], 2),
            "p95": round(stats["p95"], 2),
            "max": round(stats["max"], 2),
        })

    add_row("cpu_pct", summary["cpu_pct"])
    add_row("memory_pct", summary["memory_pct"])
    add_row("disk_io_pct", summary["disk_io_pct"])
    for mount, stats in summary["disk_pct"].items():
        add_row(f"disk_pct[{mount}]", stats)
    for iface, stats in summary["network_mbps"].items():
        add_row(f"network_mbps[{iface}]", stats)

    return pd.DataFrame(rows)
