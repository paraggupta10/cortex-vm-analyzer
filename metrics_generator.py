"""
metrics_generator.py

Synthetic virtual-machine metrics generator.

This module produces realistic-looking, entirely synthetic time-series
metrics for a fictional virtual machine. Nothing here talks to any real
infrastructure -- every data point is generated in-process using smooth
randomized baselines (sine-wave daily patterns + gaussian noise) with
optional injected anomalies.

Reproducibility: when a hostname is supplied, the random generator is
seeded deterministically from that hostname (plus the anomaly mode) so
repeated runs against the same host produce the same "incident" for demo
purposes. Passing seed=None or asking for a "random" host will produce a
fresh, non-deterministic scenario each time.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Demo fixtures -- obviously fictional hostnames, never real infrastructure.
# ---------------------------------------------------------------------------

DEMO_HOSTNAMES = [
    "demo-web-01",
    "demo-web-02",
    "demo-db-primary",
    "demo-db-replica",
    "demo-cache-01",
    "demo-cache-02",
    "demo-worker-01",
    "demo-lb-01",
]

DISK_MOUNTPOINTS = ["/", "/data"]
NETWORK_INTERFACES = ["eth0", "eth1"]

# Generic process names -- every demo host runs the same fictional set of
# processes, which is what makes host-to-host process comparison meaningful:
# the same process on two "identical" hosts should look similar unless
# something is actually wrong with one of them.
PROCESS_NAMES = ["app-server", "worker", "cache-agent", "db-proxy"]

TIME_WINDOW_PRESETS = {
    "1h": timedelta(hours=1),
    "6h": timedelta(hours=6),
    "24h": timedelta(hours=24),
    "3d": timedelta(days=3),
    "7d": timedelta(days=7),
}

ANOMALY_KINDS = ["none", "cpu_spike", "memory_leak", "disk_fill", "network_saturation"]

# Resolution: pick a sample interval that keeps series sizes reasonable
# across the supported window range (1h -> ~60 points, 7d -> ~2016 points).
SAMPLE_INTERVAL_MINUTES = 5


def _seed_from_hostname(hostname: str, salt: str = "") -> int:
    """Derive a stable integer seed from a hostname (+ optional salt)."""
    digest = hashlib.md5(f"{hostname}:{salt}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def random_demo_hostname(rng: Optional[random.Random] = None) -> str:
    """Return a random fictional hostname, e.g. demo-web-07."""
    rng = rng or random.Random()
    role = rng.choice(["web", "db", "cache", "worker", "lb", "api", "queue"])
    number = rng.randint(1, 25)
    return f"demo-{role}-{number:02d}"


@dataclass
class VMMetrics:
    """Container for a generated VM metrics bundle."""

    hostname: str
    start: datetime
    end: datetime
    interval_minutes: int
    timestamps: List[datetime]
    cpu_pct: np.ndarray
    memory_pct: np.ndarray
    disk_pct: Dict[str, np.ndarray]
    disk_io_pct: np.ndarray
    network_mbps: Dict[str, np.ndarray]
    process_metrics: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    injected_anomaly: str = "none"
    metadata: Dict = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten the VM-level metrics bundle into a tidy pandas DataFrame."""
        data = {
            "timestamp": self.timestamps,
            "cpu_pct": self.cpu_pct,
            "memory_pct": self.memory_pct,
            "disk_io_pct": self.disk_io_pct,
        }
        for mount, series in self.disk_pct.items():
            data[f"disk_pct[{mount}]"] = series
        for iface, series in self.network_mbps.items():
            data[f"network_mbps[{iface}]"] = series
        return pd.DataFrame(data)

    def process_dataframe(self) -> pd.DataFrame:
        """Flatten per-process metrics into a tidy, long-form DataFrame with
        one row per (timestamp, process)."""
        frames = []
        for proc, series_by_metric in self.process_metrics.items():
            frame = {"timestamp": self.timestamps, "process": proc}
            frame.update(series_by_metric)
            frames.append(pd.DataFrame(frame))
        if not frames:
            return pd.DataFrame(columns=["timestamp", "process"])
        return pd.concat(frames, ignore_index=True)


def _daily_wave(n_points: int, interval_minutes: int, phase_hours: float = 0.0,
                 amplitude: float = 1.0) -> np.ndarray:
    """Smooth sine wave with a 24h period to emulate a daily usage pattern."""
    minutes = np.arange(n_points) * interval_minutes
    hours = minutes / 60.0
    return amplitude * np.sin(2 * np.pi * (hours + phase_hours) / 24.0)


def _clip(series: np.ndarray, low: float = 0.0, high: float = 100.0) -> np.ndarray:
    return np.clip(series, low, high)


def generate_vm_metrics(
    hostname: str,
    window: str = "24h",
    anomaly: str = "auto",
    seed: Optional[int] = None,
) -> VMMetrics:
    """
    Generate a synthetic metrics bundle for a single VM.

    Args:
        hostname: fictional hostname, e.g. "demo-web-01"
        window: one of TIME_WINDOW_PRESETS keys ("1h", "6h", "24h", "3d", "7d")
        anomaly: "auto" (deterministically derived from hostname),
                 "none", or one of ANOMALY_KINDS to force a specific scenario,
                 or "random" to pick one uniformly at random (non-reproducible)
        seed: optional explicit seed overriding hostname-derived determinism
    """
    if window not in TIME_WINDOW_PRESETS:
        raise ValueError(f"Unknown window '{window}'. Options: {list(TIME_WINDOW_PRESETS)}")

    delta = TIME_WINDOW_PRESETS[window]
    interval_minutes = SAMPLE_INTERVAL_MINUTES
    n_points = max(2, int(delta.total_seconds() // 60 // interval_minutes))

    end = datetime.now(timezone.utc).replace(microsecond=0)
    start = end - delta
    timestamps = [start + timedelta(minutes=interval_minutes * i) for i in range(n_points)]

    if anomaly == "auto":
        anomaly_seed = seed if seed is not None else _seed_from_hostname(hostname, "anomaly")
        anomaly = ANOMALY_KINDS[anomaly_seed % len(ANOMALY_KINDS)]
    elif anomaly == "random":
        anomaly = random.choice(ANOMALY_KINDS)

    base_seed = seed if seed is not None else _seed_from_hostname(hostname, window)
    rng = np.random.default_rng(base_seed)
    py_rng = random.Random(base_seed)

    # --- baseline CPU: daily wave + noise around a per-host baseline load ---
    cpu_baseline = 20 + (base_seed % 30)  # 20-49% baseline, stable per host
    cpu_phase = (base_seed % 24)
    cpu = cpu_baseline + 15 * _daily_wave(n_points, interval_minutes, phase_hours=cpu_phase)
    cpu += rng.normal(0, 3.0, n_points)
    cpu = _clip(cpu)

    # --- baseline memory: slow daily wave, generally stickier than CPU ---
    mem_baseline = 35 + (base_seed % 25)
    memory = mem_baseline + 8 * _daily_wave(n_points, interval_minutes, phase_hours=cpu_phase + 4)
    memory += rng.normal(0, 1.5, n_points)
    memory = _clip(memory)

    # --- disk usage per mountpoint: near-flat with tiny organic growth ---
    disk_pct: Dict[str, np.ndarray] = {}
    for i, mount in enumerate(DISK_MOUNTPOINTS):
        mount_base = 40 + ((base_seed >> (i * 4)) % 30)
        drift = np.linspace(0, py_rng.uniform(0.1, 1.0), n_points)
        noise = rng.normal(0, 0.4, n_points)
        disk_pct[mount] = _clip(mount_base + drift + noise)

    # --- disk I/O utilization %: bursty around a modest baseline ---
    io_baseline = 10 + (base_seed % 15)
    disk_io = io_baseline + 6 * _daily_wave(n_points, interval_minutes, phase_hours=cpu_phase + 2)
    disk_io += np.abs(rng.normal(0, 4.0, n_points))
    disk_io = _clip(disk_io)

    # --- network throughput per interface (Mbps), capped at a link speed ---
    link_speed = 1000.0
    network_mbps: Dict[str, np.ndarray] = {}
    for i, iface in enumerate(NETWORK_INTERFACES):
        iface_base = 50 + ((base_seed >> (i * 6)) % 150)
        wave = iface_base + iface_base * 0.6 * _daily_wave(
            n_points, interval_minutes, phase_hours=cpu_phase + i
        )
        noise = np.abs(rng.normal(0, iface_base * 0.1 + 1, n_points))
        network_mbps[iface] = _clip(wave + noise, low=0.0, high=link_speed)

    # --- per-process metrics: every host runs the same fictional process
    # set (PROCESS_NAMES), which is what makes comparing "the same process"
    # across a healthy and an unhealthy host meaningful -- a real
    # resource-bottleneck or memory-leak investigation usually starts at
    # the VM level, then drills into *which process* is actually
    # responsible before ever looking at application logs.
    process_metrics: Dict[str, Dict[str, np.ndarray]] = {}
    for i, proc in enumerate(PROCESS_NAMES):
        proc_seed = (base_seed ^ ((i + 1) * 0x9E3779B1)) & 0xFFFFFFFF
        proc_rng = np.random.default_rng(proc_seed)

        cpu_base = 5 + (proc_seed % 20)  # 5-24% baseline per process
        proc_cpu = cpu_base + 4 * _daily_wave(n_points, interval_minutes, phase_hours=cpu_phase + i)
        proc_cpu = _clip(proc_cpu + proc_rng.normal(0, 1.5, n_points))

        rss_base = 150 + (proc_seed % 400)  # 150-549 MB baseline, roughly stable
        proc_rss = _clip(rss_base + proc_rng.normal(0, rss_base * 0.03, n_points), low=10.0, high=8192.0)

        fd_base = 20 + (proc_seed % 60)
        proc_fd = fd_base + np.abs(proc_rng.normal(0, 3.0, n_points))

        thread_base = 4 + (proc_seed % 12)
        proc_threads = float(thread_base) + np.abs(proc_rng.normal(0, 0.5, n_points))

        process_metrics[proc] = {
            "cpu_pct": proc_cpu,
            "rss_mb": proc_rss,
            "fd_count": proc_fd,
            "threads": proc_threads,
        }

    # --- inject the chosen anomaly scenario ---
    if anomaly == "cpu_spike":
        spike_len = max(3, n_points // 12)
        spike_start = rng.integers(low=n_points // 3, high=max(n_points // 3 + 1, n_points - spike_len))
        cpu[spike_start:spike_start + spike_len] = _clip(
            cpu[spike_start:spike_start + spike_len] + rng.uniform(40, 55, spike_len)
        )
        # The VM-level spike is driven by one specific runaway process --
        # this is the process-level signature that a "which process is
        # actually the outlier" comparison should surface.
        target_process = PROCESS_NAMES[base_seed % len(PROCESS_NAMES)]
        proc_cpu = process_metrics[target_process]["cpu_pct"]
        proc_cpu[spike_start:spike_start + spike_len] = _clip(
            proc_cpu[spike_start:spike_start + spike_len] + rng.uniform(35, 50, spike_len)
        )
    elif anomaly == "memory_leak":
        leak_start = n_points // 4
        ramp = np.linspace(0, 45, n_points - leak_start)
        memory[leak_start:] = _clip(memory[leak_start:] + ramp)
        # Same idea: the VM-level memory growth traces back to one
        # process whose RSS climbs steadily -- the classic memory-leak
        # signature a process-level comparison is meant to catch.
        target_process = PROCESS_NAMES[base_seed % len(PROCESS_NAMES)]
        rss_ramp = np.linspace(0, py_rng.uniform(300, 650), n_points - leak_start)
        process_metrics[target_process]["rss_mb"][leak_start:] = _clip(
            process_metrics[target_process]["rss_mb"][leak_start:] + rss_ramp, low=10.0, high=8192.0
        )
    elif anomaly == "disk_fill":
        target_mount = DISK_MOUNTPOINTS[base_seed % len(DISK_MOUNTPOINTS)]
        fill_start = n_points // 5
        ramp = np.linspace(0, 55, n_points - fill_start)
        disk_pct[target_mount][fill_start:] = _clip(disk_pct[target_mount][fill_start:] + ramp)
    elif anomaly == "network_saturation":
        target_iface = NETWORK_INTERFACES[base_seed % len(NETWORK_INTERFACES)]
        burst_len = max(3, n_points // 15)
        burst_start = rng.integers(low=n_points // 2, high=max(n_points // 2 + 1, n_points - burst_len))
        network_mbps[target_iface][burst_start:burst_start + burst_len] = link_speed * rng.uniform(
            0.85, 0.99, burst_len
        )

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": window,
        "seed": base_seed,
        "synthetic": True,
    }

    return VMMetrics(
        hostname=hostname,
        start=start,
        end=end,
        interval_minutes=interval_minutes,
        timestamps=timestamps,
        cpu_pct=cpu,
        memory_pct=memory,
        disk_pct=disk_pct,
        disk_io_pct=disk_io,
        network_mbps=network_mbps,
        process_metrics=process_metrics,
        injected_anomaly=anomaly,
        metadata=metadata,
    )
