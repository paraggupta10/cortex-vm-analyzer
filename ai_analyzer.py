"""
ai_analyzer.py

Turns summary statistics + rule-based anomalies (from data_processor.py and
anomaly_detector.py) into a human-readable narrative, optionally using the
public OpenAI API.

Design principle: the AI call is a pure enhancement, never a hard
dependency. If the API key is missing, the network call fails, or the
response can't be parsed as the expected JSON shape, we silently fall back
to a deterministic, rule-based narrative built directly from the detected
anomalies. No exception from this module should ever reach the UI layer.

Expected result shape (both AI and fallback paths produce this):
{
  "summary": str,
  "diagnostics": {"cpu": str, "memory": str, "disk": str, "network": str},
  "issues": [str, ...],
  "recommendations": [str, ...],
  "source": "ai" | "rule-based-fallback",
}
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from dotenv import load_dotenv

import anomaly_detector
import data_processor

load_dotenv()

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = (
    "You are an expert systems analyst who specializes in reading virtual "
    "machine infrastructure telemetry (CPU, memory, disk, network) and "
    "per-process telemetry (process CPU, resident memory, file "
    "descriptors) and explaining what is happening in plain language for "
    "an on-call engineer. Your job is to determine whether a degradation "
    "is a resource bottleneck, a memory leak, or another infra-level "
    "issue -- and if so, which specific process is responsible -- before "
    "anyone needs to start debugging at the application level. You are "
    "precise, avoid speculation beyond the given data, and always respond "
    "with strict JSON matching the requested schema -- no markdown, no "
    "commentary outside the JSON object."
)

RESPONSE_SCHEMA_HINT = {
    "summary": "one or two sentence overview of overall VM health",
    "diagnostics": {
        "cpu": "short assessment of CPU behavior",
        "memory": "short assessment of memory behavior",
        "disk": "short assessment of disk usage and I/O behavior",
        "network": "short assessment of network throughput behavior",
        "process": "short assessment of which process(es), if any, explain the VM-level findings",
    },
    "issues": ["short bullet describing a specific detected issue"],
    "recommendations": ["short actionable recommendation"],
}

REQUIRED_KEYS = {"summary", "diagnostics", "issues", "recommendations"}

# Values that mean "no real key configured" even though the env var is
# technically non-empty -- most commonly the literal placeholder left over
# from copying .env.example to .env without editing it.
PLACEHOLDER_KEY_VALUES = {"", "your-openai-api-key-here"}


def is_api_key_configured(value: Optional[str] = None) -> bool:
    """
    True if `value` (or OPENAI_API_KEY from the environment) looks like an
    actual key rather than being unset or left as the .env.example
    placeholder.
    """
    if value is None:
        value = os.environ.get("OPENAI_API_KEY", "")
    return bool(value) and value.strip().lower() not in PLACEHOLDER_KEY_VALUES


def _get_client():
    """Return an OpenAI client if a real key is configured, else None."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not is_api_key_configured(api_key):
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None
    try:
        return OpenAI(api_key=api_key)
    except Exception:
        return None


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrapping if the model added it."""
    text = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _validate_shape(data: Dict) -> bool:
    if not isinstance(data, dict):
        return False
    if not REQUIRED_KEYS.issubset(data.keys()):
        return False
    if not isinstance(data["diagnostics"], dict):
        return False
    if not isinstance(data["issues"], list):
        return False
    if not isinstance(data["recommendations"], list):
        return False
    return True


def _build_prompt(
    summary: Dict,
    anomalies: List[Dict],
    context_label: str = "single VM",
    process_summary: Optional[Dict] = None,
    process_anomalies: Optional[List[Dict]] = None,
) -> str:
    prompt = (
        f"Analyze the following {context_label} telemetry summary and the "
        "anomalies already detected by an independent rule-based system. "
        "VM-level anomalies tell you *that* something is off; process-level "
        "anomalies (if present) tell you *which process* is responsible -- "
        "prioritize identifying a specific process over a generic "
        "VM-level statement whenever the process data supports it. "
        "Explain what is happening and why it matters, referencing the "
        "concrete numbers where useful. Then propose concrete "
        "recommendations. Respond ONLY with a JSON object matching this "
        f"schema:\n{json.dumps(RESPONSE_SCHEMA_HINT, indent=2)}\n\n"
        f"VM-level summary statistics:\n{json.dumps(summary, indent=2)}\n\n"
        f"VM-level detected anomalies:\n{json.dumps(anomalies, indent=2)}"
    )
    if process_summary:
        prompt += f"\n\nPer-process summary statistics:\n{json.dumps(process_summary, indent=2)}"
    if process_anomalies:
        prompt += f"\n\nPer-process detected anomalies:\n{json.dumps(process_anomalies, indent=2)}"
    return prompt


def _call_openai(prompt: str, model: Optional[str] = None) -> Optional[Dict]:
    client = _get_client()
    if client is None:
        return None
    model_name = model or DEFAULT_MODEL
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )
        raw_text = response.choices[0].message.content or ""
    except Exception:
        return None

    cleaned = _strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return None

    if not _validate_shape(data):
        return None

    data["source"] = "ai"
    return data


# ---------------------------------------------------------------------------
# Deterministic rule-based fallback narrative
# ---------------------------------------------------------------------------

def _fallback_diagnostic_line(subsystem: str, anomalies: List[Dict], summary: Dict) -> str:
    related = [a for a in anomalies if a["subsystem"].startswith(subsystem) or a["metric"].startswith(subsystem)]
    if not related:
        return f"{subsystem.capitalize()} looks nominal across the analyzed window."
    worst = related[0]
    return f"{subsystem.capitalize()} shows {worst['severity']} behavior: {worst['message']}"


def _process_diagnostic_line(process_anomalies: List[Dict]) -> str:
    if not process_anomalies:
        return "No process is individually implicated -- if the VM-level metrics are anomalous, the cause looks infra-wide rather than one runaway process."
    worst = process_anomalies[0]
    return f"Process-level check points at '{worst['subsystem'].replace('process:', '')}': {worst['message']}"


def _rule_based_narrative(
    summary: Dict, anomalies: List[Dict], process_anomalies: Optional[List[Dict]] = None,
) -> Dict:
    process_anomalies = process_anomalies or []

    if not anomalies and not process_anomalies:
        return {
            "summary": (
                f"{summary.get('hostname', 'This host')} looks healthy for the "
                "analyzed window -- no threshold breaches or spikes were detected "
                "by the rule-based checks, at the VM or process level."
            ),
            "diagnostics": {
                "cpu": "CPU usage stayed within normal bounds.",
                "memory": "Memory usage stayed within normal bounds.",
                "disk": "Disk usage and I/O stayed within normal bounds.",
                "network": "Network throughput stayed within normal bounds.",
                "process": "No process shows anomalous CPU, memory, or file-descriptor behavior.",
            },
            "issues": [],
            "recommendations": [
                "No action required; continue routine monitoring.",
            ],
            "source": "rule-based-fallback",
        }

    all_findings = anomalies + process_anomalies
    top = all_findings[0]
    severities = {a["severity"] for a in all_findings}
    overall = "critical" if "critical" in severities else ("warning" if "warning" in severities else "info")

    summary_text = (
        f"{summary.get('hostname', 'This host')} shows {overall} level issues: "
        f"{len(all_findings)} anomaly(ies) detected across VM and process checks, "
        f"most notably '{top['message']}'"
    )

    diagnostics = {
        "cpu": _fallback_diagnostic_line("cpu", anomalies, summary),
        "memory": _fallback_diagnostic_line("memory", anomalies, summary),
        "disk": _fallback_diagnostic_line("disk", anomalies, summary),
        "network": _fallback_diagnostic_line("network", anomalies, summary),
        "process": _process_diagnostic_line(process_anomalies),
    }

    issues = [a["message"] for a in all_findings]

    recommendations: List[str] = []
    process_targets = {
        a["subsystem"].replace("process:", "") for a in process_anomalies
    }
    if process_targets:
        recommendations.append(
            f"Focus first on process(es) {', '.join(sorted(process_targets))} -- the process-level "
            "signal is more specific than the VM-level one and points at a resource bottleneck "
            "or leak there rather than a generic infra issue."
        )

    metrics_seen = {a["metric"] for a in anomalies}
    if "cpu_pct" in metrics_seen and not process_targets:
        recommendations.append(
            "Investigate top CPU-consuming processes and consider vertical/horizontal scaling."
        )
    if "memory_pct" in metrics_seen and not process_targets:
        recommendations.append(
            "Check for memory leaks in long-running processes; consider a rolling restart if confirmed."
        )
    if "disk_pct" in metrics_seen:
        recommendations.append(
            "Free up disk space or expand the volume before it reaches capacity; audit large/growing files."
        )
    if "disk_io_pct" in metrics_seen:
        recommendations.append(
            "Review I/O-heavy workloads and consider spreading load or upgrading storage throughput."
        )
    if "network_mbps" in metrics_seen:
        recommendations.append(
            "Inspect top network talkers and confirm the burst is expected traffic, not an incident."
        )
    if not recommendations:
        recommendations.append("Review the flagged metrics and monitor for recurrence.")

    return {
        "summary": summary_text,
        "diagnostics": diagnostics,
        "issues": issues,
        "recommendations": recommendations,
        "source": "rule-based-fallback",
    }


def analyze_vm(
    summary: Dict,
    anomalies: List[Dict],
    process_summary: Optional[Dict] = None,
    process_anomalies: Optional[List[Dict]] = None,
    model: Optional[str] = None,
) -> Dict:
    """
    Produce an analysis dict for a single VM, using both VM-level and
    process-level findings. Tries the OpenAI API first (if configured),
    and transparently falls back to a rule-based narrative on any
    failure. Never raises.
    """
    try:
        prompt = _build_prompt(
            summary, anomalies, context_label="single VM",
            process_summary=process_summary, process_anomalies=process_anomalies,
        )
        ai_result = _call_openai(prompt, model=model)
        if ai_result is not None:
            return ai_result
    except Exception:
        pass
    return _rule_based_narrative(summary, anomalies, process_anomalies=process_anomalies)


def compare_vms(
    summaries: List[Dict],
    anomalies_by_host: Dict[str, List[Dict]],
    process_summaries_by_host: Optional[Dict[str, Dict]] = None,
    process_anomalies_by_host: Optional[Dict[str, List[Dict]]] = None,
    model: Optional[str] = None,
) -> Dict:
    """
    Produce a comparative analysis across 2+ hosts, at both the VM and
    process level. The process-level comparison is the core value here:
    it's what turns "host B looks unhealthy" into "host B's cache-agent
    process is using 600MB more RSS than the same process on host A."

    Args:
        summaries: list of summary-stat dicts (see data_processor.summarize)
        anomalies_by_host: mapping hostname -> list of anomaly dicts
        process_summaries_by_host: mapping hostname -> summarize_processes() result
        process_anomalies_by_host: mapping hostname -> list of process anomaly dicts
    """
    process_summaries_by_host = process_summaries_by_host or {}
    process_anomalies_by_host = process_anomalies_by_host or {}
    try:
        prompt = (
            "Compare the following virtual machines' telemetry summaries and "
            "their independently detected anomalies, at both the VM level "
            "and the per-process level. The goal is to determine whether an "
            "unhealthy-looking host's problem is a resource bottleneck, a "
            "memory leak, or another infra-level issue in a *specific "
            "process* -- prefer naming a process over a generic VM-level "
            "statement whenever the process data supports it. Identify "
            "patterns, imbalances between hosts, and whether any host is an "
            "outlier. Respond ONLY with a JSON object matching this "
            f"schema:\n{json.dumps(RESPONSE_SCHEMA_HINT, indent=2)}\n\n"
            f"VM-level summaries:\n{json.dumps(summaries, indent=2)}\n\n"
            f"VM-level anomalies by host:\n{json.dumps(anomalies_by_host, indent=2)}\n\n"
            f"Per-process summaries by host:\n{json.dumps(process_summaries_by_host, indent=2)}\n\n"
            f"Per-process anomalies by host:\n{json.dumps(process_anomalies_by_host, indent=2)}"
        )
        ai_result = _call_openai(prompt, model=model)
        if ai_result is not None:
            return ai_result
    except Exception:
        pass

    return _rule_based_compare(summaries, anomalies_by_host, process_summaries_by_host, process_anomalies_by_host)


def _rule_based_compare(
    summaries: List[Dict],
    anomalies_by_host: Dict[str, List[Dict]],
    process_summaries_by_host: Optional[Dict[str, Dict]] = None,
    process_anomalies_by_host: Optional[Dict[str, List[Dict]]] = None,
) -> Dict:
    process_summaries_by_host = process_summaries_by_host or {}
    process_anomalies_by_host = process_anomalies_by_host or {}

    hosts = [s.get("hostname", "unknown") for s in summaries]
    total_anomalies = {h: len(anomalies_by_host.get(h, [])) for h in hosts}
    worst_host = max(total_anomalies, key=total_anomalies.get) if total_anomalies else None
    healthiest_host = min(total_anomalies, key=total_anomalies.get) if total_anomalies else None

    cpu_avgs = {s.get("hostname", "unknown"): s.get("cpu_pct", {}).get("avg", 0.0) for s in summaries}
    mem_avgs = {s.get("hostname", "unknown"): s.get("memory_pct", {}).get("avg", 0.0) for s in summaries}

    process_compare_df = data_processor.compare_process_summaries(process_summaries_by_host)
    top_outlier = None
    if not process_compare_df.empty:
        top_row = process_compare_df.iloc[0]
        if top_row["spread"] > 0:
            per_host_values = ", ".join(
                f"{h}={top_row[h]}" for h in hosts if h in process_compare_df.columns and top_row.get(h) is not None
            )
            top_outlier = (
                f"process '{top_row['process']}' ({top_row['metric']}) has the largest spread across "
                f"hosts (spread={top_row['spread']}, {per_host_values})"
            )

    summary_text = (
        f"Compared {len(hosts)} hosts ({', '.join(hosts)}). "
        f"{worst_host} has the most detected anomalies ({total_anomalies.get(worst_host, 0)}); "
        f"{healthiest_host} looks the healthiest "
        f"({total_anomalies.get(healthiest_host, 0)} anomalies)."
    )
    if top_outlier:
        summary_text += f" At the process level, {top_outlier} -- the clearest single lead for where to look first."

    diagnostics = {
        "cpu": "Average CPU by host: " + ", ".join(f"{h}={v:.1f}%" for h, v in cpu_avgs.items()),
        "memory": "Average memory by host: " + ", ".join(f"{h}={v:.1f}%" for h, v in mem_avgs.items()),
        "disk": "See per-host disk anomalies in the issues list below.",
        "network": "See per-host network anomalies in the issues list below.",
        "process": (
            f"Biggest cross-host outlier: {top_outlier}." if top_outlier else
            "No process shows a meaningful spread across the compared hosts."
        ),
    }

    issues: List[str] = []
    for host, anomalies in anomalies_by_host.items():
        for a in anomalies:
            issues.append(f"[{host}] {a['message']}")
    for host, anomalies in process_anomalies_by_host.items():
        for a in anomalies:
            issues.append(f"[{host}] {a['message']}")

    recommendations = [
        f"Prioritize investigation on {worst_host}, which shows the most anomalies." if worst_host else
        "No anomalies detected across compared hosts.",
    ]
    if top_outlier:
        recommendations.append(
            f"Start with {top_outlier.split(' has')[0]} on the affected host -- this is a more specific "
            "lead than the VM-level averages above, and points at a resource bottleneck or leak in that "
            "process rather than the application layer."
        )
    recommendations.append(
        "Consider redistributing load if one host is consistently hotter than its peers."
    )

    return {
        "summary": summary_text,
        "diagnostics": diagnostics,
        "issues": issues,
        "recommendations": recommendations,
        "source": "rule-based-fallback",
    }
