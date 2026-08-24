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

load_dotenv()

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = (
    "You are an expert systems analyst who specializes in reading virtual "
    "machine infrastructure telemetry (CPU, memory, disk, network) and "
    "explaining what is happening in plain language for an on-call "
    "engineer. You are precise, avoid speculation beyond the given data, "
    "and always respond with strict JSON matching the requested schema -- "
    "no markdown, no commentary outside the JSON object."
)

RESPONSE_SCHEMA_HINT = {
    "summary": "one or two sentence overview of overall VM health",
    "diagnostics": {
        "cpu": "short assessment of CPU behavior",
        "memory": "short assessment of memory behavior",
        "disk": "short assessment of disk usage and I/O behavior",
        "network": "short assessment of network throughput behavior",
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


def _build_prompt(summary: Dict, anomalies: List[Dict], context_label: str = "single VM") -> str:
    return (
        f"Analyze the following {context_label} telemetry summary and the "
        "anomalies already detected by an independent rule-based system. "
        "Explain what is happening and why it matters, referencing the "
        "concrete numbers where useful. Then propose concrete "
        "recommendations. Respond ONLY with a JSON object matching this "
        f"schema:\n{json.dumps(RESPONSE_SCHEMA_HINT, indent=2)}\n\n"
        f"Summary statistics:\n{json.dumps(summary, indent=2)}\n\n"
        f"Detected anomalies:\n{json.dumps(anomalies, indent=2)}"
    )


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


def _rule_based_narrative(summary: Dict, anomalies: List[Dict]) -> Dict:
    if not anomalies:
        return {
            "summary": (
                f"{summary.get('hostname', 'This host')} looks healthy for the "
                "analyzed window -- no threshold breaches or spikes were detected "
                "by the rule-based checks."
            ),
            "diagnostics": {
                "cpu": "CPU usage stayed within normal bounds.",
                "memory": "Memory usage stayed within normal bounds.",
                "disk": "Disk usage and I/O stayed within normal bounds.",
                "network": "Network throughput stayed within normal bounds.",
            },
            "issues": [],
            "recommendations": [
                "No action required; continue routine monitoring.",
            ],
            "source": "rule-based-fallback",
        }

    top = anomalies[0]
    severities = {a["severity"] for a in anomalies}
    overall = "critical" if "critical" in severities else ("warning" if "warning" in severities else "info")

    summary_text = (
        f"{summary.get('hostname', 'This host')} shows {overall} level issues: "
        f"{len(anomalies)} anomaly(ies) detected, most notably '{top['message']}'"
    )

    diagnostics = {
        "cpu": _fallback_diagnostic_line("cpu", anomalies, summary),
        "memory": _fallback_diagnostic_line("memory", anomalies, summary),
        "disk": _fallback_diagnostic_line("disk", anomalies, summary),
        "network": _fallback_diagnostic_line("network", anomalies, summary),
    }

    issues = [a["message"] for a in anomalies]

    recommendations: List[str] = []
    metrics_seen = {a["metric"] for a in anomalies}
    if "cpu_pct" in metrics_seen:
        recommendations.append(
            "Investigate top CPU-consuming processes and consider vertical/horizontal scaling."
        )
    if "memory_pct" in metrics_seen:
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


def analyze_vm(summary: Dict, anomalies: List[Dict], model: Optional[str] = None) -> Dict:
    """
    Produce an analysis dict for a single VM. Tries the OpenAI API first
    (if configured), and transparently falls back to a rule-based
    narrative on any failure. Never raises.
    """
    try:
        prompt = _build_prompt(summary, anomalies, context_label="single VM")
        ai_result = _call_openai(prompt, model=model)
        if ai_result is not None:
            return ai_result
    except Exception:
        pass
    return _rule_based_narrative(summary, anomalies)


def compare_vms(summaries: List[Dict], anomalies_by_host: Dict[str, List[Dict]],
                 model: Optional[str] = None) -> Dict:
    """
    Produce a comparative analysis across 2+ hosts.

    Args:
        summaries: list of summary-stat dicts (see data_processor.summarize)
        anomalies_by_host: mapping hostname -> list of anomaly dicts
    """
    try:
        prompt = (
            "Compare the following virtual machines' telemetry summaries and "
            "their independently detected anomalies. Identify patterns, "
            "imbalances between hosts, and whether any host is an outlier. "
            "Respond ONLY with a JSON object matching this schema:\n"
            f"{json.dumps(RESPONSE_SCHEMA_HINT, indent=2)}\n\n"
            f"Summaries:\n{json.dumps(summaries, indent=2)}\n\n"
            f"Anomalies by host:\n{json.dumps(anomalies_by_host, indent=2)}"
        )
        ai_result = _call_openai(prompt, model=model)
        if ai_result is not None:
            return ai_result
    except Exception:
        pass

    return _rule_based_compare(summaries, anomalies_by_host)


def _rule_based_compare(summaries: List[Dict], anomalies_by_host: Dict[str, List[Dict]]) -> Dict:
    hosts = [s.get("hostname", "unknown") for s in summaries]
    total_anomalies = {h: len(anomalies_by_host.get(h, [])) for h in hosts}
    worst_host = max(total_anomalies, key=total_anomalies.get) if total_anomalies else None
    healthiest_host = min(total_anomalies, key=total_anomalies.get) if total_anomalies else None

    cpu_avgs = {s.get("hostname", "unknown"): s.get("cpu_pct", {}).get("avg", 0.0) for s in summaries}
    mem_avgs = {s.get("hostname", "unknown"): s.get("memory_pct", {}).get("avg", 0.0) for s in summaries}

    summary_text = (
        f"Compared {len(hosts)} hosts ({', '.join(hosts)}). "
        f"{worst_host} has the most detected anomalies ({total_anomalies.get(worst_host, 0)}); "
        f"{healthiest_host} looks the healthiest "
        f"({total_anomalies.get(healthiest_host, 0)} anomalies)."
    )

    diagnostics = {
        "cpu": "Average CPU by host: " + ", ".join(f"{h}={v:.1f}%" for h, v in cpu_avgs.items()),
        "memory": "Average memory by host: " + ", ".join(f"{h}={v:.1f}%" for h, v in mem_avgs.items()),
        "disk": "See per-host disk anomalies in the issues list below.",
        "network": "See per-host network anomalies in the issues list below.",
    }

    issues: List[str] = []
    for host, anomalies in anomalies_by_host.items():
        for a in anomalies:
            issues.append(f"[{host}] {a['message']}")

    recommendations = [
        f"Prioritize investigation on {worst_host}, which shows the most anomalies." if worst_host else
        "No anomalies detected across compared hosts.",
        "Consider redistributing load if one host is consistently hotter than its peers.",
    ]

    return {
        "summary": summary_text,
        "diagnostics": diagnostics,
        "issues": issues,
        "recommendations": recommendations,
        "source": "rule-based-fallback",
    }
