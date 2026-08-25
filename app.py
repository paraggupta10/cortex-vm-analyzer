"""
app.py

Cortex VM Analyzer -- a Streamlit demo of an AI-augmented observability
pattern: synthetic metrics -> processing -> rule-based anomaly detection
-> AI narrative (with an offline rule-based fallback) -> interactive
dashboard -> caching/history -> PDF export.

Everything in this demo is synthetic. No real infrastructure, VM, or
monitoring backend is ever contacted. See README.md for the full
architecture write-up.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

import ai_analyzer
import anomaly_detector
import cache_manager
import data_processor
import history_db
import metrics_generator
import report_generator

load_dotenv()

st.set_page_config(page_title="Cortex VM Analyzer", page_icon="📈", layout="wide")

history_db.init_db()

WINDOW_OPTIONS = list(metrics_generator.TIME_WINDOW_PRESETS.keys())


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _init_state():
    defaults = {
        "current_hostname": metrics_generator.DEMO_HOSTNAMES[0],
        "current_window": "24h",
        "last_result": None,
        "last_cache_hit": False,
        "compare_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


# ---------------------------------------------------------------------------
# Core analysis pipeline (shared by single-VM and compare flows)
# ---------------------------------------------------------------------------

def run_single_analysis(hostname: str, window: str, use_cache: bool = True):
    """
    Run the full pipeline for one host: generate metrics -> summarize ->
    detect anomalies (VM-level and process-level) -> AI (or fallback)
    narrative. Uses the disk cache when possible. Returns
    (result_dict, cache_hit, df, summary, anomalies, process_df,
    process_summary, process_anomalies).
    """
    cache_key = cache_manager.make_cache_key(hostname, window, kind="single")

    metrics = metrics_generator.generate_vm_metrics(hostname, window=window)
    df = metrics.to_dataframe()
    process_df = metrics.process_dataframe()
    summary = data_processor.summarize(metrics)
    process_summary = data_processor.summarize_processes(metrics)
    anomalies = anomaly_detector.anomalies_to_dicts(anomaly_detector.detect_anomalies(metrics))
    process_anomalies = anomaly_detector.anomalies_to_dicts(anomaly_detector.detect_process_anomalies(metrics))

    if use_cache:
        cached = cache_manager.get(cache_key)
        if cached is not None:
            return cached, True, df, summary, anomalies, process_df, process_summary, process_anomalies

    analysis = ai_analyzer.analyze_vm(
        summary, anomalies, process_summary=process_summary, process_anomalies=process_anomalies,
    )
    cache_manager.set(cache_key, analysis)

    history_db.record_analysis(hostname, window, analysis, run_type="single")

    return analysis, False, df, summary, anomalies, process_df, process_summary, process_anomalies


def run_compare_analysis(hostnames, window: str, use_cache: bool = True):
    cache_key = cache_manager.make_cache_key(
        ",".join(sorted(hostnames)), window, kind="compare"
    )

    summaries = []
    anomalies_by_host = {}
    process_summaries_by_host = {}
    process_anomalies_by_host = {}
    for host in hostnames:
        metrics = metrics_generator.generate_vm_metrics(host, window=window)
        summary = data_processor.summarize(metrics)
        anomalies = anomaly_detector.anomalies_to_dicts(anomaly_detector.detect_anomalies(metrics))
        summaries.append(summary)
        anomalies_by_host[host] = anomalies
        process_summaries_by_host[host] = data_processor.summarize_processes(metrics)
        process_anomalies_by_host[host] = anomaly_detector.anomalies_to_dicts(
            anomaly_detector.detect_process_anomalies(metrics)
        )

    if use_cache:
        cached = cache_manager.get(cache_key)
        if cached is not None:
            return cached, True, summaries, anomalies_by_host, process_summaries_by_host, process_anomalies_by_host

    analysis = ai_analyzer.compare_vms(
        summaries, anomalies_by_host,
        process_summaries_by_host=process_summaries_by_host,
        process_anomalies_by_host=process_anomalies_by_host,
    )
    cache_manager.set(cache_key, analysis)
    history_db.record_analysis(",".join(hostnames), window, analysis, run_type="compare")

    return analysis, False, summaries, anomalies_by_host, process_summaries_by_host, process_anomalies_by_host


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def plot_metric(df: pd.DataFrame, columns, title: str, y_label: str) -> go.Figure:
    fig = go.Figure()
    for col in columns:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df[col], mode="lines", name=col))
    fig.update_layout(
        title=title, yaxis_title=y_label, xaxis_title="Time",
        height=350, margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("Cortex VM Analyzer")
st.sidebar.caption("Synthetic AI-augmented observability demo")

hostname_choice = st.sidebar.selectbox(
    "Hostname",
    options=metrics_generator.DEMO_HOSTNAMES + ["(custom)"],
    index=metrics_generator.DEMO_HOSTNAMES.index(st.session_state["current_hostname"])
    if st.session_state["current_hostname"] in metrics_generator.DEMO_HOSTNAMES else 0,
)

if hostname_choice == "(custom)":
    hostname_input = st.sidebar.text_input("Custom hostname", value="demo-custom-01")
else:
    hostname_input = hostname_choice

if st.sidebar.button("Generate random hostname"):
    hostname_input = metrics_generator.random_demo_hostname()
    st.session_state["current_hostname"] = hostname_input

window_input = st.sidebar.selectbox(
    "Time window", options=WINDOW_OPTIONS,
    index=WINDOW_OPTIONS.index(st.session_state["current_window"]),
)

run_clicked = st.sidebar.button("Run Analysis", type="primary")

st.sidebar.divider()
api_key_configured = ai_analyzer.is_api_key_configured()
if api_key_configured:
    st.sidebar.success("OpenAI API key detected -- AI narrative enabled.")
else:
    st.sidebar.info("No OpenAI API key found -- using rule-based fallback narrative.")

st.sidebar.caption(f"Cache entries: {cache_manager.cache_size()}")
if st.sidebar.button("Clear Cache"):
    removed = cache_manager.clear()
    st.sidebar.success(f"Cleared {removed} cache entr{'y' if removed == 1 else 'ies'}.")

st.title("Cortex VM Analyzer")
st.caption(
    "This is a demo using synthetically generated metrics -- no real infrastructure "
    "is queried. AI analysis requires an OpenAI API key (optional; falls back to "
    "rule-based analysis if not configured)."
)

if run_clicked:
    st.session_state["current_hostname"] = hostname_input
    st.session_state["current_window"] = window_input
    with st.spinner(f"Analyzing {hostname_input} over {window_input}..."):
        result, cache_hit, df, summary, anomalies, process_df, process_summary, process_anomalies = (
            run_single_analysis(hostname_input, window_input)
        )
    st.session_state["last_result"] = {
        "hostname": hostname_input,
        "window": window_input,
        "result": result,
        "df": df,
        "summary": summary,
        "anomalies": anomalies,
        "process_df": process_df,
        "process_summary": process_summary,
        "process_anomalies": process_anomalies,
    }
    st.session_state["last_cache_hit"] = cache_hit

tab_ai, tab_metrics, tab_raw, tab_compare, tab_history = st.tabs(
    ["AI Analysis", "Metrics Overview", "Raw Data", "Compare VMs", "History"]
)

# ---------------------------------------------------------------------------
# Tab: AI Analysis
# ---------------------------------------------------------------------------

with tab_ai:
    last = st.session_state.get("last_result")
    if last is None:
        st.info("Choose a hostname and time window in the sidebar, then click 'Run Analysis'.")
    else:
        result = last["result"]
        cache_hit = st.session_state.get("last_cache_hit", False)

        badge = "Cache hit" if cache_hit else "Freshly computed"
        source = result.get("source", "unknown")
        source_label = "AI-generated" if source == "ai" else "Rule-based fallback"

        col1, col2, col3 = st.columns(3)
        col1.metric("Host", last["hostname"])
        col2.metric("Window", last["window"])
        col3.metric("Narrative source", source_label)
        st.caption(f"{badge} | {len(last['anomalies'])} anomaly(ies) detected by rule engine")

        st.subheader("Summary")
        st.write(result.get("summary", ""))

        st.subheader("Diagnostics")
        diagnostics = result.get("diagnostics", {})
        diag_cols = st.columns(len(diagnostics) or 1)
        for col, (key, text) in zip(diag_cols, diagnostics.items()):
            with col:
                st.markdown(f"**{key.capitalize()}**")
                st.write(text)

        st.subheader("Issues")
        issues = result.get("issues", [])
        if issues:
            for issue in issues:
                st.markdown(f"- {issue}")
        else:
            st.write("No issues detected.")

        st.subheader("Recommendations")
        for rec in result.get("recommendations", []):
            st.markdown(f"- {rec}")

        pdf_bytes = report_generator.generate_single_vm_report(
            hostname=last["hostname"], window=last["window"],
            summary=last["summary"], anomalies=last["anomalies"],
            analysis=result, df=last["df"],
            process_summary=last.get("process_summary"),
            process_anomalies=last.get("process_anomalies"),
        )
        st.download_button(
            "Download PDF report", data=pdf_bytes,
            file_name=f"cortex-vm-analyzer_{last['hostname']}_{last['window']}.pdf",
            mime="application/pdf",
        )

# ---------------------------------------------------------------------------
# Tab: Metrics Overview
# ---------------------------------------------------------------------------

with tab_metrics:
    last = st.session_state.get("last_result")
    if last is None:
        st.info("Run an analysis first to see interactive charts.")
    else:
        df = last["df"]
        st.plotly_chart(plot_metric(df, ["cpu_pct"], "CPU Usage", "%"), use_container_width=True)
        st.plotly_chart(plot_metric(df, ["memory_pct"], "Memory Usage", "%"), use_container_width=True)

        disk_cols = [c for c in df.columns if c.startswith("disk_pct")]
        selected_disks = st.multiselect("Mountpoints", options=disk_cols, default=disk_cols)
        if selected_disks:
            st.plotly_chart(plot_metric(df, selected_disks, "Disk Usage", "%"), use_container_width=True)

        st.plotly_chart(plot_metric(df, ["disk_io_pct"], "Disk I/O Utilization", "%"), use_container_width=True)

        net_cols = [c for c in df.columns if c.startswith("network_mbps")]
        selected_ifaces = st.multiselect("Interfaces", options=net_cols, default=net_cols)
        if selected_ifaces:
            st.plotly_chart(plot_metric(df, selected_ifaces, "Network Throughput", "Mbps"), use_container_width=True)

        st.divider()
        st.subheader("Per-process metrics")
        st.caption(
            "The same process set runs on every demo host -- this is what makes "
            "comparing one process across hosts (see Compare VMs) a meaningful "
            "way to isolate a resource bottleneck or memory leak."
        )
        process_df = last.get("process_df")
        if process_df is not None and not process_df.empty:
            proc_metric = st.selectbox(
                "Process metric", options=["cpu_pct", "rss_mb", "fd_count", "threads"], key="proc_metric_select",
            )
            fig = go.Figure()
            for proc in sorted(process_df["process"].unique()):
                proc_series = process_df[process_df["process"] == proc]
                fig.add_trace(go.Scatter(
                    x=proc_series["timestamp"], y=proc_series[proc_metric], mode="lines", name=proc,
                ))
            fig.update_layout(
                title=f"Per-process {proc_metric}", yaxis_title=proc_metric, xaxis_title="Time",
                height=350, margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab: Raw Data
# ---------------------------------------------------------------------------

with tab_raw:
    last = st.session_state.get("last_result")
    if last is None:
        st.info("Run an analysis first to browse raw data.")
    else:
        st.subheader("Raw time-series")
        display_df = data_processor.downsample(last["df"])
        st.dataframe(display_df, use_container_width=True)
        st.caption(f"{len(last['df'])} raw points, showing {len(display_df)} after adaptive downsampling.")

        st.subheader("Summary statistics")
        st.dataframe(data_processor.summary_table(last["summary"]), use_container_width=True)
        st.json(last["summary"])

        st.subheader("Per-process summary statistics")
        st.dataframe(
            data_processor.process_summary_table(last.get("process_summary", {})),
            use_container_width=True,
        )

# ---------------------------------------------------------------------------
# Tab: Compare VMs
# ---------------------------------------------------------------------------

with tab_compare:
    st.subheader("Compare two or more hosts")
    compare_hosts = st.multiselect(
        "Hosts to compare",
        options=metrics_generator.DEMO_HOSTNAMES,
        default=metrics_generator.DEMO_HOSTNAMES[:2],
    )
    compare_window = st.selectbox("Comparison window", options=WINDOW_OPTIONS, index=WINDOW_OPTIONS.index("24h"), key="compare_window")

    if st.button("Run Comparison", disabled=len(compare_hosts) < 2):
        with st.spinner("Comparing hosts..."):
            result, cache_hit, summaries, anomalies_by_host, process_summaries_by_host, process_anomalies_by_host = (
                run_compare_analysis(compare_hosts, compare_window)
            )
        st.session_state["compare_result"] = {
            "hostnames": compare_hosts, "window": compare_window,
            "result": result, "summaries": summaries,
            "anomalies_by_host": anomalies_by_host, "cache_hit": cache_hit,
            "process_summaries_by_host": process_summaries_by_host,
            "process_anomalies_by_host": process_anomalies_by_host,
        }

    if len(compare_hosts) < 2:
        st.caption("Select at least two hosts to enable comparison.")

    compare_last = st.session_state.get("compare_result")
    if compare_last is not None:
        result = compare_last["result"]
        st.caption("Cache hit" if compare_last["cache_hit"] else "Freshly computed")
        st.subheader("Comparative Summary")
        st.write(result.get("summary", ""))

        st.subheader("Diagnostics")
        for key, text in result.get("diagnostics", {}).items():
            st.markdown(f"**{key.capitalize()}:** {text}")

        st.subheader("Issues")
        for issue in result.get("issues", []):
            st.markdown(f"- {issue}")

        st.subheader("Recommendations")
        for rec in result.get("recommendations", []):
            st.markdown(f"- {rec}")

        st.divider()
        st.subheader("Process-level comparison")
        st.caption(
            "Same process across hosts, sorted by the biggest spread between "
            "them -- this is the view that turns 'this host looks unhealthy' "
            "into 'specifically this process is the reason', before hopping "
            "to application-level debugging."
        )
        process_compare_df = data_processor.compare_process_summaries(
            compare_last.get("process_summaries_by_host", {})
        )
        if not process_compare_df.empty:
            st.dataframe(process_compare_df, use_container_width=True)
        else:
            st.info("No per-process data available for the compared hosts.")

        pdf_bytes = report_generator.generate_comparison_report(
            hostnames=compare_last["hostnames"], window=compare_last["window"],
            summaries=compare_last["summaries"], analysis=result,
            process_summaries_by_host=compare_last.get("process_summaries_by_host"),
        )
        st.download_button(
            "Download comparison PDF", data=pdf_bytes,
            file_name=f"cortex-vm-analyzer_comparison_{compare_last['window']}.pdf",
            mime="application/pdf",
        )

# ---------------------------------------------------------------------------
# Tab: History
# ---------------------------------------------------------------------------

with tab_history:
    st.subheader("Past analyses")
    filter_host = st.text_input("Filter by hostname (substring match)", value="")
    records = history_db.list_analyses(hostname=filter_host or None, limit=100)

    if not records:
        st.info("No history yet -- run an analysis to populate this list.")
    else:
        table_rows = [
            {
                "id": r["id"], "hostname": r["hostname"], "window": r["window"],
                "type": r["run_type"], "created_at": r["created_at"],
                "summary": (r["summary_text"] or "")[:120],
            }
            for r in records
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

        with st.expander("View full record"):
            selected_id = st.number_input("Record id", min_value=0, step=1, value=0)
            if selected_id:
                record = history_db.get_analysis(int(selected_id))
                if record:
                    st.json(record["result"])
                else:
                    st.warning("No record with that id.")

        if st.button("Clear History"):
            removed = history_db.clear_history()
            st.success(f"Cleared {removed} history record(s).")
