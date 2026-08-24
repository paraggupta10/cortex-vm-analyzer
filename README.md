# Cortex VM Analyzer

An AI-augmented observability demo: synthetic virtual-machine metrics are
generated in-process, run through a rule-based anomaly detector, and then
narrated by an LLM (with a fully offline, deterministic rule-based
fallback) inside an interactive Streamlit dashboard.

This is a personal portfolio project. **No real infrastructure is ever
queried** -- every metric, every hostname, and every "incident" is
synthetically generated so the app can be cloned and demoed by anyone with
zero setup.

![AI Analysis tab](screenshots/ai-analysis.png)
![Metrics Overview tab](screenshots/metrics-overview.png)
![Compare VMs tab](screenshots/compare-vms.png)

## Why I built this

The idea comes from a real operational pattern I've dealt with running
large fleets of servers (think hundreds of machines behind a piece of
email infrastructure): every so often a handful of hosts start behaving
abnormally -- more failures, more latency -- without an obvious single
cause. One of the more useful diagnostic moves in that situation is
comparing the suspect host's infra-level metrics (CPU, memory, disk,
network) against a healthy peer running the same workload, to see whether
the difference already shows up at the infrastructure level before
chasing it through application logs process by process. That's why
**Compare VMs** is a first-class tab here rather than an afterthought --
the goal was never just "analyze one VM," it was "is this host actually
different from its healthy peers, and if so, where."

Beyond that specific motivation, I wanted a small, self-contained project
to demonstrate a pattern I find genuinely useful in real observability
work: pairing a deterministic, explainable rule engine with an LLM
narrative layer, so the system stays useful and legible even when the AI
call is unavailable, rate-limited, or just wrong. Most "AI observability"
demos either fake the AI entirely or completely fall over without an API
key. This one is built so the AI is a strict enhancement on top of a
system that already works without it.

## How this works (AI-fallback design)

Every analysis in this app is produced by the same two-stage pipeline:

1. **Rule-based ground truth.** `anomaly_detector.py` scans the synthetic
   metrics with static thresholds (CPU > 75% sustained, memory > 85%,
   disk > 80%, disk I/O > 60%, network > 800 Mbps) plus a simple
   rolling-average spike test. This step never touches the network and
   never fails.
2. **Narrative layer.** `ai_analyzer.py` takes the rule-engine output and
   either (a) asks the OpenAI API to turn it into a structured narrative
   (summary, per-subsystem diagnostics, issues, recommendations -- as
   strict JSON), or (b) if no API key is configured, the API call fails,
   or the response can't be parsed as valid JSON, falls back to a
   deterministic narrative generator that builds the same JSON shape
   directly from the rule-engine's findings.

The UI never knows or cares which path produced the narrative -- it just
renders the JSON shape and shows a small "source: AI-generated /
rule-based fallback" badge. No exception from the AI layer is ever allowed
to propagate to the Streamlit UI.

## Architecture

```
                 +----------------------+
                 |  metrics_generator   |   synthetic CPU / memory / disk /
                 |  (sine waves + noise |   disk I/O / network time-series,
                 |  + seeded anomalies) |   seeded deterministically by host
                 +----------+-----------+
                            |
                            v
                 +----------------------+
                 |   data_processor     |   summary stats (min/max/avg/p95)
                 |  (summarize +        |   + adaptive downsampling for
                 |   downsample)        |   large windows
                 +----------+-----------+
                            |
                            v
                 +----------------------+
                 |   anomaly_detector    |  pure rule-based thresholds +
                 |   (no AI, no network) |  rolling-average spike detection
                 +----------+-----------+
                            |
                            v
                 +----------------------+
                 |     ai_analyzer       |  OpenAI narrative ------+
                 |                       |                        |
                 |  (falls back to a     |  <-- on missing key,   |
                 |   deterministic       |      call failure, or  |
                 |   rule-based          |      bad JSON          |
                 |   narrative)          |                        |
                 +----------+-----------+                        |
                            |<------------------------------------+
                            v
                 +----------------------+
                 |     app.py            |  Streamlit dashboard:
                 |  (Streamlit UI)       |  AI Analysis / Metrics Overview /
                 |                       |  Raw Data / Compare VMs / History
                 +----+------------+----+
                      |            |
                      v            v
          +--------------+   +----------------+
          | cache_manager |   |  history_db    |   .cache/ (10 min TTL)
          | (disk cache)  |   |  (SQLite)      |   .data/analyzer_history.db
          +--------------+   +----------------+
                      |
                      v
            +--------------------+
            |  report_generator   |   downloadable PDF (ReportLab +
            |  (PDF export)       |   Matplotlib charts)
            +--------------------+
```

## Features

- **Synthetic metrics** for CPU, memory, per-mountpoint disk usage, disk
  I/O utilization, and per-interface network throughput, with smooth
  daily sine-wave baselines plus gaussian noise.
- **Reproducible anomalies**: a CPU spike, a memory-leak ramp, a
  disk-fill trend, or a network-saturation burst, deterministically
  seeded per hostname (or generated randomly on demand).
- **Rule-based anomaly detection** that works completely standalone,
  independent of any AI call.
- **AI narrative with graceful fallback** -- works with or without an
  OpenAI API key.
- **VM comparison** across two or more hosts.
- **Disk-based caching** (10-minute TTL) and a **SQLite history** of past
  runs.
- **PDF report export** for single-VM and comparative analyses.
- **Zero external dependencies to demo** -- everything runs in-process.

## Getting started

### Option 1: local Python

```bash
git clone <this-repo>
cd cortex-vm-analyzer
pip install -r requirements.txt
cp .env.example .env   # optional -- add your OpenAI key here, or leave as-is
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

### Option 2: Docker Compose

```bash
cp .env.example .env   # optional
docker compose up --build
```

Then open http://localhost:8501 in your browser.

### Option 3: Bare-metal (systemd)

For a more "production ops" style deployment on a plain Linux VM (no
containers), a systemd unit and install helper are included under
`deploy/`:

```bash
sudo ./deploy/install.sh
```

This creates a dedicated unprivileged `app` user, installs the app to
`/opt/cortex-vm-analyzer` with its own virtualenv, and registers it as a
systemd service (`systemctl status cortex-vm-analyzer`) so it survives
reboots and restarts on failure. See `deploy/cortex-vm-analyzer.service`
for the unit definition -- adjust `User`/`WorkingDirectory`/paths to match
your target host.

### Using AI analysis (optional)

By default, with no `OPENAI_API_KEY` set, the app runs entirely offline
using the rule-based fallback narrative -- it will work correctly and
show a "rule-based fallback" badge. To enable AI-generated narratives,
put a real key in your `.env`:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

## Project layout

| File                  | Purpose                                                            |
|-----------------------|---------------------------------------------------------------------|
| `metrics_generator.py`| Synthetic VM metrics time-series generator                        |
| `data_processor.py`   | Summary statistics + adaptive downsampling                        |
| `anomaly_detector.py` | Pure rule-based anomaly detection (thresholds + spikes)           |
| `ai_analyzer.py`      | OpenAI narrative generation with deterministic rule-based fallback|
| `cache_manager.py`    | Disk-based JSON cache with TTL                                    |
| `history_db.py`       | SQLite-backed history of past analyses                            |
| `report_generator.py` | PDF report generation (ReportLab + Matplotlib)                    |
| `app.py`              | Streamlit dashboard tying everything together                     |
| `deploy/cortex-vm-analyzer.service` | systemd unit for a bare-metal deployment                    |
| `deploy/install.sh`   | Install helper for the systemd deployment path                    |

## Disclaimer

This project is a clean-room, from-scratch implementation built purely as
a personal portfolio piece to demonstrate an architectural pattern. It
does not connect to, represent, or reproduce any employer's internal
systems, code, or infrastructure. All data is synthetic and generated
in-process.
