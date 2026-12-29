# Multi-model inference gateway


FastAPI serves as the gateway for two separate vLLM model servers. The
gateway scores prompts using length, keywords, and question count. A score
of 30 or more selects Phi-2. Lower scores select TinyLlama. A caller can
force either tier for controlled comparisons.

```mermaid
flowchart LR
    Client --> Gateway["FastAPI gateway"]
    Gateway --> Small["vLLM · TinyLlama"]
    Gateway --> Medium["vLLM · Phi-2"]
    Small --> GPU["Shared NVIDIA T4"]
    Medium --> GPU
    GPU --> DCGM["DCGM Exporter"]
    Prometheus -. scrapes .-> Gateway
    Prometheus -. scrapes .-> Small
    Prometheus -. scrapes .-> Medium
    Prometheus -. scrapes .-> DCGM
    Grafana --> Prometheus
```

See the [EC2 deployment guide](EC2.md) for the first live T4 run.

Run the gateway locally from this directory with Python 3.11 and PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pytest -q
$env:MOCK_BACKENDS = "true"
.\.venv\Scripts\python -m uvicorn src.main:app --port 8080
```

Open [the interactive API docs](http://localhost:8080/docs) and try `POST /generate`
with `{"prompt":"Explain continuous batching"}`. Add `"force_model":"small"`
to override the tier while keeping the computed score and reasons.

The gateway defaults to real backends on ports 8000 and 8001. Configure it
through the environment variables listed in `.env.example`. Real backends
must serve the model IDs in `src/main.py`. The health endpoint checks both
backends and returns HTTP 503 if either is unavailable. Mock health reports
simulated availability.

Estimated cost uses elapsed gateway generation time multiplied by the hourly
GPU rate divided by 3600. Concurrent requests can overlap on the shared GPU,
so summing these estimates can overstate billed cost. Mock requests report zero
cost and approximate their token count using whitespace-separated words.

## Run with Docker Compose

From this directory, with Docker Desktop running in Linux container mode on
Windows, start the mock gateway:

```powershell
docker compose -f docker-compose.mock.yml up --build --wait
Invoke-RestMethod http://localhost:8080/health
Invoke-RestMethod -Method Post -Uri http://localhost:8080/generate -ContentType application/json -Body '{"prompt":"Explain continuous batching"}'
docker compose -f docker-compose.mock.yml down
```

On a Linux host with an NVIDIA GPU, Docker Compose, and NVIDIA Container
Toolkit configured, start both models and the gateway:

```bash
docker compose up --build --wait
curl -fsS http://localhost:8080/health
```

The first GPU startup downloads both models into a shared Hugging Face cache
volume. Phi-2 starts first so the two engines profile GPU memory sequentially.
The gateway starts once both model health checks pass. The backend ports are
internal to Compose. The gateway binds to localhost; stop the mock stack before
starting the GPU stack on the same machine, or set a different GATEWAY_PORT.

The GPU stack defaults to vLLM v0.8.5.post1 with the V0 engine and eager execution.
TinyLlama and Phi-2 use float16 and a 2,048-token context limit. Their starting
GPU memory budgets are 35% and 45% respectively, giving Phi-2 more room for its
larger weights. These budgets need validation on the target T4. Copy
.env.example to .env to customize the gateway port, memory fractions, and GPU
hourly rate. Compose supplies the gateway's mode and backend URLs directly.

## Run the benchmark

Start the GPU stack and set GPU_HOURLY_COST_USD for the gateway before the run.
With the benchmark dependencies installed, run:

```bash
python scripts/benchmark.py --base-url http://localhost:8080
```

The script tests always-small, always-medium, and routed at concurrency 1, 8,
and 32. Each scenario gets the same four simple and four complex prompts,
repeated to reach 128 requests by default. Each mode gets one unmeasured pass
over the eight prompts first. Generation uses temperature zero and a
128-token cap. Set --requests to a multiple of 8 of at least 32 to change the
sample size.

Tokens/s and requests/s use the measured scenario wall time. P50 and P95
use the gateway's latency_ms and the nearest-rank method. Estimated cost per
1,000 requests is the mean gateway estimate times 1,000. It depends on the
configured hourly rate and can overcount overlapping GPU time. JSON and
Markdown are written to benchmarks/results after every scenario succeeds.

For a Windows smoke test, start the mock Compose stack and run this from
the project directory:

```powershell
.\.venv\Scripts\python scripts/benchmark.py --mock --output-dir ../work/benchmark-mock
```

Mock reports go to a separate directory and are labeled as smoke-test results.
The checked-in real result files are blank until a live run.

## Monitor the stack

Set GRAFANA_ADMIN_PASSWORD in your local .env before starting monitoring.
Grafana uses it for the admin account on first startup. On a GPU host, add
the monitoring Compose file and enable its profile:

```bash
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml --profile monitoring up --build --wait
```

On Windows, start just the mock gateway and the two monitoring services:

```powershell
docker compose -f docker-compose.mock.yml -f docker-compose.monitoring.yml up --build --wait router prometheus grafana
Invoke-RestMethod -Method Post -Uri http://localhost:8080/generate -ContentType application/json -Body '{"prompt":"Explain batching"}'
```

Open [Grafana](http://localhost:3000/d/inference-monitoring) and sign in as
admin. The dashboard is provisioned from
monitoring/grafana/dashboards/inference.json. In mock mode, gateway panels
show simulated traffic, estimated cost is zero, and GPU and vLLM panels have
no data. Send traffic for both tiers across multiple scrapes to populate the
rate-based panels. [Prometheus targets](http://localhost:9090/targets) shows
which endpoints are responding.

Prometheus scrapes the gateway, both vLLM /metrics endpoints, and DCGM
Exporter every five seconds. Grafana queries those time series. Gateway P95
comes from histogram buckets and cost per request divides the rate of
accumulated cost estimates by the successful request rate. DCGM reports
utilization for the shared GPU. KV-cache usage and prefix cache hit rate come
from each backend. Prefix caching is enabled on both backends. The pinned
vLLM V0 release exposes the legacy hit-rate gauge when started with
--show-hidden-metrics-for-version 0.7. Keep that metric in mind when changing
the image tag. [vLLM metrics source](https://github.com/vllm-project/vllm/blob/v0.8.5.post1/vllm/engine/metrics.py)

To stop the Windows mock monitoring stack:

```powershell
docker compose -f docker-compose.mock.yml -f docker-compose.monitoring.yml --profile monitoring down
```

## Benchmark results

On one rented RTX 3090 (24 GB), both vLLM servers ran concurrently under
Docker Compose. Across 1,152 measured requests in nine scenarios, automatic
routing reached 824 generated tokens/sec, 10.25 requests/sec, and 4.32 s
P95 gateway latency at concurrency 32. This is a performance comparison on
the benchmark's fixed prompt mix. Model output quality was not scored.
The [Markdown report](benchmarks/results/rtx3090/results.md) and
[JSON report](benchmarks/results/rtx3090/results.json) contain all nine rows.
The gateway cost estimate used the listed $0.397/hour GPU rate.

The [T4 benchmark table](benchmarks/results/results.md) is blank until a
live run. The Windows mock run verified the benchmark workflow.

## Limitations and future work

- Routing is a heuristic. A trained classifier could use labeled prompts and
  model-quality measurements to learn when the larger model helps.
- Both backends share one GPU. Larger models would need different memory
  budgets, quantization, or more GPU capacity.
- Compose runs on one host. Kubernetes autoscaling could add replicas as
  demand grows.
