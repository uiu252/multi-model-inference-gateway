"""Compare the gateway's two forced tiers and its routing policy."""

import argparse
import asyncio
import json
import math
from pathlib import Path
from time import perf_counter

import httpx
from pydantic import BaseModel, Field, ValidationError

PROMPTS = (
    "Name a primary color.",
    "What is the capital of Japan?",
    "Give one example of a fruit.",
    "What is 12 plus 15?",
    "Explain why continuous batching improves inference throughput.",
    "Compare horizontal and vertical scaling for an inference service.",
    "Design an API that routes requests to models with different latency targets.",
    "How does the KV cache save work during text generation?",
)
MODES = {"always-small": "small", "always-medium": "medium", "routed": None}
CONCURRENCIES = (1, 8, 32)
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"


class Completion(BaseModel):
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    completion_tokens: int = Field(ge=0)
    estimated_cost_usd: float = Field(ge=0, allow_inf_nan=False)


def percentile(samples: list[float], fraction: float) -> float:
    """Return the nearest-rank percentile."""
    ordered = sorted(samples)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


async def generate(client: httpx.AsyncClient, prompt: str, tier: str | None) -> Completion:
    response = await client.post(
        "generate",
        json={"prompt": prompt, "max_tokens": 128, "temperature": 0, "force_model": tier},
    )
    response.raise_for_status()
    return Completion.model_validate_json(response.content)


async def run_scenario(
    client: httpx.AsyncClient, mode: str, concurrency: int, count: int
) -> dict:
    """Keep up to concurrency requests in flight until the workload is exhausted."""
    pending = iter(PROMPTS[index % len(PROMPTS)] for index in range(count))
    tier = MODES[mode]

    async def worker() -> list[Completion]:
        return [await generate(client, prompt, tier) for prompt in pending]

    start = perf_counter()
    async with asyncio.TaskGroup() as group:
        workers = [group.create_task(worker()) for _ in range(concurrency)]
    elapsed = perf_counter() - start
    completions = [completion for task in workers for completion in task.result()]
    latencies = [completion.latency_ms for completion in completions]

    return {
        "mode": mode,
        "concurrency": concurrency,
        "requests": count,
        "elapsed_seconds": elapsed,
        "tokens_per_second": sum(c.completion_tokens for c in completions) / elapsed,
        "requests_per_second": count / elapsed,
        "p50_latency_ms": percentile(latencies, 0.50),
        "p95_latency_ms": percentile(latencies, 0.95),
        "estimated_cost_per_1k_usd": 1000 * sum(c.estimated_cost_usd for c in completions) / count,
    }


async def benchmark(args: argparse.Namespace) -> dict:
    """Check the gateway, then execute every mode and concurrency in sequence."""
    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/") + "/", timeout=args.timeout) as client:
        health = await client.get("health")
        health.raise_for_status()
        mock = health.json().get("mock")
        if mock is not args.mock:
            raise ValueError("Gateway mode does not match the run. Use --mock for a mock gateway.")

        rows = []
        for mode, tier in MODES.items():
            for prompt in PROMPTS:
                await generate(client, prompt, tier)
            for concurrency in CONCURRENCIES:
                print(f"{mode}, concurrency {concurrency}, {args.requests} requests", flush=True)
                try:
                    rows.append(await run_scenario(client, mode, concurrency, args.requests))
                except* (httpx.HTTPError, ValidationError) as errors:
                    raise RuntimeError(f"{mode} at concurrency {concurrency}: {errors.exceptions[0]}") from None

    return {
        "base_url": args.base_url,
        "mock": args.mock,
        "prompts": list(PROMPTS),
        "max_tokens": 128,
        "temperature": 0,
        "warmup_requests_per_mode": len(PROMPTS),
        "results": rows,
    }


def write_results(report: dict, directory: Path) -> None:
    """Write JSON and a Markdown table after every scenario succeeds."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    heading = "# Mock benchmark smoke test" if report["mock"] else "# Live benchmark run"
    lines = [
        heading,
        "",
        "| Mode | Concurrency | Requests | Tokens/s | Requests/s | P50 (ms) | P95 (ms) | Est. USD / 1k requests |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["results"]:
        lines.append(
            "| {mode} | {concurrency} | {requests} | {tokens_per_second:.2f} | "
            "{requests_per_second:.2f} | {p50_latency_ms:.3f} | {p95_latency_ms:.3f} | "
            "{estimated_cost_per_1k_usd:.6f} |".format(**row)
        )
    (directory / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Parse arguments and run the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8080")
    parser.add_argument("--requests", type=int, default=128, help="Measured requests per scenario")
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds")
    parser.add_argument("--mock", action="store_true", help="Require a mock gateway and a separate output directory")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.requests < max(CONCURRENCIES) or args.requests % len(PROMPTS):
        parser.error(f"--requests must be at least 32 and a multiple of {len(PROMPTS)}")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    directory = (args.output_dir or DEFAULT_RESULTS).resolve()
    if args.mock and (directory == DEFAULT_RESULTS or directory.is_relative_to(DEFAULT_RESULTS)):
        parser.error("--mock requires --output-dir outside benchmarks/results")

    try:
        write_results(asyncio.run(benchmark(args)), directory)
    except (httpx.HTTPError, ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")
    print(f"Results written to {directory}")


if __name__ == "__main__":
    main()
