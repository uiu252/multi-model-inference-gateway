"""Route generation requests to one of two vLLM completion servers."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, ValidationError

from src.router import score_complexity

logger = logging.getLogger(__name__)
Tier = Literal["small", "medium"]
MODELS = {
    "small": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "medium": "microsoft/phi-2",
}

registry = CollectorRegistry()
requests = Counter("generation_requests", "Generation attempts", ["model", "outcome"], registry=registry)
latency = Histogram(
    "generation_latency_seconds", "Successful generation latency", ["model"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
    registry=registry,
)
tokens = Counter("generation_completion_tokens", "Generated tokens", ["model"], registry=registry)
cost = Counter("generation_estimated_cost_usd", "Estimated generation cost", ["model"], registry=registry)


class Settings(BaseModel):
    small_url: str = "http://localhost:8000"
    medium_url: str = "http://localhost:8001"
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False)
    health_timeout: float = Field(default=2, gt=0, allow_inf_nan=False)
    hourly_cost: float = Field(default=0, ge=0, allow_inf_nan=False)
    mock: bool = False


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    force_model: Tier | None = None


class Choice(BaseModel):
    text: str


class Usage(BaseModel):
    completion_tokens: int = Field(ge=0)


class Completion(BaseModel):
    choices: list[Choice] = Field(min_length=1)
    usage: Usage


class GenerateResponse(BaseModel):
    response: str
    model_used: Tier
    score: int
    reasons: list[str]
    latency_ms: float
    completion_tokens: int
    estimated_cost_usd: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings(
        small_url=os.getenv("SMALL_BACKEND_URL", "http://localhost:8000"),
        medium_url=os.getenv("MEDIUM_BACKEND_URL", "http://localhost:8001"),
        timeout=os.getenv("BACKEND_TIMEOUT_SECONDS", "60"),
        health_timeout=os.getenv("HEALTH_TIMEOUT_SECONDS", "2"),
        hourly_cost=os.getenv("GPU_HOURLY_COST_USD", "0"),
        mock=os.getenv("MOCK_BACKENDS", "false"),
    )
    app.state.settings = settings
    app.state.urls = {"small": settings.small_url.rstrip("/"), "medium": settings.medium_url.rstrip("/")}
    async with httpx.AsyncClient(timeout=settings.timeout) as client:
        app.state.client = client
        yield


app = FastAPI(title="Multi-model inference gateway", lifespan=lifespan)


@app.post("/generate")
async def generate(body: GenerateRequest, request: Request) -> GenerateResponse:
    routing = score_complexity(body.prompt)
    tier = body.force_model or routing["model"]
    settings = request.app.state.settings
    start = perf_counter()

    try:
        if settings.mock:
            words = f"Mock completion from {tier}.".split()[:body.max_tokens]
            answer, token_count = " ".join(words), len(words)
        else:
            upstream = await request.app.state.client.post(
                f"{request.app.state.urls[tier]}/v1/completions",
                json={
                    "model": MODELS[tier],
                    "prompt": body.prompt,
                    "max_tokens": body.max_tokens,
                    "temperature": body.temperature,
                },
            )
            upstream.raise_for_status()
            completion = Completion.model_validate_json(upstream.content)
            answer = completion.choices[0].text
            token_count = completion.usage.completion_tokens
    except httpx.TimeoutException:
        requests.labels(tier, "timeout").inc()
        logger.warning("Completion timed out for tier %s", tier)
        raise HTTPException(504, "Model backend timed out") from None
    except (httpx.HTTPError, ValidationError) as exc:
        requests.labels(tier, "backend_error").inc()
        logger.warning("Completion failed for tier %s (%s)", tier, type(exc).__name__)
        raise HTTPException(502, "Model backend failed") from None

    elapsed = perf_counter() - start
    estimate = 0.0 if settings.mock else elapsed * settings.hourly_cost / 3600
    requests.labels(tier, "success").inc()
    latency.labels(tier).observe(elapsed)
    tokens.labels(tier).inc(token_count)
    cost.labels(tier).inc(estimate)
    return GenerateResponse(
        response=answer, model_used=tier, score=routing["score"], reasons=routing["reasons"],
        latency_ms=elapsed * 1000, completion_tokens=token_count, estimated_cost_usd=estimate,
    )


@app.get("/health")
async def health(request: Request, response: Response) -> dict:
    state = request.app.state

    async def check(url: str) -> bool:
        try:
            async with asyncio.timeout(state.settings.health_timeout):
                result = await state.client.get(f"{url}/health")
                return result.is_success
        except (httpx.RequestError, TimeoutError):
            return False

    if state.settings.mock:
        backends = dict.fromkeys(MODELS, True)
    else:
        backends = dict(zip(state.urls, await asyncio.gather(*(check(url) for url in state.urls.values()))))
    healthy = all(backends.values())
    response.status_code = 200 if healthy else 503
    return {"status": "ok" if healthy else "degraded", "mock": state.settings.mock, "backends": backends}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST})
