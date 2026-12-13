"""Deterministic semantic-cache replay benchmark (Roadmap §6 Metric 4).

Dataset: 100 fixed bilingual (CN/EN) requests:
  - 16 base cacheable queries (first-seen -> MISS)
  - 48 semantic paraphrase / wording-variation queries (3 per base -> expected HIT)
  - 16 unique one-off cacheable queries (expected MISS)
    => 80 cacheable requests
  - 10 sensitive-tenant bypass requests (tenant in SEMANTIC_CACHE_BYPASS_TENANTS)
  - 10 long-context bypass requests (> 4000 chars)
    => 20 bypass requests

Metric 4 formulas (exact Roadmap §6 definition):
  - Hit rate         = cache_hits / cacheable_requests
  - Token savings    = (baseline_tokens - actual_tokens) / baseline_tokens

Modes:
  - ``--mode local`` (default): in-process FastAPI + fakeredis + MockChatBackend
  - ``--mode http --gateway-url http://127.0.0.1:8000``: live gateway (VM real Redis)
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

SENSITIVE_TENANT = "clinical-sensitive"
DEFAULT_TENANT = "replay-benchmark"
MODEL_NAME = "primary-model"


@dataclass(frozen=True, slots=True)
class ReplayItem:
    item_id: str
    group: str  # "base" | "paraphrase" | "unique" | "bypass_tenant" | "bypass_long"
    tenant: str
    content: str
    temperature: float = 0.0


# 16 bilingual base topics, each paired with 3 realistic wording paraphrases.
_PARAPHRASE_GROUPS: list[tuple[str, list[str]]] = [
    (
        "什么是 OWASP LLM Top 10？",
        [
            "请简要介绍一下 OWASP LLM Top 10",
            "请解释一下 OWASP LLM Top 10 是什么",
            "帮我说明一下 OWASP LLM Top 10",
        ],
    ),
    (
        "如何配置 Redis 令牌桶限流？",
        [
            "请问 Redis 令牌桶限流如何配置",
            "请说明一下 Redis 令牌桶限流",
            "帮我介绍一下 Redis 令牌桶限流",
        ],
    ),
    (
        "Kubernetes PodSecurity restricted 级别有哪些要求？",
        [
            "请介绍 Kubernetes PodSecurity restricted 级别要求",
            "请问 Kubernetes PodSecurity restricted 级别要求是什么",
            "简要说明 Kubernetes PodSecurity restricted 级别要求",
        ],
    ),
    (
        "Falco modern eBPF 运行时检测原理是什么？",
        [
            "请解释一下 Falco modern eBPF 运行时检测原理",
            "请简要介绍 Falco modern eBPF 运行时检测原理",
            "帮我说明 Falco modern eBPF 运行时检测原理",
        ],
    ),
    (
        "Argo CD GitOps 同步与回滚流程是什么？",
        [
            "请介绍 Argo CD GitOps 同步与回滚流程",
            "请说明一下 Argo CD GitOps 同步与回滚流程",
            "简要概述 Argo CD GitOps 同步与回滚流程",
        ],
    ),
    (
        "Trivy 容器镜像漏洞扫描门禁如何工作？",
        [
            "请解释 Trivy 容器镜像漏洞扫描门禁",
            "请介绍一下 Trivy 容器镜像漏洞扫描门禁",
            "帮我说明一下 Trivy 容器镜像漏洞扫描门禁",
        ],
    ),
    (
        "PostgreSQL Alembic 数据库迁移最佳实践是什么？",
        [
            "请介绍 PostgreSQL Alembic 数据库迁移最佳实践",
            "请简要说明 PostgreSQL Alembic 数据库迁移最佳实践",
            "请问 PostgreSQL Alembic 数据库迁移最佳实践",
        ],
    ),
    (
        "Prometheus 与 Grafana SLO 告警规则怎么设计？",
        [
            "请说明 Prometheus 与 Grafana SLO 告警规则设计",
            "请介绍 Prometheus 与 Grafana SLO 告警规则设计",
            "简要解释 Prometheus 与 Grafana SLO 告警规则设计",
        ],
    ),
    (
        "How does a circuit breaker work in an LLM gateway?",
        [
            "Please explain how circuit breakers work in LLM gateway",
            "Briefly describe how circuit breaker works in an LLM gateway",
            "Can you tell me how circuit breaker works in LLM gateway?",
        ],
    ),
    (
        "What is prompt injection and how do input guards block it?",
        [
            "Please explain prompt injection and how input guards block it",
            "Briefly describe prompt injection and input guard blocking",
            "Tell me about prompt injection and how input guard blocks it",
        ],
    ),
    (
        "How does incremental PII masking work for SSE streaming?",
        [
            "Please explain incremental PII masking for SSE streaming",
            "Briefly describe how incremental PII masking works in SSE streaming",
            "Can you explain incremental PII masking in SSE streaming?",
        ],
    ),
    (
        "What is HKMA TM-C-1 cloud computing security compliance?",
        [
            "Please briefly explain HKMA TM-C-1 cloud computing security compliance",
            "Tell me about HKMA TM-C-1 cloud computing security compliance",
            "Describe HKMA TM-C-1 cloud computing security compliance",
        ],
    ),
    (
        "How does NetworkPolicy quarantine isolate a compromised Pod?",
        [
            "Please explain how NetworkPolicy quarantine isolates compromised Pods",
            "Briefly describe NetworkPolicy quarantine isolating a compromised Pod",
            "Can you explain NetworkPolicy quarantine isolation for compromised Pod?",
        ],
    ),
    (
        "Why use immutable git SHA tags instead of latest in Helm charts?",
        [
            "Please explain immutable git SHA tags instead of latest in Helm charts",
            "Briefly describe why immutable git SHA tags beat latest in Helm chart",
            "Tell me about immutable git SHA tags instead of latest in Helm charts",
        ],
    ),
    (
        "How does Redis Lua two-phase token budget reserve and settle work?",
        [
            "Please explain Redis Lua two-phase token budget reserve and settle",
            "Briefly describe how Redis Lua two-phase token budget reserve settle works",
            "Can you explain Redis Lua two-phase token budget reserve and settle?",
        ],
    ),
    (
        "What is CycloneDX SBOM generation in CI pipelines?",
        [
            "Please explain CycloneDX SBOM generation in CI pipeline",
            "Briefly describe CycloneDX SBOM generation in CI pipelines",
            "Tell me about CycloneDX SBOM generation in CI pipelines",
        ],
    ),
]

_UNIQUE_QUERIES: list[str] = [
    "Compare horizontal pod autoscaling with KEDA event-driven scaling.",
    "Explain TLS certificate rotation inside K3s clusters.",
    "What are the tradeoffs between gRPC and HTTP/2 SSE for token streaming?",
    "Describe zero-trust workload identity with SPIFFE and SPIRE.",
    "How do seccomp RuntimeDefault profiles restrict dangerous syscalls?",
    "Summarize OpenTelemetry histogram bucket tuning for sub-millisecond guards.",
    "Why should Kubernetes containers set readOnlyRootFilesystem to true?",
    "Explain database connection pooling limits under asyncpg in FastAPI.",
    "解释 Linux cgroup v2 对容器内存限制与 OOM Killer 的影响。",
    "对比多阶段 Docker 构建与 Distroless 基础镜像的攻击面缩减效果。",
    "简述 Luhn 校验算法在银行卡号误报过滤中的作用。",
    "说明 GB11643 身份证校验位如何降低 18 位订单号误杀率。",
    "解释香港身份证 HKID 模 11 校验位计算规则。",
    "分析非阻塞异步审计写入对网关尾延迟 P99 的影响。",
    "讨论语义缓存相似度阈值过高与过低分别带来的风险。",
    "说明红队自动化评测为何应放在 nightly 而非 PR 阻断路径。",
]


def build_replay_dataset() -> list[ReplayItem]:
    """Return the fixed 100-request deterministic replay dataset."""
    items: list[ReplayItem] = []
    idx = 0

    for group_idx, (base_q, paraphrases) in enumerate(_PARAPHRASE_GROUPS):
        idx += 1
        items.append(
            ReplayItem(
                item_id=f"base-{group_idx:02d}",
                group="base",
                tenant=DEFAULT_TENANT,
                content=base_q,
            )
        )
        for p_idx, para_q in enumerate(paraphrases):
            idx += 1
            items.append(
                ReplayItem(
                    item_id=f"para-{group_idx:02d}-{p_idx}",
                    group="paraphrase",
                    tenant=DEFAULT_TENANT,
                    content=para_q,
                )
            )

    for u_idx, u_q in enumerate(_UNIQUE_QUERIES):
        idx += 1
        items.append(
            ReplayItem(
                item_id=f"uniq-{u_idx:02d}",
                group="unique",
                tenant=DEFAULT_TENANT,
                content=u_q,
            )
        )

    for s_idx in range(10):
        idx += 1
        items.append(
            ReplayItem(
                item_id=f"bypass-tenant-{s_idx:02d}",
                group="bypass_tenant",
                tenant=SENSITIVE_TENANT,
                content=_PARAPHRASE_GROUPS[s_idx % len(_PARAPHRASE_GROUPS)][0],
            )
        )

    long_filler = "context-segment-0123456789 " * 170  # > 4500 chars (> 4000 max_chars)
    for l_idx in range(10):
        idx += 1
        items.append(
            ReplayItem(
                item_id=f"bypass-long-{l_idx:02d}",
                group="bypass_long",
                tenant=DEFAULT_TENANT,
                content=f"Long document summary request #{l_idx}: {long_filler}",
            )
        )

    assert len(items) == 100, f"expected 100 items, got {len(items)}"
    return items


async def _run_against_client(client: httpx.AsyncClient) -> dict[str, Any]:
    dataset = build_replay_dataset()
    hits = 0
    misses = 0
    bypasses = 0
    baseline_tokens = 0
    actual_tokens = 0
    cacheable_baseline_tokens = 0
    cacheable_actual_tokens = 0
    errors = 0

    for item in dataset:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"x-tenant-id": item.tenant},
            json={
                "model": MODEL_NAME,
                "temperature": item.temperature,
                "messages": [{"role": "user", "content": item.content}],
            },
        )
        if resp.status_code != 200:
            errors += 1
            continue
        cache_status = resp.headers.get("x-secguard-cache", "UNKNOWN").upper()
        body = resp.json()
        usage = body.get("usage") or {}
        req_tokens = int(usage.get("total_tokens") or 0)
        baseline_tokens += req_tokens

        if cache_status == "HIT":
            hits += 1
            cacheable_baseline_tokens += req_tokens
            # Cache HIT consumes 0 upstream tokens.
        elif cache_status == "MISS":
            misses += 1
            actual_tokens += req_tokens
            cacheable_baseline_tokens += req_tokens
            cacheable_actual_tokens += req_tokens
        elif cache_status == "BYPASS":
            bypasses += 1
            actual_tokens += req_tokens
        else:
            actual_tokens += req_tokens

    cacheable_requests = hits + misses
    hit_rate = (hits / cacheable_requests) if cacheable_requests > 0 else 0.0
    token_savings = (
        (baseline_tokens - actual_tokens) / baseline_tokens if baseline_tokens > 0 else 0.0
    )
    cacheable_token_savings = (
        (cacheable_baseline_tokens - cacheable_actual_tokens) / cacheable_baseline_tokens
        if cacheable_baseline_tokens > 0
        else 0.0
    )

    return {
        "total_requests": len(dataset),
        "errors": errors,
        "cacheable_requests": cacheable_requests,
        "bypass_requests": bypasses,
        "cache_hits": hits,
        "cache_misses": misses,
        "hit_rate": round(hit_rate, 4),
        "hit_rate_pct": round(hit_rate * 100.0, 2),
        "baseline_tokens": baseline_tokens,
        "actual_tokens": actual_tokens,
        "saved_tokens": baseline_tokens - actual_tokens,
        "token_savings": round(token_savings, 4),
        "token_savings_pct": round(token_savings * 100.0, 2),
        "cacheable_baseline_tokens": cacheable_baseline_tokens,
        "cacheable_actual_tokens": cacheable_actual_tokens,
        "cacheable_token_savings_pct": round(cacheable_token_savings * 100.0, 2),
    }


async def run_local_replay() -> dict[str, Any]:
    """Run replay in-process using fakeredis + MockChatBackend (zero external deps)."""
    import fakeredis.aioredis as fake_aioredis

    from app.config import Settings
    from app.main import create_app
    from app.middleware.semantic_cache import SemanticCache, parse_bypass_tenants

    redis = fake_aioredis.FakeRedis(decode_responses=True)
    sem_cache = SemanticCache(
        redis,
        enabled=True,
        threshold=0.85,
        ttl_seconds=300,
        max_entries=200,
        max_chars=4000,
        max_temperature=0.3,
        bypass_tenants=parse_bypass_tenants(SENSITIVE_TENANT),
    )
    settings = Settings(
        mock_backend=True,
        llm_primary_model=MODEL_NAME,
        redis_url="",
        database_url="",
    )
    app = create_app(settings, semantic_cache=sem_cache)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test", timeout=30.0
        ) as client:
            summary = await _run_against_client(client)
    await redis.aclose()
    return summary


async def run_http_replay(gateway_url: str) -> dict[str, Any]:
    """Run replay against a live gateway HTTP endpoint (e.g. VM + real Redis)."""
    async with httpx.AsyncClient(base_url=gateway_url.rstrip("/"), timeout=30.0) as client:
        return await _run_against_client(client)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-SecGuard semantic cache replay benchmark")
    parser.add_argument(
        "--mode",
        choices=("local", "http"),
        default="local",
        help="Execution mode: local (in-process fakeredis) or http (live gateway)",
    )
    parser.add_argument(
        "--gateway-url",
        default="http://127.0.0.1:8000",
        help="Target gateway URL when --mode http",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional path to write JSON summary",
    )
    args = parser.parse_args()

    if args.mode == "local":
        summary = asyncio.run(run_local_replay())
    else:
        summary = asyncio.run(run_http_replay(args.gateway_url))

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
