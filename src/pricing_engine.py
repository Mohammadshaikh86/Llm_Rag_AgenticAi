"""
Cost, latency, accuracy, and routing calculation engine for Case Study 92:
Aryabhatta Engineering College Accreditation Cell.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Literal


CacheStrategy = Literal[
    "proactive_hourly",
    "lazy_poisson",
    "first_query_writes",
    "batched_window",
    "pro_rata",
]


@dataclass(frozen=True)
class PricingConfig:
    """Token pricing and workload parameters from the problem statement."""

    doc_tokens: int = 650_000
    input_price_per_m: float = 25.0          # Rs. 25 per 1M tokens
    cached_input_price_per_m: float = 2.5    # Rs. 2.5 per 1M tokens
    output_price_per_m: float = 100.0        # Rs. 100 per 1M tokens
    output_tokens_per_q: int = 400
    monthly_questions: int = 1_500
    working_hours_per_month: int = 120
    synthesis_share: float = 0.10            # 10% synthesis, 90% lookup

    # Empirical Table 112.1 metrics
    rag_c_tokens: int = 4_000
    rag_d_tokens: int = 9_000

    # Empirical Table 112.2 accuracy counts
    synth_total: int = 15
    synth_opt_a_correct: int = 9
    synth_opt_d_correct: int = 5
    lookup_total: int = 85
    lookup_opt_a_correct: int = 69
    lookup_opt_d_correct: int = 82

    # Empirical median latencies (seconds)
    latency_a_s: float = 48.0
    latency_b_s: float = 14.0
    latency_c_s: float = 3.0
    latency_d_s: float = 4.0

    @property
    def synth_acc_full_context(self) -> float:
        return self.synth_opt_a_correct / self.synth_total  # 9/15 = 0.60

    @property
    def lookup_acc_full_context(self) -> float:
        return self.lookup_opt_a_correct / self.lookup_total  # 69/85

    @property
    def synth_acc_rag_d(self) -> float:
        return self.synth_opt_d_correct / self.synth_total  # 5/15

    @property
    def lookup_acc_rag_d(self) -> float:
        return self.lookup_opt_d_correct / self.lookup_total  # 82/85


@dataclass(frozen=True)
class OptionMetrics:
    """Evaluated cost, accuracy, latency, and exposure metrics for an option."""

    option_id: str
    name: str
    input_tokens_per_q: float
    input_cost_per_q: float
    output_cost_per_q: float
    marginal_cost_per_q: float
    cache_write_cost_monthly: float
    effective_cost_per_q: float
    monthly_cost: float
    accuracy_pct: float
    median_latency_s: float
    monthly_input_tokens: float

    def to_dict(self) -> Dict[str, float | str]:
        return asdict(self)


def _token_cost(tokens: float, price_per_million: float) -> float:
    return (tokens / 1_000_000.0) * price_per_million


def compute_option_a(cfg: PricingConfig) -> OptionMetrics:
    inp = _token_cost(cfg.doc_tokens, cfg.input_price_per_m)
    out = _token_cost(cfg.output_tokens_per_q, cfg.output_price_per_m)
    per_q = inp + out
    monthly = per_q * cfg.monthly_questions
    acc = (cfg.synth_opt_a_correct + cfg.lookup_opt_a_correct) / (
        cfg.synth_total + cfg.lookup_total
    )
    return OptionMetrics(
        option_id="A",
        name="Option A: Full Document (No Cache)",
        input_tokens_per_q=cfg.doc_tokens,
        input_cost_per_q=round(inp, 6),
        output_cost_per_q=round(out, 6),
        marginal_cost_per_q=round(per_q, 6),
        cache_write_cost_monthly=0.0,
        effective_cost_per_q=round(per_q, 6),
        monthly_cost=round(monthly, 2),
        accuracy_pct=round(acc * 100.0, 2),
        median_latency_s=cfg.latency_a_s,
        monthly_input_tokens=cfg.doc_tokens * cfg.monthly_questions,
    )


def compute_option_b(
    cfg: PricingConfig, first_query_writes_cache: bool = False
) -> OptionMetrics:
    """
    Compute Option B (full document with prompt caching).

    By default (`first_query_writes_cache=False`), follows the literal problem
    statement: the full document is written to the cache once per working hour
    (120 writes/month at full input price) and all 1,500 questions pay the
    cached input price plus output cost.

    If `first_query_writes_cache=True`, the first question in each working hour
    serves as the cache write (120 full-input queries + 1,380 cached queries).
    """
    cached_inp = _token_cost(cfg.doc_tokens, cfg.cached_input_price_per_m)
    full_inp = _token_cost(cfg.doc_tokens, cfg.input_price_per_m)
    out = _token_cost(cfg.output_tokens_per_q, cfg.output_price_per_m)

    writes = min(cfg.working_hours_per_month, cfg.monthly_questions) if first_query_writes_cache else cfg.working_hours_per_month
    cache_write_total = writes * full_inp

    if first_query_writes_cache:
        cached_queries = max(0, cfg.monthly_questions - writes)
        monthly = cache_write_total + (cached_queries * cached_inp) + (cfg.monthly_questions * out)
    else:
        monthly = cache_write_total + cfg.monthly_questions * (cached_inp + out)

    marginal = cached_inp + out
    effective = monthly / cfg.monthly_questions if cfg.monthly_questions else 0.0
    acc = (cfg.synth_opt_a_correct + cfg.lookup_opt_a_correct) / (
        cfg.synth_total + cfg.lookup_total
    )
    return OptionMetrics(
        option_id="B",
        name="Option B: Full Document (Prompt Cached)",
        input_tokens_per_q=cfg.doc_tokens,
        input_cost_per_q=round(cached_inp, 6),
        output_cost_per_q=round(out, 6),
        marginal_cost_per_q=round(marginal, 6),
        cache_write_cost_monthly=round(cache_write_total, 2),
        effective_cost_per_q=round(effective, 6),
        monthly_cost=round(monthly, 2),
        accuracy_pct=round(acc * 100.0, 2),
        median_latency_s=cfg.latency_b_s,
        monthly_input_tokens=cfg.doc_tokens * cfg.monthly_questions,
    )


def compute_option_c(cfg: PricingConfig) -> OptionMetrics:
    inp = _token_cost(cfg.rag_c_tokens, cfg.input_price_per_m)
    out = _token_cost(cfg.output_tokens_per_q, cfg.output_price_per_m)
    per_q = inp + out
    monthly = per_q * cfg.monthly_questions
    return OptionMetrics(
        option_id="C",
        name="Option C: RAG (Top 8 Chunks)",
        input_tokens_per_q=cfg.rag_c_tokens,
        input_cost_per_q=round(inp, 6),
        output_cost_per_q=round(out, 6),
        marginal_cost_per_q=round(per_q, 6),
        cache_write_cost_monthly=0.0,
        effective_cost_per_q=round(per_q, 6),
        monthly_cost=round(monthly, 2),
        accuracy_pct=83.0,
        median_latency_s=cfg.latency_c_s,
        monthly_input_tokens=cfg.rag_c_tokens * cfg.monthly_questions,
    )


def compute_option_d(cfg: PricingConfig) -> OptionMetrics:
    inp = _token_cost(cfg.rag_d_tokens, cfg.input_price_per_m)
    out = _token_cost(cfg.output_tokens_per_q, cfg.output_price_per_m)
    per_q = inp + out
    monthly = per_q * cfg.monthly_questions
    acc = (cfg.synth_opt_d_correct + cfg.lookup_opt_d_correct) / (
        cfg.synth_total + cfg.lookup_total
    )
    return OptionMetrics(
        option_id="D",
        name="Option D: RAG (Top 8 Expanded Sections)",
        input_tokens_per_q=cfg.rag_d_tokens,
        input_cost_per_q=round(inp, 6),
        output_cost_per_q=round(out, 6),
        marginal_cost_per_q=round(per_q, 6),
        cache_write_cost_monthly=0.0,
        effective_cost_per_q=round(per_q, 6),
        monthly_cost=round(monthly, 2),
        accuracy_pct=round(acc * 100.0, 2),
        median_latency_s=cfg.latency_d_s,
        monthly_input_tokens=cfg.rag_d_tokens * cfg.monthly_questions,
    )


def compute_routed_design(
    cfg: PricingConfig,
    cache_strategy: CacheStrategy = "proactive_hourly",
    router_accuracy: float = 1.0,
    batched_hours_per_month: int = 15,
) -> OptionMetrics:
    """
    Compute accuracy, cost, and latency for the Routed Design:
      - Synthesis traffic (default 10%) -> Option B
      - Lookup traffic (default 90%) -> Option D

    Supports multiple cache-write interpretations for Option B's 10% slice:
      - proactive_hourly: cache warmed once per working hour (120 writes/mo)
      - lazy_poisson: expected active hours via Poisson E[active] = H*(1 - exp(-N_s/H))
      - first_query_writes: same Poisson active hours, first query writes without extra read
      - batched_window: synthesis queries reviewed in `batched_hours_per_month` 1-hr windows
      - pro_rata: linear 10% of Option B monthly cost + 90% of Option D monthly cost
    """
    n_synth = cfg.monthly_questions * cfg.synthesis_share
    n_lookup = cfg.monthly_questions * (1.0 - cfg.synthesis_share)

    # Accuracy modeling (with optional imperfect router sensitivity)
    p_s = cfg.synthesis_share
    p_l = 1.0 - p_s
    r = router_accuracy

    acc_s_given_b = cfg.synth_acc_full_context
    acc_s_given_d = cfg.synth_acc_rag_d
    acc_l_given_d = cfg.lookup_acc_rag_d
    acc_l_given_b = cfg.lookup_acc_full_context

    overall_acc = (
        p_s * (r * acc_s_given_b + (1.0 - r) * acc_s_given_d)
        + p_l * (r * acc_l_given_d + (1.0 - r) * acc_l_given_b)
    )

    # Option D cost for lookup slice
    opt_d = compute_option_d(cfg)
    lookup_cost = n_lookup * opt_d.marginal_cost_per_q

    # Option B cost for synthesis slice
    full_inp = _token_cost(cfg.doc_tokens, cfg.input_price_per_m)
    cached_inp = _token_cost(cfg.doc_tokens, cfg.cached_input_price_per_m)
    out = _token_cost(cfg.output_tokens_per_q, cfg.output_price_per_m)

    if cache_strategy == "proactive_hourly":
        cache_writes = float(cfg.working_hours_per_month)
        cache_write_cost = cache_writes * full_inp
        synth_cost = cache_write_cost + n_synth * (cached_inp + out)
    elif cache_strategy == "lazy_poisson":
        h = max(1, cfg.working_hours_per_month)
        expected_active_hours = h * (1.0 - math.exp(-n_synth / h)) if n_synth > 0 else 0.0
        cache_write_cost = expected_active_hours * full_inp
        synth_cost = cache_write_cost + n_synth * (cached_inp + out)
    elif cache_strategy == "first_query_writes":
        h = max(1, cfg.working_hours_per_month)
        expected_active_hours = h * (1.0 - math.exp(-n_synth / h)) if n_synth > 0 else 0.0
        cache_write_cost = expected_active_hours * full_inp
        cached_reads = max(0.0, n_synth - expected_active_hours)
        synth_cost = cache_write_cost + (cached_reads * cached_inp) + (n_synth * out)
    elif cache_strategy == "batched_window":
        cache_writes = float(min(batched_hours_per_month, math.ceil(n_synth))) if n_synth > 0 else 0.0
        cache_write_cost = cache_writes * full_inp
        synth_cost = cache_write_cost + n_synth * (cached_inp + out)
    elif cache_strategy == "pro_rata":
        opt_b = compute_option_b(cfg)
        cache_write_cost = cfg.synthesis_share * opt_b.cache_write_cost_monthly
        synth_cost = cfg.synthesis_share * opt_b.monthly_cost
    else:
        raise ValueError(f"Unknown cache_strategy: {cache_strategy}")

    total_monthly = synth_cost + lookup_cost
    effective_per_q = total_monthly / cfg.monthly_questions if cfg.monthly_questions else 0.0
    avg_input_tokens = p_s * cfg.doc_tokens + p_l * cfg.rag_d_tokens
    monthly_tokens = n_synth * cfg.doc_tokens + n_lookup * cfg.rag_d_tokens

    # Weighted average latency for display; median is Option D (4 s) when lookup > 50%
    weighted_latency = p_s * cfg.latency_b_s + p_l * cfg.latency_d_s
    median_lat = cfg.latency_d_s if p_l >= 0.5 else cfg.latency_b_s

    return OptionMetrics(
        option_id=f"Routed ({cache_strategy})",
        name=f"Routed Design (10% B + 90% D, {cache_strategy})",
        input_tokens_per_q=round(avg_input_tokens, 2),
        input_cost_per_q=round(
            (p_s * cached_inp + p_l * _token_cost(cfg.rag_d_tokens, cfg.input_price_per_m)),
            6,
        ),
        output_cost_per_q=round(out, 6),
        marginal_cost_per_q=round(
            p_s * (cached_inp + out) + p_l * opt_d.marginal_cost_per_q, 6
        ),
        cache_write_cost_monthly=round(cache_write_cost, 2),
        effective_cost_per_q=round(effective_per_q, 6),
        monthly_cost=round(total_monthly, 2),
        accuracy_pct=round(overall_acc * 100.0, 2),
        median_latency_s=median_lat if weighted_latency else median_lat,
        monthly_input_tokens=round(monthly_tokens, 2),
    )


def compute_all_options(cfg: PricingConfig | None = None) -> Dict[str, OptionMetrics]:
    cfg = cfg or PricingConfig()
    return {
        "A": compute_option_a(cfg),
        "B": compute_option_b(cfg, first_query_writes_cache=False),
        "C": compute_option_c(cfg),
        "D": compute_option_d(cfg),
        "Routed_Proactive": compute_routed_design(cfg, cache_strategy="proactive_hourly"),
        "Routed_Lazy": compute_routed_design(cfg, cache_strategy="lazy_poisson"),
        "Routed_Batched": compute_routed_design(cfg, cache_strategy="batched_window"),
        "Routed_ProRata": compute_routed_design(cfg, cache_strategy="pro_rata"),
    }
