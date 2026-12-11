"""
Data governance & PII Guard module for Task 112.4.
Provides:
  1. Regex-based detection & masking of staff personal data (PAN, Aadhaar,
     phone numbers, emails, DOBs, salaries, residential addresses).
  2. Quantitative PII exposure comparison between Option A (full context),
     Option D (expanded RAG), and Routed + PII-scrubbed architectures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.pricing_engine import PricingConfig


PII_PATTERNS: Dict[str, re.Pattern[str]] = {
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "AADHAAR": re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
    "PHONE": re.compile(r"\+91[-\s]?\d{10}\b"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "DOB": re.compile(r"\bDOB:\s*\d{2}-\d{2}-\d{4}\b", re.IGNORECASE),
    "SALARY": re.compile(r"Gross Salary:\s*Rs\.\s*[\d,]+/month", re.IGNORECASE),
    "ADDRESS": re.compile(r"Residential Address:\s*(?!\s*\[REDACTED_)[^.\n]+\.?", re.IGNORECASE),
    "MEDICAL": re.compile(r"Medical Leave Note:\s*(?!\s*\[REDACTED_)[^.\n]+\.?", re.IGNORECASE),
}


@dataclass(frozen=True)
class PIIScanResult:
    redacted_text: str
    counts_by_type: Dict[str, int]
    total_entities_detected: int


def detect_and_redact_pii(text: str) -> PIIScanResult:
    """Detect and mask sensitive staff personal details before external LLM API calls."""
    counts: Dict[str, int] = {}
    masked = text
    for label, pattern in PII_PATTERNS.items():
        matches = pattern.findall(masked)
        if matches:
            counts[label] = len(matches)
            if label == "DOB":
                masked = pattern.sub("DOB: [REDACTED_DOB]", masked)
            elif label == "SALARY":
                masked = pattern.sub("Gross Salary: [REDACTED_SALARY]", masked)
            elif label == "ADDRESS":
                masked = pattern.sub("Residential Address: [REDACTED_ADDRESS].", masked)
            elif label == "MEDICAL":
                masked = pattern.sub("Medical Leave Note: [REDACTED_MEDICAL].", masked)
            else:
                masked = pattern.sub(f"[REDACTED_{label}]", masked)
    return PIIScanResult(
        redacted_text=masked,
        counts_by_type=counts,
        total_entities_detected=sum(counts.values()),
    )


@dataclass(frozen=True)
class GovernanceComparison:
    option_name: str
    tokens_per_query: float
    share_of_corpus_pct: float
    monthly_tokens_sent: float
    staff_annexure_exposed_every_query: bool
    pii_reduction_vs_option_a_pct: float
    rbac_enforceable_pre_api: bool


def compare_data_exposure(cfg: PricingConfig | None = None) -> List[GovernanceComparison]:
    """
    Quantify how much document & staff annexure data is transmitted to the
    external LLM API per query and per month across architectures.
    """
    cfg = cfg or PricingConfig()
    routed_avg_tokens = (
        cfg.synthesis_share * cfg.doc_tokens
        + (1.0 - cfg.synthesis_share) * cfg.rag_d_tokens
    )
    rows: List[Tuple[str, float, bool, bool]] = [
        ("Option A (Full Document)", float(cfg.doc_tokens), True, False),
        ("Option B (Full Document Cached)", float(cfg.doc_tokens), True, False),
        ("Option C (RAG Top-8 Chunks)", float(cfg.rag_c_tokens), False, True),
        ("Option D (RAG Expanded Sections)", float(cfg.rag_d_tokens), False, True),
        ("Routed (10% B + 90% D)", routed_avg_tokens, False, True),
        ("Routed + PII Redaction & RBAC", routed_avg_tokens, False, True),
    ]

    comparisons: List[GovernanceComparison] = []
    for name, tok_q, full_exposed, rbac in rows:
        share = (tok_q / cfg.doc_tokens) * 100.0
        reduction = (1.0 - (tok_q / cfg.doc_tokens)) * 100.0
        comparisons.append(
            GovernanceComparison(
                option_name=name,
                tokens_per_query=round(tok_q, 1),
                share_of_corpus_pct=round(share, 2),
                monthly_tokens_sent=round(tok_q * cfg.monthly_questions, 1),
                staff_annexure_exposed_every_query=full_exposed,
                pii_reduction_vs_option_a_pct=round(reduction, 2),
                rbac_enforceable_pre_api=rbac,
            )
        )
    return comparisons
