"""
Local RAG Retriever (Option C vs Option D section expansion) and
Query Router (Synthesis -> Option B, Lookup -> Option D) with RBAC + PII Guard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.pii_guard import PIIScanResult, detect_and_redact_pii
from src.pricing_engine import PricingConfig, _token_cost
from src.sample_ssr import SSRSection, build_synthetic_ssr


QueryKind = Literal["synthesis", "lookup"]
UserRole = Literal["faculty", "accreditation_admin"]


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    section_id: str
    section_title: str
    contains_pii: bool
    access_level: str
    text: str


@dataclass(frozen=True)
class RouteDecision:
    query: str
    predicted_kind: QueryKind
    target_option: str
    confidence: float
    matched_signals: List[str]


@dataclass(frozen=True)
class SimulationResult:
    route: RouteDecision
    executed_option: str
    role: UserRole
    retrieved_chunks: List[ChunkRecord]
    expanded_sections: List[SSRSection]
    context_sent_to_api: str
    pii_scan_before_redaction: PIIScanResult
    pii_entities_sent_to_api: int
    estimated_input_tokens: int
    estimated_cost_rs: float
    expected_latency_s: float
    expected_accuracy_pct: float


SYNTHESIS_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("global_quantifier", re.compile(r"\b(all|every|entire|whole|overall|across)\b", re.I)),
    ("gap_audit", re.compile(r"\b(lack|missing|gaps?|incomplete|pending|audit|weak)\b", re.I)),
    ("multi_criteria", re.compile(r"\b(which criteria|criteria|summarize|summary|compare|consistency)\b", re.I)),
    ("report_wide", re.compile(r"\b(report|ssr|self[- ]study|readiness|annexures?)\b", re.I)),
]


def classify_query(query: str) -> RouteDecision:
    """
    Lightweight deterministic + linguistic router distinguishing whole-report
    synthesis questions from localized lookup questions.
    """
    matched: List[str] = []
    score = 0.0
    for label, pattern in SYNTHESIS_PATTERNS:
        if pattern.search(query):
            matched.append(label)
            score += 1.0

    # Synthesis typically combines global/multi-criteria signals (>= 2 patterns)
    # or explicitly asks "which criteria" / "summarize all"
    is_synthesis = score >= 2.0 or bool(
        re.search(r"\b(which criteria|across the (entire )?report|summarize all)\b", query, re.I)
    )

    if is_synthesis:
        confidence = min(0.98, 0.65 + 0.10 * score)
        return RouteDecision(
            query=query,
            predicted_kind="synthesis",
            target_option="Option B (Cached Full Context)",
            confidence=round(confidence, 2),
            matched_signals=matched,
        )

    confidence = 0.92 if score == 0 else 0.78
    return RouteDecision(
        query=query,
        predicted_kind="lookup",
        target_option="Option D (RAG Expanded Sections)",
        confidence=round(confidence, 2),
        matched_signals=matched or ["localized_fact_query"],
    )


class AccreditationAssistant:
    """End-to-end local simulation of Options A, B, C, D, and the Routed Architecture."""

    def __init__(self, sections: List[SSRSection] | None = None) -> None:
        self.sections: List[SSRSection] = sections or build_synthetic_ssr()
        self.section_map: Dict[str, SSRSection] = {s.section_id: s for s in self.sections}
        self.chunks: List[ChunkRecord] = []
        for sec in self.sections:
            for idx, chunk_text in enumerate(sec.chunks, start=1):
                self.chunks.append(
                    ChunkRecord(
                        chunk_id=f"{sec.section_id}_C{idx}",
                        section_id=sec.section_id,
                        section_title=sec.title,
                        contains_pii=sec.contains_pii,
                        access_level=sec.access_level,
                        text=chunk_text,
                    )
                )
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.chunk_matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def retrieve_option_c(
        self, query: str, top_k: int = 3, role: UserRole = "faculty", enforce_rbac: bool = True
    ) -> List[ChunkRecord]:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.chunk_matrix).ravel()
        ranked_indices = np.argsort(sims)[::-1]

        results: List[ChunkRecord] = []
        for idx in ranked_indices:
            rec = self.chunks[int(idx)]
            if enforce_rbac and role == "faculty" and rec.access_level != "public_faculty":
                continue
            results.append(rec)
            if len(results) >= top_k:
                break
        return results

    def expand_to_sections(self, chunks: List[ChunkRecord]) -> List[SSRSection]:
        seen = set()
        expanded: List[SSRSection] = []
        for ch in chunks:
            if ch.section_id not in seen:
                seen.add(ch.section_id)
                expanded.append(self.section_map[ch.section_id])
        return expanded

    def simulate_query(
        self,
        query: str,
        mode: Literal["A", "B", "C", "D", "Routed"] = "Routed",
        role: UserRole = "faculty",
        redact_pii: bool = True,
        enforce_rbac: bool = True,
        top_k: int = 2,
        cfg: PricingConfig | None = None,
    ) -> SimulationResult:
        cfg = cfg or PricingConfig()
        route = classify_query(query)

        effective_mode = mode
        if mode == "Routed":
            effective_mode = "B" if route.predicted_kind == "synthesis" else "D"

        executed_labels = {
            "A": "Option A (Full Context, No Cache)",
            "B": "Option B (Cached Full Context)",
            "C": "Option C (RAG Top-8 Chunks)",
            "D": "Option D (RAG Expanded Sections)",
        }
        executed_option = executed_labels[effective_mode]

        if effective_mode in ("A", "B"):
            selected_sections = [
                s
                for s in self.sections
                if not (enforce_rbac and role == "faculty" and s.access_level != "public_faculty" and mode == "Routed")
            ]
            # Note: under raw Option A/B without RAG/RBAC, the entire document (including PII) is sent
            if mode in ("A", "B"):
                selected_sections = list(self.sections)
            retrieved_chunks = [
                c for c in self.chunks if c.section_id in {s.section_id for s in selected_sections}
            ]
            raw_context = "\n\n".join(s.full_text for s in selected_sections)
            est_tokens = cfg.doc_tokens
            if effective_mode == "A":
                est_cost = _token_cost(cfg.doc_tokens, cfg.input_price_per_m) + _token_cost(
                    cfg.output_tokens_per_q, cfg.output_price_per_m
                )
                exp_lat = cfg.latency_a_s
            else:
                # Marginal cached query cost (cache write amortized separately)
                est_cost = _token_cost(cfg.doc_tokens, cfg.cached_input_price_per_m) + _token_cost(
                    cfg.output_tokens_per_q, cfg.output_price_per_m
                )
                exp_lat = cfg.latency_b_s
            exp_acc = (
                cfg.synth_acc_full_context * 100.0
                if route.predicted_kind == "synthesis"
                else cfg.lookup_acc_full_context * 100.0
            )
        elif effective_mode == "C":
            retrieved_chunks = self.retrieve_option_c(
                query, top_k=top_k, role=role, enforce_rbac=enforce_rbac
            )
            selected_sections = self.expand_to_sections(retrieved_chunks)
            raw_context = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in retrieved_chunks)
            est_tokens = cfg.rag_c_tokens
            est_cost = _token_cost(cfg.rag_c_tokens, cfg.input_price_per_m) + _token_cost(
                cfg.output_tokens_per_q, cfg.output_price_per_m
            )
            exp_lat = cfg.latency_c_s
            exp_acc = 83.0
        else:  # Option D
            retrieved_chunks = self.retrieve_option_c(
                query, top_k=top_k, role=role, enforce_rbac=enforce_rbac
            )
            selected_sections = self.expand_to_sections(retrieved_chunks)
            raw_context = "\n\n".join(s.full_text for s in selected_sections)
            est_tokens = cfg.rag_d_tokens
            est_cost = _token_cost(cfg.rag_d_tokens, cfg.input_price_per_m) + _token_cost(
                cfg.output_tokens_per_q, cfg.output_price_per_m
            )
            exp_lat = cfg.latency_d_s
            exp_acc = (
                cfg.synth_acc_rag_d * 100.0
                if route.predicted_kind == "synthesis"
                else cfg.lookup_acc_rag_d * 100.0
            )

        pre_scan = detect_and_redact_pii(raw_context)
        final_context = pre_scan.redacted_text if redact_pii else raw_context
        post_scan = detect_and_redact_pii(final_context)

        return SimulationResult(
            route=route,
            executed_option=executed_option,
            role=role,
            retrieved_chunks=retrieved_chunks,
            expanded_sections=selected_sections,
            context_sent_to_api=final_context,
            pii_scan_before_redaction=pre_scan,
            pii_entities_sent_to_api=post_scan.total_entities_detected,
            estimated_input_tokens=est_tokens,
            estimated_cost_rs=round(est_cost, 4),
            expected_latency_s=exp_lat,
            expected_accuracy_pct=round(exp_acc, 2),
        )
