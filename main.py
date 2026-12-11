"""
CLI runner for Case Study 92: Aryabhatta Engineering College Accreditation Cell.
Computes all cost/accuracy/latency metrics, runs the RAG + Router + PII Guard
benchmark simulation, generates charts, and exports CSV/JSON deliverables.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from tabulate import tabulate

from src.pii_guard import compare_data_exposure
from src.pricing_engine import PricingConfig, compute_all_options
from src.rag_pipeline import AccreditationAssistant
from src.sample_ssr import get_benchmark_questions
from src.visualizations import generate_all_charts


def main() -> None:
    cfg = PricingConfig()
    options = compute_all_options(cfg)
    exposure = compare_data_exposure(cfg)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Print and export Cost & Performance Table (Task 112.1 & 112.3)
    table_rows = []
    for key in ["A", "B", "C", "D", "Routed_Proactive", "Routed_Lazy", "Routed_Batched", "Routed_ProRata"]:
        m = options[key]
        table_rows.append(
            [
                m.option_id,
                f"{int(m.input_tokens_per_q):,}",
                f"Rs. {m.marginal_cost_per_q:.4f}",
                f"Rs. {m.cache_write_cost_monthly:,.2f}",
                f"Rs. {m.effective_cost_per_q:.4f}",
                f"Rs. {m.monthly_cost:,.2f}",
                f"{m.accuracy_pct:.2f}%",
                f"{m.median_latency_s:.1f} s",
            ]
        )

    headers = [
        "Option / Design",
        "Input Tokens/Q",
        "Marginal Cost/Q",
        "Monthly Cache Writes",
        "Effective Cost/Q",
        "Monthly Cost",
        "Accuracy",
        "Median Latency",
    ]
    print("\n=== ARYABHATTA ENGINEERING COLLEGE ACCREDITATION CELL — COST & PERFORMANCE ===")
    print(tabulate(table_rows, headers=headers, tablefmt="github"))

    csv_path = reports_dir / "cost_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(table_rows)

    # 2. Data Governance Table (Task 112.4)
    gov_rows = [
        [
            r.option_name,
            f"{r.tokens_per_query:,.0f}",
            f"{r.share_of_corpus_pct:.2f}%",
            f"{r.monthly_tokens_sent / 1_000_000:.2f} M",
            f"{r.pii_reduction_vs_option_a_pct:.2f}%",
            "Yes (Every Query)" if r.staff_annexure_exposed_every_query else "No",
            "Yes" if r.rbac_enforceable_pre_api else "No",
        ]
        for r in exposure
    ]
    gov_headers = [
        "Architecture",
        "Tokens/Q",
        "% of Full SSR",
        "Monthly Tokens",
        "Reduction vs A",
        "Full Staff Annexure Exposed?",
        "Pre-API RBAC?",
    ]
    print("\n=== TASK 112.4 — DATA GOVERNANCE & PII EXPOSURE ===")
    print(tabulate(gov_rows, headers=gov_headers, tablefmt="github"))

    # 3. Run local RAG + Router + PII Guard simulation on benchmark questions
    assistant = AccreditationAssistant()
    questions = get_benchmark_questions()
    sim_logs = []
    print("\n=== LIVE ROUTER, RAG SECTION-EXPANSION & PII GUARD BENCHMARK ===")
    for bq in questions:
        res_a = assistant.simulate_query(bq.query, mode="A", role="faculty", redact_pii=False)
        res_routed = assistant.simulate_query(bq.query, mode="Routed", role="faculty", redact_pii=True)
        matched = res_routed.route.predicted_kind == bq.kind
        sim_logs.append(
            {
                "id": bq.question_id,
                "query": bq.query,
                "true_kind": bq.kind,
                "predicted_kind": res_routed.route.predicted_kind,
                "router_correct": matched,
                "target_option": res_routed.route.target_option,
                "sections_used": [s.section_id for s in res_routed.expanded_sections],
                "option_a_pii_exposed": res_a.pii_entities_sent_to_api,
                "routed_pii_exposed": res_routed.pii_entities_sent_to_api,
                "routed_cost_rs": res_routed.estimated_cost_rs,
            }
        )
        print(
            f"[{bq.question_id}] true={bq.kind:<9} pred={res_routed.route.predicted_kind:<9} "
            f"target={res_routed.route.target_option:<32} "
            f"PII(A->Routed): {res_a.pii_entities_sent_to_api} -> {res_routed.pii_entities_sent_to_api}"
        )

    # 4. Generate charts
    chart_paths = generate_all_charts(reports_dir / "charts", cfg)
    print("\nGenerated charts:")
    for cp in chart_paths:
        print(f" - {cp}")

    # 5. Export JSON summary
    json_path = reports_dir / "results.json"
    payload = {
        "config": asdict(cfg),
        "options": {k: v.to_dict() for k, v in options.items()},
        "governance": [asdict(r) for r in exposure],
        "benchmark_simulation": sim_logs,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON summary to {json_path} and CSV table to {csv_path}\n")


if __name__ == "__main__":
    main()
