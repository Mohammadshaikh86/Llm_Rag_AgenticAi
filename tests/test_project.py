"""Unit tests verifying all Task 112.1–112.4 calculations, RAG expansion, routing, and PII Guard."""

from __future__ import annotations

import unittest

from src.pii_guard import compare_data_exposure, detect_and_redact_pii
from src.pricing_engine import (
    PricingConfig,
    compute_option_a,
    compute_option_b,
    compute_option_c,
    compute_option_d,
    compute_routed_design,
)
from src.rag_pipeline import AccreditationAssistant, classify_query
from src.sample_ssr import get_benchmark_questions


class TestPricingAndRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = PricingConfig()

    def test_task_112_1a_options_a_c_d(self) -> None:
        a = compute_option_a(self.cfg)
        c = compute_option_c(self.cfg)
        d = compute_option_d(self.cfg)

        self.assertAlmostEqual(a.effective_cost_per_q, 16.29, places=4)
        self.assertAlmostEqual(a.monthly_cost, 24435.00, places=2)
        self.assertAlmostEqual(a.accuracy_pct, 78.00, places=2)

        self.assertAlmostEqual(c.effective_cost_per_q, 0.14, places=4)
        self.assertAlmostEqual(c.monthly_cost, 210.00, places=2)
        self.assertAlmostEqual(c.accuracy_pct, 83.00, places=2)

        self.assertAlmostEqual(d.effective_cost_per_q, 0.265, places=4)
        self.assertAlmostEqual(d.monthly_cost, 397.50, places=2)
        self.assertAlmostEqual(d.accuracy_pct, 87.00, places=2)

    def test_task_112_1b_option_b(self) -> None:
        b = compute_option_b(self.cfg, first_query_writes_cache=False)
        self.assertAlmostEqual(b.marginal_cost_per_q, 1.665, places=4)
        self.assertAlmostEqual(b.cache_write_cost_monthly, 1950.00, places=2)
        self.assertAlmostEqual(b.monthly_cost, 4447.50, places=2)
        self.assertAlmostEqual(b.effective_cost_per_q, 2.965, places=4)

        b_alt = compute_option_b(self.cfg, first_query_writes_cache=True)
        self.assertAlmostEqual(b_alt.monthly_cost, 4252.50, places=2)

    def test_task_112_3_routed_design(self) -> None:
        routed_proactive = compute_routed_design(self.cfg, cache_strategy="proactive_hourly")
        # 0.10 * (9/15) + 0.90 * (82/85) = 92.8235...%
        self.assertAlmostEqual(routed_proactive.accuracy_pct, 92.82, places=2)
        # 120 * 16.25 + 150 * 1.665 + 1350 * 0.265 = 1950 + 249.75 + 357.75 = 2557.50
        self.assertAlmostEqual(routed_proactive.monthly_cost, 2557.50, places=2)

        routed_batched = compute_routed_design(
            self.cfg, cache_strategy="batched_window", batched_hours_per_month=15
        )
        self.assertAlmostEqual(routed_batched.monthly_cost, 851.25, places=2)

        routed_prorata = compute_routed_design(self.cfg, cache_strategy="pro_rata")
        self.assertAlmostEqual(routed_prorata.monthly_cost, 802.50, places=2)


class TestRAGRouterAndPIIGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.assistant = AccreditationAssistant()

    def test_router_accuracy_on_benchmark_questions(self) -> None:
        for bq in get_benchmark_questions():
            decision = classify_query(bq.query)
            self.assertEqual(
                decision.predicted_kind,
                bq.kind,
                f"Misclassified {bq.question_id}: {bq.query}",
            )

    def test_option_d_expands_chunks_to_full_section(self) -> None:
        q = "What is the B.Tech CSE annual intake capacity?"
        res_c = self.assistant.simulate_query(q, mode="C", top_k=1)
        res_d = self.assistant.simulate_query(q, mode="D", top_k=1)
        self.assertGreater(len(res_d.context_sent_to_api), len(res_c.context_sent_to_api))
        self.assertIn("180", res_d.context_sent_to_api)

    def test_pii_redaction_and_rbac(self) -> None:
        q = "Which criteria across the entire report lack complete evidence?"
        res_a_raw = self.assistant.simulate_query(q, mode="A", role="faculty", redact_pii=False)
        res_routed_safe = self.assistant.simulate_query(
            q, mode="Routed", role="faculty", redact_pii=True, enforce_rbac=True
        )
        self.assertGreater(res_a_raw.pii_entities_sent_to_api, 0)
        self.assertEqual(res_routed_safe.pii_entities_sent_to_api, 0)

        sample = "PAN: ABCDE1234F, Aadhaar: 4321-8765-9012, Phone: +91-9820112233, Email: a@b.edu.in"
        scan = detect_and_redact_pii(sample)
        self.assertEqual(scan.total_entities_detected, 4)
        self.assertNotIn("ABCDE1234F", scan.redacted_text)

        # Admin role accesses staff annexure, but redaction still leaves 0 PII entities
        res_admin_redacted = self.assistant.simulate_query(
            q, mode="Routed", role="accreditation_admin", redact_pii=True, enforce_rbac=True
        )
        self.assertGreater(res_admin_redacted.pii_scan_before_redaction.total_entities_detected, 0)
        self.assertEqual(res_admin_redacted.pii_entities_sent_to_api, 0)

    def test_governance_exposure_table(self) -> None:
        rows = compare_data_exposure(PricingConfig())
        opt_d_row = next(r for r in rows if "Option D" in r.option_name)
        self.assertAlmostEqual(opt_d_row.pii_reduction_vs_option_a_pct, 98.62, places=2)


if __name__ == "__main__":
    unittest.main()
