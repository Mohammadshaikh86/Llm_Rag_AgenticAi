# Case Study 92: Aryabhatta Engineering College Accreditation Cell
### Long-Context Stuffing vs. RAG vs. Routed Architecture (Cost, Latency, Accuracy & Data Governance)

A complete analytical and engineering implementation for **B.Tech CSE 2024–28 — LLMs, RAG & Agentic AI (CO2)**.

---

## Project Structure

```text
LLM_MAIN_PRO/
├── main.py                     # CLI runner: computes tables, runs benchmark, exports JSON/CSV/charts
├── app.py                      # Interactive Streamlit lab (pricing, router, RAG & PII simulator)
├── requirements.txt            # Python dependencies
├── src/
│   ├── pricing_engine.py       # Exact cost, cache-write & routed accuracy/cost calculator
│   ├── sample_ssr.py           # Synthetic 7-Criteria SSR + Staff Annexure (synthetic PII) + Q&A set
│   ├── pii_guard.py            # Regex PII detector/redactor & data-exposure comparison
│   ├── rag_pipeline.py         # TF-IDF RAG (Option C vs Option D section expansion), Router & RBAC
│   └── visualizations.py       # Generates 4 matplotlib charts in reports/charts/
├── tests/
│   └── test_project.py         # Unit tests verifying all Task 112.1–112.4 math, RAG & PII Guard
└── reports/                    # Generated outputs (CSV, JSON, PNG charts)
```

---

## Quick Start

1. **Run the full calculation, RAG/Router simulation, and chart generation:**
   ```bash
   python3 main.py
   ```
   Outputs generated in `reports/`:
   - `reports/cost_table.csv`
   - `reports/results.json`
   - `reports/charts/*.png`

2. **Run the unit test suite:**
   ```bash
   python3 -m unittest discover -s tests -v
   ```

3. **Launch the interactive Streamlit dashboard:**
   ```bash
   python3 -m streamlit run app.py
   ```

---

## Key Results Summary

| Option / Design | Monthly Cost (1,500 Q) | Accuracy | Median Latency | PII / Corpus Exposed |
|---|---:|---:|---:|---|
| **A: Full Document** | Rs. 24,435.00 | 78.00% | 48 s | 100.00% (650k tokens/Q) |
| **B: Full Document (Cached)** | Rs. 4,447.50 | 78.00% | 14 s | 100.00% (resident in cache) |
| **C: RAG (Top 8 Chunks)** | Rs. 210.00 | 83.00% | 3 s | 0.62% (4k tokens/Q) |
| **D: RAG (Expanded Sections)** | Rs. 397.50 | 87.00% | 4 s | 1.38% (9k tokens/Q) |
| **Routed (10% B + 90% D, 120h Cache)** | **Rs. 2,557.50** | **92.82%** | **4 s** | 11.25% avg + RBAC/Redaction |
| **Routed (10% B + 90% D, 15h Batched)** | **Rs. 851.25** | **92.82%** | **4 s** | 11.25% avg + RBAC/Redaction |
