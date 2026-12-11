"""
Interactive Streamlit Dashboard for Case Study 92:
Aryabhatta Engineering College Accreditation Cell — Long-Context vs RAG vs Routed Design.
Run with: python3 -m streamlit run app.py
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.pii_guard import compare_data_exposure
from src.pricing_engine import PricingConfig, compute_all_options, compute_routed_design
from src.rag_pipeline import AccreditationAssistant
from src.sample_ssr import get_benchmark_questions

st.set_page_config(
    page_title="Aryabhatta Accreditation AI — Architecture Lab",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for clean spacing, typography, cards, and executive polish
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Global font polish */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Constrain main container and add comfortable breathing room */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3.5rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        max-width: 1360px;
    }

    /* Hero header card */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #1D4ED8 100%);
        color: #F8FAFC;
        padding: 1.75rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(148, 163, 184, 0.28);
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
    }
    .hero-badge {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #BFDBFE;
        background: rgba(59, 130, 246, 0.22);
        border: 1px solid rgba(147, 197, 253, 0.35);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.65rem;
    }
    .hero-title {
        font-size: 1.78rem;
        font-weight: 750;
        line-height: 1.25;
        margin: 0 0 0.45rem 0;
        color: #FFFFFF !important;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #E2E8F0 !important;
        margin: 0;
        line-height: 1.55;
    }

    /* Section headings (adapt automatically to Light & Dark mode) */
    .section-header {
        font-size: 1.18rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 0.5rem 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .section-sub {
        font-size: 0.9rem;
        color: var(--text-color);
        opacity: 0.72;
        margin: 0 0 1rem 0;
    }

    /* Clean adaptive metric cards (high contrast in both Light & Dark themes) */
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p,
    div[data-testid="stMetricLabel"] span {
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        color: var(--text-color) !important;
        opacity: 0.82 !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div {
        font-size: 1.55rem !important;
        font-weight: 750 !important;
        color: var(--text-color) !important;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        padding-bottom: 0.25rem;
        margin-top: 1.25rem;
        margin-bottom: 1.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.6rem;
        padding: 0 1.15rem;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
        font-size: 0.92rem;
    }

    /* Insight & Governance cards (adaptive for Light & Dark themes) */
    .info-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        height: 100%;
    }
    .info-card h4 {
        margin: 0 0 0.65rem 0;
        font-size: 1.03rem;
        font-weight: 700;
        color: var(--text-color) !important;
    }
    .info-card p, .info-card li {
        font-size: 0.92rem;
        color: var(--text-color) !important;
        opacity: 0.88;
        line-height: 1.6;
    }
    .rec-card {
        background: linear-gradient(180deg, #ECFDF5 0%, #F0FDF4 100%);
        border: 1px solid #A7F3D0;
        border-left: 5px solid #10B981;
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        margin-top: 1rem;
    }
    .rec-card h4 {
        margin: 0 0 0.65rem 0;
        color: #065F46 !important;
        font-size: 1.08rem;
        font-weight: 700;
    }
    .rec-card li, .rec-card strong {
        color: #064E3B !important;
        font-size: 0.93rem;
        line-height: 1.6;
        margin-bottom: 0.45rem;
    }

    /* Pill tags */
    .pill {
        display: inline-block;
        background: rgba(59, 130, 246, 0.14);
        color: #3B82F6;
        border: 1px solid rgba(96, 165, 250, 0.35);
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">Case Study 92 • LLMs, RAG &amp; Agentic AI (CO2)</div>
        <h1 class="hero-title">Aryabhatta Engineering College — Accreditation AI Architecture Lab</h1>
        <p class="hero-subtitle">
            Interactive evaluation of <strong>Long-Context Stuffing (A)</strong>, <strong>Prompt Caching (B)</strong>,
            <strong>RAG (C &amp; D)</strong>, and <strong>Intent-Routed Hybrid Design</strong> across cost, latency, accuracy, and staff PII governance.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Workload & Pricing")
    st.caption("Adjust assumptions to see live recalculations across all models.")

    with st.expander("📄 Corpus & Traffic Volume", expanded=True):
        doc_tokens = st.number_input("Full SSR Tokens", value=650_000, step=50_000, min_value=50_000)
        monthly_questions = st.number_input("Monthly Questions", value=1_500, step=100, min_value=100)
        working_hours = st.number_input("Working Hours / Month", value=120, step=10, min_value=1)

    with st.expander("🔀 Routing & Cache Policy", expanded=True):
        synthesis_pct = st.slider("Synthesis Traffic Share (%)", min_value=0, max_value=100, value=10)
        router_acc_pct = st.slider("Router Classification Accuracy (%)", min_value=50, max_value=100, value=100)
        batched_hours = st.slider("Batched Review Hours / Month", min_value=1, max_value=120, value=15)

    with st.expander("💰 API Token Pricing (Rs. / 1M)", expanded=True):
        input_price = st.number_input("Input Price (Rs./1M)", value=25.0, step=1.0, min_value=0.1)
        cached_price = st.number_input("Cached Input Price (Rs./1M)", value=2.5, step=0.5, min_value=0.1)
        output_price = st.number_input("Output Price (Rs./1M)", value=100.0, step=5.0, min_value=1.0)

cfg = PricingConfig(
    doc_tokens=int(doc_tokens),
    monthly_questions=int(monthly_questions),
    working_hours_per_month=int(working_hours),
    synthesis_share=synthesis_pct / 100.0,
    input_price_per_m=float(input_price),
    cached_input_price_per_m=float(cached_price),
    output_price_per_m=float(output_price),
)

options = compute_all_options(cfg)
routed_proactive = compute_routed_design(
    cfg,
    cache_strategy="proactive_hourly",
    router_accuracy=router_acc_pct / 100.0,
)
routed_batched = compute_routed_design(
    cfg,
    cache_strategy="batched_window",
    router_accuracy=router_acc_pct / 100.0,
    batched_hours_per_month=int(batched_hours),
)

# ---------------------------------------------------------------------------
# Top KPI Cards
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4, gap="medium")
k1.metric(
    "Option A • Full Prompt",
    f"Rs. {options['A'].monthly_cost:,.2f}",
    f"{options['A'].accuracy_pct:.2f}% Acc  •  48s latency",
    delta_color="off",
)
savings_b = 100.0 * (1.0 - options["B"].monthly_cost / options["A"].monthly_cost) if options["A"].monthly_cost else 0.0
k2.metric(
    "Option B • Cached Prompt",
    f"Rs. {options['B'].monthly_cost:,.2f}",
    f"-{savings_b:.1f}% cost vs Option A",
)
k3.metric(
    "Option D • Expanded RAG",
    f"Rs. {options['D'].monthly_cost:,.2f}",
    f"{options['D'].accuracy_pct:.2f}% Acc  •  4s latency",
    delta_color="off",
)
acc_gain = routed_proactive.accuracy_pct - options["D"].accuracy_pct
k4.metric(
    "Routed Hybrid (120h / Batched)",
    f"Rs. {routed_proactive.monthly_cost:,.0f} / {routed_batched.monthly_cost:,.0f}",
    f"{routed_proactive.accuracy_pct:.2f}% Acc ({acc_gain:+.2f}pp vs D)",
)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Cost & Routing Analysis",
        "🔍 Live Query & RAG Simulator",
        "🛡️ Data Governance & PII Guard",
        "📝 Architecture Insights",
    ]
)

with tab1:
    st.markdown('<div class="section-header">Task 112.1 &amp; 112.3 — Cost, Accuracy &amp; Latency Breakdown</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Comparing uncached long-context, prompt caching, chunked/expanded RAG, and hybrid routed strategies.</div>',
        unsafe_allow_html=True,
    )

    display_map = {
        "A": "Option A (Full Prompt)",
        "B": "Option B (Cached Prompt)",
        "C": "Option C (RAG Chunks)",
        "D": "Option D (RAG Expanded)",
        "Routed_Proactive": "Routed (120h Cache)",
        "Routed_Lazy": "Routed (Lazy Poisson)",
        "Routed_Batched": f"Routed ({batched_hours}h Batched)",
        "Routed_ProRata": "Routed (Pro-Rata)",
    }
    rows = []
    for key, label in display_map.items():
        if key == "Routed_Proactive":
            m = routed_proactive
        elif key == "Routed_Batched":
            m = routed_batched
        else:
            m = options[key]
        rows.append(
            {
                "Architecture": label,
                "Input Tokens / Q": int(m.input_tokens_per_q),
                "Marginal Cost / Q": round(m.marginal_cost_per_q, 4),
                "Cache Writes / Mo": round(m.cache_write_cost_monthly, 2),
                "Effective Cost / Q": round(m.effective_cost_per_q, 4),
                "Monthly Cost (Rs.)": round(m.monthly_cost, 2),
                "Accuracy (%)": round(m.accuracy_pct, 2),
                "Median Latency (s)": m.median_latency_s,
            }
        )
    df = pd.DataFrame(rows)

    with st.container(border=True):
        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            column_config={
                "Input Tokens / Q": st.column_config.NumberColumn(format="%d"),
                "Marginal Cost / Q": st.column_config.NumberColumn(format="Rs. %.3f"),
                "Cache Writes / Mo": st.column_config.NumberColumn(format="Rs. %,.2f"),
                "Effective Cost / Q": st.column_config.NumberColumn(format="Rs. %.3f"),
                "Monthly Cost (Rs.)": st.column_config.NumberColumn(format="Rs. %,.2f"),
                "Accuracy (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "Median Latency (s)": st.column_config.NumberColumn(format="%.1f s"),
            },
        )

    st.write("")
    c1, c2 = st.columns(2, gap="large")

    with c1:
        with st.container(border=True):
            st.markdown("**Monthly API Cost Comparison (Rs.)**")
            cost_chart = (
                alt.Chart(df)
                .mark_bar(cornerRadiusEnd=6, height=24)
                .encode(
                    x=alt.X("Monthly Cost (Rs.):Q", title="Monthly Cost (Rs.)"),
                    y=alt.Y("Architecture:N", sort="-x", title=None),
                    color=alt.Color(
                        "Architecture:N",
                        legend=None,
                        scale=alt.Scale(scheme="tableau10"),
                    ),
                    tooltip=[
                        "Architecture",
                        alt.Tooltip("Monthly Cost (Rs.):Q", format=",.2f"),
                        alt.Tooltip("Accuracy (%):Q", format=".2f"),
                        alt.Tooltip("Median Latency (s):Q", format=".1f"),
                    ],
                )
                .properties(height=310)
            )
            st.altair_chart(cost_chart, width="stretch")

    with c2:
        with st.container(border=True):
            st.markdown("**Accuracy vs. Monthly Cost Frontier**")
            frontier_df = df[df["Architecture"].isin(
                [
                    "Option A (Full Prompt)",
                    "Option B (Cached Prompt)",
                    "Option C (RAG Chunks)",
                    "Option D (RAG Expanded)",
                    "Routed (120h Cache)",
                    f"Routed ({batched_hours}h Batched)",
                ]
            )]
            scatter = (
                alt.Chart(frontier_df)
                .mark_circle(size=220, opacity=0.9, stroke="#0F172A", strokeWidth=1.2)
                .encode(
                    x=alt.X("Monthly Cost (Rs.):Q", title="Monthly Cost (Rs.) — Lower is Better"),
                    y=alt.Y(
                        "Accuracy (%):Q",
                        title="Accuracy (%) — Higher is Better",
                        scale=alt.Scale(domain=[72, 98]),
                    ),
                    color=alt.Color("Architecture:N", legend=alt.Legend(orient="bottom", columns=2)),
                    tooltip=[
                        "Architecture",
                        alt.Tooltip("Monthly Cost (Rs.):Q", format=",.2f"),
                        alt.Tooltip("Accuracy (%):Q", format=".2f"),
                        alt.Tooltip("Median Latency (s):Q", format=".1f"),
                    ],
                )
                .properties(height=310)
            )
            st.altair_chart(scatter, width="stretch")

with tab2:
    st.markdown('<div class="section-header">Interactive Query Router, RAG Section Expansion &amp; PII Guard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Test how faculty vs. admin queries are classified, retrieved, expanded to full sections, and scrubbed of PII before API transmission.</div>',
        unsafe_allow_html=True,
    )

    assistant = AccreditationAssistant()
    presets = {q.query: q for q in get_benchmark_questions()}

    with st.container(border=True):
        col_q1, col_q2 = st.columns([1.15, 1.35], gap="medium")
        with col_q1:
            selected_preset = st.selectbox(
                "Sample Accreditation Question",
                ["(Custom query)"] + list(presets.keys()),
            )
        default_q = (
            "Which criteria across the entire report lack complete evidence or have pending audit items?"
            if selected_preset == "(Custom query)"
            else selected_preset
        )
        with col_q2:
            user_query = st.text_input("Query Text", value=default_q)

        c_opt, c_role, c_pii, c_rbac = st.columns([1, 1, 1, 1], gap="medium")
        sim_mode = c_opt.selectbox("Execution Mode", ["Routed", "A", "B", "C", "D"])
        sim_role = c_role.selectbox("User Role", ["faculty", "accreditation_admin"])
        sim_redact = c_pii.toggle("PII Redaction Guard", value=True)
        sim_rbac = c_rbac.toggle("Pre-API RBAC Filter", value=True)

    st.write("")
    if user_query.strip():
        res = assistant.simulate_query(
            user_query,
            mode=sim_mode,  # type: ignore[arg-type]
            role=sim_role,  # type: ignore[arg-type]
            redact_pii=sim_redact,
            enforce_rbac=sim_rbac,
        )
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric(
            "Router Classification",
            res.route.predicted_kind.upper(),
            f"Confidence: {res.route.confidence:.0%}",
            delta_color="off",
        )
        executed_label = getattr(
            res,
            "executed_option",
            res.route.target_option if sim_mode == "Routed" else f"Option {sim_mode}",
        )
        m2.metric(
            "Executed Pipeline",
            executed_label.split(" (")[0],
            f"Est. Latency: ~{res.expected_latency_s:.0f}s",
            delta_color="off",
        )
        m3.metric(
            "Est. Marginal Cost",
            f"Rs. {res.estimated_cost_rs:.4f}",
            f"{res.estimated_input_tokens:,} input tokens",
            delta_color="off",
        )
        m4.metric(
            "PII Sent to External API",
            f"{res.pii_entities_sent_to_api} entities",
            f"Pre-guard detected: {res.pii_scan_before_redaction.total_entities_detected}",
            delta_color="inverse" if res.pii_entities_sent_to_api > 0 else "off",
        )

        st.write("")
        with st.container(border=True):
            badges = "".join(f'<span class="pill">{s.section_id}: {s.title}</span>' for s in res.expanded_sections)
            st.markdown(f"**Context Sections Included ({len(res.expanded_sections)}):**<br>{badges}", unsafe_allow_html=True)
            st.write("")
            st.text_area(
                "Context Window Payload Transmitted to LLM API",
                res.context_sent_to_api,
                height=290,
            )

with tab3:
    st.markdown('<div class="section-header">Task 112.4 — Personal Data (PII) Exposure &amp; Data Minimisation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Quantifying how much SSR and Staff Annexure data leaves the college boundary under each architecture.</div>',
        unsafe_allow_html=True,
    )

    gov_rows = [
        {
            "Architecture": r.option_name,
            "Tokens / Query": int(r.tokens_per_query),
            "% of Full Report": r.share_of_corpus_pct,
            "Monthly Tokens (M)": round(r.monthly_tokens_sent / 1_000_000, 2),
            "Exposure Reduction vs A (%)": r.pii_reduction_vs_option_a_pct,
            "Full Staff Annexure Sent?": "Yes (Every Query)" if r.staff_annexure_exposed_every_query else "No",
            "Pre-API RBAC?": "Yes" if r.rbac_enforceable_pre_api else "No",
        }
        for r in compare_data_exposure(cfg)
    ]
    gov_df = pd.DataFrame(gov_rows)

    col_g1, col_g2 = st.columns([1.35, 1.0], gap="large")
    with col_g1:
        with st.container(border=True):
            st.dataframe(
                gov_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Tokens / Query": st.column_config.NumberColumn(format="%d"),
                    "% of Full Report": st.column_config.NumberColumn(format="%.2f%%"),
                    "Monthly Tokens (M)": st.column_config.NumberColumn(format="%.2f M"),
                    "Exposure Reduction vs A (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )
    with col_g2:
        with st.container(border=True):
            st.markdown("**Monthly Tokens Transmitted (Million Tokens)**")
            gov_chart = (
                alt.Chart(gov_df.iloc[:5])
                .mark_bar(cornerRadiusEnd=6, height=26)
                .encode(
                    x=alt.X("Monthly Tokens (M):Q", title="Million Tokens / Month"),
                    y=alt.Y("Architecture:N", sort="-x", title=None),
                    color=alt.Color("Architecture:N", legend=None, scale=alt.Scale(scheme="set2")),
                    tooltip=["Architecture", "Monthly Tokens (M)", "Exposure Reduction vs A (%)"],
                )
                .properties(height=250)
            )
            st.altair_chart(gov_chart, width="stretch")

    st.write("")
    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        st.markdown(
            """
            <div class="info-card">
                <h4>📜 DPDP Act 2023 &amp; Data Minimisation</h4>
                <p>Transmitting all 650,000 tokens (including staff PAN, Aadhaar, salaries, and medical leave notes) to answer a classroom-area question violates data minimisation. Option D reduces per-query transmission by <strong>98.62%</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g2:
        st.markdown(
            """
            <div class="info-card">
                <h4>🔒 Cache Persistence &amp; Blast Radius</h4>
                <p>Under Option B, unredacted staff PII stays resident in third-party vendor prompt caches across working hours. Scrubbing or excluding annexures before cache writes eliminates standing PII exposure.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with g3:
        st.markdown(
            """
            <div class="info-card">
                <h4>🛡️ Pre-API RBAC &amp; Redaction</h4>
                <p>RAG enables chunk-level ACLs so general faculty queries never retrieve confidential HR annexures, while regex/NER PII masking neutralizes residual identifiers prior to external API calls.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab4:
    st.markdown('<div class="section-header">Task 112.2 &amp; Executive Recommendation Note</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Why long context cannot blindly replace RAG — and how the routed hybrid architecture resolves the trade-off.</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            """
            <div class="info-card">
                <h4>🎯 Why RAG Beats Full Context on Lookups (96.47% vs. 81.18%)</h4>
                <ul>
                    <li><strong>Lost-in-the-Middle Decay:</strong> Attention weights dilute across 650,000 tokens, causing missed facts buried mid-report.</li>
                    <li><strong>Distractor Interference:</strong> Multi-year tables and similar metrics across departments confuse full-context prompts.</li>
                    <li><strong>Section Expansion Advantage:</strong> Option D expands top-8 chunks to full sections (~9,000 tokens), keeping table headers and footnotes intact while discarding 98.6% noise.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="info-card">
                <h4>🌐 Why Full Context Beats RAG on Synthesis (60.0% vs. 33.3%)</h4>
                <ul>
                    <li><strong>Top-k Recall Ceiling:</strong> Questions like <em>"Which criteria lack evidence?"</em> require auditing all 7 criteria; top-8 retrieval misses sections outside the top matches.</li>
                    <li><strong>Absence / Negative Reasoning:</strong> Vector search matches what is present rather than detecting missing or unverified audit evidence.</li>
                    <li><strong>Cross-Annexure Verification:</strong> Full-report synthesis correlates narrative claims with distant evidence folders in one pass.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="rec-card">
            <h4>✅ Final Architecture Recommendation for Aryabhatta Engineering College</h4>
            <ol style="margin:0; padding-left:1.2rem;">
                <li><strong>Reject Option A ("Just Paste Everything"):</strong> At Rs. 24,435/month and 48 s median latency, it is 61× costlier than Option D, less accurate on lookups (81.18%), and exposes 100% of staff PII on every query.</li>
                <li><strong>Deploy the Intent-Routed Architecture:</strong> Route 90% lookup queries to <strong>Option D</strong> (4 s, 96.47% lookup accuracy) and 10% synthesis queries to <strong>Option B</strong> (60.0% synthesis accuracy), achieving <strong>92.82% overall accuracy</strong> and <strong>4 s median latency</strong>.</li>
                <li><strong>Optimize Cache Writes via Batched Review Windows:</strong> Because 150 synthesis queries/month equal only ~1.25 queries/hour, continuous hourly cache warming burns Rs. 1,950/month. Scheduling synthesis audits into ~15 working hours/month (or lazy caching) lowers total routed cost from <strong>Rs. 2,557.50/month</strong> to <strong>~Rs. 851/month</strong>.</li>
                <li><strong>Enforce Pre-API Governance:</strong> Apply chunk-level RBAC on Staff Annexures and run automated PII redaction before writing the synthesis cache.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
