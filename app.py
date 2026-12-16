"""Interactive AI Pricing & Profitability Simulator — D2C Apparel Consulting App."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai_advisor import (
    evaluate_margin_leakage_alerts,
    generate_executive_memo_markdown,
    generate_executive_recommendation,
    parse_what_if_query,
)
from analytics import (
    SCENARIO_PRESETS,
    build_competitor_benchmark,
    build_scenario_comparison,
    build_sensitivity_grid,
)
from engine import (
    CURRENCY_CONFIG,
    SimulationInputs,
    format_currency,
    run_simulation,
)

st.set_page_config(
    page_title="AI Pricing & Profitability Simulator | D2C Strategy",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: #F8FAFC;
        padding: 1.35rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        font-size: 1.65rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0;
        color: #CBD5E1;
        font-size: 0.95rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.65rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.42rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.2rem;
    }
    .alert-box {
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.55rem;
        border-left: 5px solid;
    }
    .alert-critical {
        background: #FEF2F2;
        border-color: #DC2626;
        color: #7F1D1D;
    }
    .alert-warning {
        background: #FFFBEB;
        border-color: #D97706;
        color: #78350F;
    }
    .alert-healthy {
        background: #ECFDF5;
        border-color: #059669;
        color: #064E3B;
    }
    .verdict-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .badge-pill {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


INPUT_KEYS = [
    "currency",
    "base_mrp",
    "price_change_pct",
    "discount_pct",
    "elasticity",
    "base_volume",
    "market_capacity",
    "unit_cogs",
    "variable_cost_per_unit",
    "return_rto_rate_pct",
    "fixed_costs",
    "marketing_spend",
    "repeat_rate_pct",
]


def _init_state(currency: str = "INR") -> None:
    """Initialize Streamlit session state from calibrated defaults."""
    defaults = SimulationInputs.default_for_currency(currency).to_dict()
    for key in INPUT_KEYS:
        if key not in st.session_state:
            st.session_state[key] = defaults[key]
    if "what_if_result" not in st.session_state:
        st.session_state["what_if_result"] = None
    if "what_if_text" not in st.session_state:
        st.session_state["what_if_text"] = ""


def _reset_currency_defaults() -> None:
    """Callback when currency changes: load calibrated defaults for that currency."""
    new_cur = st.session_state["currency"]
    defaults = SimulationInputs.default_for_currency(new_cur).to_dict()
    for key in INPUT_KEYS:
        if key != "currency":
            st.session_state[key] = defaults[key]
    st.session_state["what_if_result"] = None


def _apply_inputs_to_state(new_inputs: SimulationInputs) -> None:
    """Write a SimulationInputs object into widget-backed session state."""
    data = new_inputs.to_dict()
    for key in INPUT_KEYS:
        st.session_state[key] = data[key]


def _apply_preset_cb(preset_name: str) -> None:
    preset = SCENARIO_PRESETS[preset_name]
    st.session_state["price_change_pct"] = float(preset["price_change_pct"])
    st.session_state["discount_pct"] = float(preset["discount_pct"])
    st.session_state["return_rto_rate_pct"] = float(preset["return_rto_rate_pct"])
    st.session_state["what_if_result"] = None


def _apply_sweet_spot_cb(price_chg: float, discount: float) -> None:
    st.session_state["price_change_pct"] = float(price_chg)
    st.session_state["discount_pct"] = float(discount)
    st.session_state["what_if_result"] = None


def _current_inputs() -> SimulationInputs:
    return SimulationInputs(
        currency=st.session_state["currency"],
        base_mrp=float(st.session_state["base_mrp"]),
        price_change_pct=float(st.session_state["price_change_pct"]),
        discount_pct=float(st.session_state["discount_pct"]),
        elasticity=float(st.session_state["elasticity"]),
        base_volume=int(st.session_state["base_volume"]),
        market_capacity=int(st.session_state["market_capacity"]),
        unit_cogs=float(st.session_state["unit_cogs"]),
        variable_cost_per_unit=float(st.session_state["variable_cost_per_unit"]),
        return_rto_rate_pct=float(st.session_state["return_rto_rate_pct"]),
        fixed_costs=float(st.session_state["fixed_costs"]),
        marketing_spend=float(st.session_state["marketing_spend"]),
        repeat_rate_pct=float(st.session_state["repeat_rate_pct"]),
    )


def _apply_what_if_cb() -> None:
    query_text = str(st.session_state.get("what_if_text", ""))
    api_key = str(st.session_state.get("gemini_api_key", ""))
    before_inputs = _current_inputs()
    before_out = run_simulation(before_inputs)
    parsed = parse_what_if_query(query_text, before_inputs, api_key=api_key)
    after_inputs: SimulationInputs = parsed["updated_inputs"]
    after_out = run_simulation(after_inputs)

    if parsed["changes"]:
        _apply_inputs_to_state(after_inputs)

    st.session_state["what_if_result"] = {
        "query": query_text,
        "changes": parsed["changes"],
        "source": parsed["source"],
        "rationale": parsed["rationale"],
        "rev_delta": after_out.total_revenue - before_out.total_revenue,
        "vol_delta": after_out.net_retained_units - before_out.net_retained_units,
        "ebitda_delta": after_out.ebitda - before_out.ebitda,
        "margin_bps": (after_out.ebitda_margin_pct - before_out.ebitda_margin_pct) * 100.0,
    }


def _fmt_signed_currency(value: float, currency: str) -> str:
    formatted = format_currency(value, currency, compact=True)
    return f"+{formatted}" if value > 0 else formatted


def _set_what_if_example_cb(example: str) -> None:
    st.session_state["what_if_text"] = example


def _render_kpi_card(col: Any, label: str, value: str, subtext: str) -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_default_api_key() -> str:
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key)
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


# Initialize session state
_init_state("INR")

# -------------------- SIDEBAR: INTERACTIVE LEVERS --------------------
with st.sidebar:
    st.markdown("### ⚙️ Model Configuration")
    st.radio(
        "Currency & Market Calibration",
        options=["INR", "USD"],
        horizontal=True,
        key="currency",
        on_change=_reset_currency_defaults,
        help="Switch between Indian D2C (₹ INR) and US D2C ($ USD) benchmark defaults.",
    )
    cur = st.session_state["currency"]
    cfg = CURRENCY_CONFIG[cur]

    with st.expander("🤖 AI Engine Settings (Optional)", expanded=False):
        if "gemini_api_key" not in st.session_state:
            st.session_state["gemini_api_key"] = _get_default_api_key()
        api_key_input = st.text_input(
            "Google Gemini API Key",
            key="gemini_api_key",
            type="password",
            help="Optional. Leave blank to use the built-in deterministic consulting engine & NLP parser.",
        )
        st.caption(
            "Works out of the box without a key. Add a Gemini API key for live LLM verdicts."
        )

    st.divider()
    st.markdown("### 1. Pricing & Demand")
    st.slider(
        f"Base Price / MRP ({cfg['symbol']})",
        min_value=float(cfg["mrp_min"]),
        max_value=float(cfg["mrp_max"]),
        step=float(cfg["mrp_step"]),
        key="base_mrp",
    )
    st.slider(
        "Strategic Price Change (%)",
        min_value=-20.0,
        max_value=20.0,
        step=1.0,
        key="price_change_pct",
        help="Adjusts list MRP before promotional discounting.",
    )
    st.slider(
        "Promotional Discount (%)",
        min_value=0.0,
        max_value=40.0,
        step=1.0,
        key="discount_pct",
    )
    st.slider(
        "Price Elasticity of Demand",
        min_value=-3.0,
        max_value=-0.2,
        step=0.05,
        key="elasticity",
        help="Apparel typically ranges from -1.0 to -1.8. More negative = higher price sensitivity.",
    )
    st.slider(
        "Baseline Monthly Demand (Units)",
        min_value=500,
        max_value=15000,
        step=100,
        key="base_volume",
    )
    st.slider(
        "Realistic Market Capacity (Gross/Mo)",
        min_value=2000,
        max_value=25000,
        step=250,
        key="market_capacity",
        help="Ceiling used for break-even feasibility alerts.",
    )

    st.divider()
    st.markdown("### 2. Cost Structure")
    st.slider(
        f"Unit COGS ({cfg['symbol']})",
        min_value=float(cfg["cogs_min"]),
        max_value=float(cfg["cogs_max"]),
        step=float(cfg["cogs_step"]),
        key="unit_cogs",
    )
    st.slider(
        f"Variable Fulfillment & Fees / Order ({cfg['symbol']})",
        min_value=float(cfg["var_cost_min"]),
        max_value=float(cfg["var_cost_max"]),
        step=float(cfg["var_cost_step"]),
        key="variable_cost_per_unit",
        help="Forward shipping, packaging, and payment gateway/COD fee per shipped order.",
    )
    st.slider(
        f"Monthly Fixed Overhead ({cfg['symbol']})",
        min_value=float(cfg["fixed_costs_min"]),
        max_value=float(cfg["fixed_costs_max"]),
        step=float(cfg["fixed_costs_step"]),
        key="fixed_costs",
        help="Core team payroll, tech stack, and warehouse fixed rent.",
    )

    st.divider()
    st.markdown("### 3. Profitability & Retention")
    st.slider(
        f"Monthly Marketing / CAC Spend ({cfg['symbol']})",
        min_value=float(cfg["mktg_spend_min"]),
        max_value=float(cfg["mktg_spend_max"]),
        step=float(cfg["mktg_spend_step"]),
        key="marketing_spend",
    )
    st.slider(
        "Return & RTO Rate (%)",
        min_value=0.0,
        max_value=45.0,
        step=1.0,
        key="return_rto_rate_pct",
        help="Returned/RTO orders lose revenue while incurring forward + 85% reverse logistics cost.",
    )
    st.slider(
        "12-Month Repeat Purchase Rate (%)",
        min_value=0.0,
        max_value=65.0,
        step=1.0,
        key="repeat_rate_pct",
        help="Drives expected orders per customer and 12-month LTV : CAC.",
    )


# -------------------- RUN CORE ENGINE & ANALYTICS --------------------
inputs = _current_inputs()
outputs = run_simulation(inputs)
sensitivity = build_sensitivity_grid(inputs)
sweet_spot = sensitivity["sweet_spot"]
benchmark = build_competitor_benchmark(inputs, outputs)
alerts = evaluate_margin_leakage_alerts(inputs, outputs, benchmark)
scenario_df = build_scenario_comparison(inputs)
verdict = generate_executive_recommendation(
    inputs=inputs,
    outputs=outputs,
    sweet_spot=sweet_spot,
    alerts=alerts,
    api_key=api_key_input,
)

# -------------------- HERO HEADER & PRESET BUTTONS --------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>📊 AI Pricing & Profitability Simulator — D2C Apparel Strategy</h1>
        <p>
            Interactive unit-economics, price-elasticity, and 2D sensitivity engine built for commercial decision-making.
            Explore how discounting, RTO/returns, and pricing power reshape EBITDA in real time.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1.2, 1.2, 1.3, 1.4, 1.0])
p_col1.button(
    "📌 Base Case",
    use_container_width=True,
    on_click=_apply_preset_cb,
    args=("Base Case",),
)
p_col2.button(
    "📣 Volume Push",
    use_container_width=True,
    on_click=_apply_preset_cb,
    args=("Volume Push",),
)
p_col3.button(
    "💎 Premium Positioning",
    use_container_width=True,
    on_click=_apply_preset_cb,
    args=("Premium Positioning",),
)
p_col4.button(
    f"🎯 Apply Sweet Spot ({sweet_spot['price_change_pct']:+.0f}% / {sweet_spot['discount_pct']:.0f}% off)",
    type="primary",
    use_container_width=True,
    on_click=_apply_sweet_spot_cb,
    args=(sweet_spot["price_change_pct"], sweet_spot["discount_pct"]),
)
p_col5.button(
    "↺ Reset Model",
    use_container_width=True,
    on_click=_reset_currency_defaults,
)

# -------------------- NATURAL LANGUAGE WHAT-IF BAR --------------------
with st.container():
    wf_c1, wf_c2 = st.columns([4.5, 1.2])
    wf_query = wf_c1.text_input(
        "💬 Natural Language 'What-If' Bar",
        key="what_if_text",
        placeholder="Try: What happens if COGS rises 12% and I run a 15% festive sale?",
    )
    wf_c2.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
    wf_c2.button(
        "Simulate What-If",
        use_container_width=True,
        on_click=_apply_what_if_cb,
    )

    ex_cols = st.columns(3)
    examples = [
        "What happens if COGS rises 12% and I run a 15% festive sale?",
        "Raise price 10%, cut discount to 5%, and return rate drops to 14%",
        "Marketing spend increases 20%, shipping rises 15%, elasticity -1.5",
    ]
    for idx, ex in enumerate(examples):
        ex_cols[idx].button(
            f"Try: {ex[:44]}...",
            key=f"ex_btn_{idx}",
            use_container_width=True,
            on_click=_set_what_if_example_cb,
            args=(ex,),
        )

    wf_res = st.session_state.get("what_if_result")
    if wf_res:
        if wf_res["changes"]:
            st.info(
                f"**{wf_res['source']}** applied: "
                + " | ".join(wf_res["changes"])
                + f"\n\n**Impact vs. Prior State:** Revenue `{_fmt_signed_currency(wf_res['rev_delta'], cur)}` | "
                f"Retained Units `{wf_res['vol_delta']:+,.0f}` | "
                f"EBITDA `{_fmt_signed_currency(wf_res['ebitda_delta'], cur)}` (`{wf_res['margin_bps']:+.0f} bps`)"
            )
        else:
            st.warning(wf_res["rationale"])

# -------------------- LIVE KPI STRIP --------------------
k1, k2, k3, k4 = st.columns(4)
_render_kpi_card(
    k1,
    "Net Realized Price",
    format_currency(outputs.net_realized_price, cur),
    f"Adj. MRP {format_currency(outputs.adjusted_mrp, cur)} • {inputs.discount_pct:.0f}% off ({outputs.effective_price_delta_pct:+.1f}% vs Base)",
)
_render_kpi_card(
    k2,
    "Projected Volume (Retained)",
    f"{outputs.net_retained_units:,.0f} units",
    f"{outputs.projected_gross_volume:,.0f} gross orders • {outputs.returned_units:,.0f} returns/RTO",
)
_render_kpi_card(
    k3,
    "Gross Margin %",
    f"{outputs.gross_margin_pct:.1f}%",
    f"Gross Profit {format_currency(outputs.gross_profit, cur, compact=True)} • COGS {format_currency(inputs.unit_cogs, cur)}/u",
)
_render_kpi_card(
    k4,
    "Contribution Margin / Unit",
    format_currency(outputs.contribution_margin_per_unit, cur),
    f"CM2 Margin {outputs.contribution_margin_pct:.1f}% (pre-marketing)",
)

k5, k6, k7, k8 = st.columns(4)
_render_kpi_card(
    k5,
    "Total Net Revenue",
    format_currency(outputs.total_revenue, cur, compact=True),
    f"GMV {format_currency(outputs.gross_merchandise_value, cur, compact=True)} before promo & RTO",
)
_render_kpi_card(
    k6,
    "EBITDA / Net Profit",
    format_currency(outputs.ebitda, cur, compact=True),
    f"EBITDA Margin: {outputs.ebitda_margin_pct:.1f}%",
)
be_val = (
    f"{outputs.break_even_gross_orders:,.0f} orders"
    if outputs.break_even_gross_orders is not None
    else "Unachievable"
)
be_sub = (
    f"{outputs.break_even_retained_units:,.0f} retained • Cap {inputs.market_capacity:,}"
    if outputs.break_even_retained_units is not None
    else "CM / unit is ≤ 0"
)
_render_kpi_card(k7, "Break-Even Volume", be_val, be_sub)
ltv_val = f"{outputs.ltv_to_cac_ratio:.2f}x" if outputs.ltv_to_cac_ratio is not None else "N/A"
cac_sub = (
    f"Blended CAC {format_currency(outputs.blended_cac_per_retained_order, cur)} • {outputs.expected_orders_per_customer:.2f}x orders/cust"
    if outputs.blended_cac_per_retained_order is not None
    else "Set volume > 0"
)
_render_kpi_card(k8, "12-Mo LTV : CAC", ltv_val, cac_sub)

# -------------------- MARGIN LEAKAGE ALERTS --------------------
for alert in alerts:
    css_cls = f"alert-{alert['severity']}"
    icon = "🚨" if alert["severity"] == "critical" else ("⚠️" if alert["severity"] == "warning" else "✅")
    st.markdown(
        f"""
        <div class="alert-box {css_cls}">
            <strong>{icon} {alert['title']}</strong> &nbsp;|&nbsp; <code>{alert['metric']}</code><br/>
            <span style="font-size:0.9rem;">{alert['detail']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# -------------------- MAIN ANALYTICAL TABS --------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🤖 P&L Waterfall & AI Advisor",
        "📊 Scenario Comparison & Benchmarks",
        "🔥 2D Sensitivity Heatmap & Elasticity",
        "📑 Consulting Case Study & Proof of Work",
    ]
)

# ==================== TAB 1: WATERFALL & AI ADVISOR ====================
with tab1:
    col_wf, col_ai = st.columns([1.25, 1.0])

    with col_wf:
        st.subheader("Monthly P&L Bridge (GMV → EBITDA)")
        wf_labels = [
            "Gross Merch. Value (GMV)",
            "Discount Leakage",
            "Returns / RTO Leakage",
            "Net Revenue",
            "Unit COGS",
            "Forward & Reverse Logistics",
            "Marketing / CAC Spend",
            "Fixed Overhead",
            "EBITDA / Net Profit",
        ]
        wf_measures = [
            "absolute",
            "relative",
            "relative",
            "total",
            "relative",
            "relative",
            "relative",
            "relative",
            "total",
        ]
        wf_values = [
            outputs.gross_merchandise_value,
            -outputs.discount_leakage,
            -outputs.return_revenue_leakage,
            0.0,
            -outputs.total_cogs,
            -outputs.total_variable_cost,
            -outputs.marketing_spend,
            -outputs.fixed_costs,
            0.0,
        ]
        wf_text = [
            format_currency(outputs.gross_merchandise_value, cur, compact=True),
            f"-{format_currency(outputs.discount_leakage, cur, compact=True)}",
            f"-{format_currency(outputs.return_revenue_leakage, cur, compact=True)}",
            format_currency(outputs.total_revenue, cur, compact=True),
            f"-{format_currency(outputs.total_cogs, cur, compact=True)}",
            f"-{format_currency(outputs.total_variable_cost, cur, compact=True)}",
            f"-{format_currency(outputs.marketing_spend, cur, compact=True)}",
            f"-{format_currency(outputs.fixed_costs, cur, compact=True)}",
            format_currency(outputs.ebitda, cur, compact=True),
        ]

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=wf_measures,
                x=wf_labels,
                y=wf_values,
                text=wf_text,
                textposition="outside",
                connector={"line": {"color": "#CBD5E1", "width": 1.5}},
                increasing={"marker": {"color": "#059669"}},
                decreasing={"marker": {"color": "#EF4444"}},
                totals={"marker": {"color": "#1E3A8A"}},
            )
        )
        fig_wf.update_layout(
            height=470,
            margin=dict(t=30, b=30, l=20, r=20),
            yaxis_title=f"Amount ({cur})",
            xaxis_tickangle=-25,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            showlegend=False,
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    with col_ai:
        st.subheader("AI Commercial Strategy Verdict")
        st.markdown(
            f"""
            <div class="verdict-card">
                <span class="badge-pill">{verdict['source']}</span>
                <h4 style="margin:0.6rem 0 0.75rem 0; color:#0F172A;">{verdict['headline']}</h4>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for idx, bullet in enumerate(verdict["bullets"], start=1):
            st.markdown(f"**{idx}.** {bullet}")

        memo_md = generate_executive_memo_markdown(
            inputs=inputs,
            outputs=outputs,
            sweet_spot=sweet_spot,
            verdict=verdict,
            alerts=alerts,
        )
        st.download_button(
            label="📥 Download 1-Page Executive Memo (.md)",
            data=memo_md,
            file_name="d2c_pricing_executive_memo.md",
            mime="text/markdown",
            use_container_width=True,
        )

        with st.expander("🔍 Inspect Live Simulation JSON (Sent to LLM)", expanded=False):
            st.code(json.dumps(verdict["payload"], indent=2), language="json")


# ==================== TAB 2: SCENARIOS & BENCHMARKS ====================
with tab2:
    st.subheader("3 Commercial Scenarios vs. Live Strategy")
    display_df = scenario_df.copy()
    display_df["Net Realized Price"] = display_df["Net Realized Price"].map(
        lambda x: format_currency(x, cur)
    )
    display_df["Gross Orders"] = display_df["Gross Orders"].map(lambda x: f"{x:,.0f}")
    display_df["Retained Units"] = display_df["Retained Units"].map(lambda x: f"{x:,.0f}")
    display_df["Total Revenue"] = display_df["Total Revenue"].map(
        lambda x: format_currency(x, cur, compact=True)
    )
    display_df["Gross Margin %"] = display_df["Gross Margin %"].map(lambda x: f"{x:.1f}%")
    display_df["CM / Unit"] = display_df["CM / Unit"].map(lambda x: format_currency(x, cur))
    display_df["EBITDA"] = display_df["EBITDA"].map(
        lambda x: format_currency(x, cur, compact=True)
    )
    display_df["EBITDA Margin %"] = display_df["EBITDA Margin %"].map(lambda x: f"{x:.1f}%")
    display_df["Break-Even Retained"] = display_df["Break-Even Retained"].map(
        lambda x: f"{x:,.0f}" if pd.notnull(x) else "N/A"
    )
    display_df["LTV : CAC"] = display_df["LTV : CAC"].map(
        lambda x: f"{x:.2f}x" if pd.notnull(x) else "N/A"
    )
    display_df["EBITDA vs Base"] = display_df["EBITDA vs Base"].map(
        lambda x: format_currency(x, cur, compact=True)
    )
    display_df["EBITDA Margin Δ (bps)"] = display_df["EBITDA Margin Δ (bps)"].map(
        lambda x: f"{x:+.0f} bps"
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        fig_sc = go.Figure()
        fig_sc.add_trace(
            go.Bar(
                name="Total Revenue",
                x=scenario_df["Scenario"],
                y=scenario_df["Total Revenue"],
                marker_color="#93C5FD",
                text=[format_currency(v, cur, compact=True) for v in scenario_df["Total Revenue"]],
                textposition="outside",
            )
        )
        fig_sc.add_trace(
            go.Bar(
                name="EBITDA / Net Profit",
                x=scenario_df["Scenario"],
                y=scenario_df["EBITDA"],
                marker_color=["#1E3A8A" if v >= 0 else "#DC2626" for v in scenario_df["EBITDA"]],
                text=[format_currency(v, cur, compact=True) for v in scenario_df["EBITDA"]],
                textposition="outside",
            )
        )
        fig_sc.update_layout(
            title="Revenue vs. EBITDA Across Commercial Scenarios",
            barmode="group",
            height=410,
            yaxis_title=f"Monthly Amount ({cur})",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with sc_col2:
        bm_df = benchmark["df"]
        bar_colors = [
            "#2563EB" if is_sim else "#CBD5E1" for is_sim in bm_df["IsSimulated"]
        ]
        fig_bm = go.Figure(
            go.Bar(
                x=bm_df["Price"],
                y=bm_df["Brand"],
                orientation="h",
                marker_color=bar_colors,
                text=[format_currency(p, cur) for p in bm_df["Price"]],
                textposition="outside",
                customdata=bm_df["Tier"],
                hovertemplate="%{y}<br>Price: %{text}<br>Tier: %{customdata}<extra></extra>",
            )
        )
        fig_bm.add_vline(
            x=benchmark["category_median"],
            line_dash="dash",
            line_color="#D97706",
            annotation_text=f"Category Median ({format_currency(benchmark['category_median'], cur)})",
            annotation_position="top right",
        )
        fig_bm.update_layout(
            title=f"Competitor Price Benchmark — {benchmark['positioning']}",
            height=410,
            xaxis_title=f"Selling Price ({cur})",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=40, t=55, b=30),
        )
        st.plotly_chart(fig_bm, use_container_width=True)
        st.caption(
            f"Simulated Price Index vs. Peer Median: **{benchmark['price_index_vs_median']:.0f}** "
            "(100 = Parity). Keeps you anchored against market willingness-to-pay."
        )


# ==================== TAB 3: 2D SENSITIVITY HEATMAP & ELASTICITY ====================
with tab3:
    hm_c1, hm_c2 = st.columns([2.2, 1.0])
    with hm_c1:
        heatmap_metric = st.radio(
            "Heatmap Metric",
            options=["EBITDA / Net Profit", "EBITDA Margin %", "Total Revenue"],
            horizontal=True,
        )
    with hm_c2:
        st.success(
            f"**Profit Sweet Spot:** `{sweet_spot['price_change_pct']:+.0f}%` Price | "
            f"`{sweet_spot['discount_pct']:.0f}%` Discount → "
            f"**{format_currency(sweet_spot['ebitda'], cur, compact=True)}** "
            f"({sweet_spot['ebitda_margin_pct']:.1f}% margin)"
        )

    p_labels = [f"{p:+d}%" for p in sensitivity["price_changes"]]
    d_labels = [f"{d}% off" for d in sensitivity["discounts"]]

    if heatmap_metric == "EBITDA / Net Profit":
        z_mat = sensitivity["ebitda_matrix"]
        text_mat = [[format_currency(v, cur, compact=True) for v in row] for row in z_mat]
        colorscale = "RdYlGn"
        zmid = 0.0
    elif heatmap_metric == "EBITDA Margin %":
        z_mat = sensitivity["margin_matrix"]
        text_mat = [[f"{v:.1f}%" for v in row] for row in z_mat]
        colorscale = "RdYlGn"
        zmid = 0.0
    else:
        z_mat = sensitivity["revenue_matrix"]
        text_mat = [[format_currency(v, cur, compact=True) for v in row] for row in z_mat]
        colorscale = "Blues"
        zmid = None

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=d_labels,
            y=p_labels,
            text=text_mat,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorscale=colorscale,
            zmid=zmid,
            hovertemplate="Price Change: %{y}<br>Discount: %{x}<br>Value: %{text}<extra></extra>",
        )
    )
    # Mark exact profit-maximizing sweet spot
    fig_hm.add_trace(
        go.Scatter(
            x=[f"{int(sweet_spot['discount_pct'])}% off"],
            y=[f"{int(sweet_spot['price_change_pct']):+d}%"],
            mode="markers+text",
            marker=dict(symbol="star", size=18, color="#0F172A", line=dict(color="#FFFFFF", width=1.5)),
            text=["Sweet Spot"],
            textposition="top center",
            textfont=dict(color="#0F172A", size=11),
            name="Profit Sweet Spot",
            showlegend=False,
        )
    )
    fig_hm.update_layout(
        title=f"2D Sensitivity Grid: Price Change (-20%..+20%) vs. Discount % (0%..30%) — {heatmap_metric}",
        xaxis_title="Promotional Discount %",
        yaxis_title="Strategic Price Change %",
        height=480,
        margin=dict(t=50, b=40, l=60, r=20),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # Elasticity & Profit Tradeoff Curve across price changes at current discount
    p_range = np.linspace(-20, 20, 21)
    curve_rev, curve_ebitda, curve_vol = [], [], []
    for pc in p_range:
        c_in = SimulationInputs(**{**inputs.to_dict(), "price_change_pct": float(pc)})
        c_out = run_simulation(c_in)
        curve_rev.append(c_out.total_revenue)
        curve_ebitda.append(c_out.ebitda)
        curve_vol.append(c_out.net_retained_units)

    fig_curve = go.Figure()
    fig_curve.add_trace(
        go.Scatter(
            x=p_range,
            y=curve_ebitda,
            name="Monthly EBITDA",
            mode="lines+markers",
            line=dict(color="#059669", width=3),
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=p_range,
            y=curve_rev,
            name="Total Revenue",
            mode="lines",
            line=dict(color="#2563EB", width=2, dash="dot"),
            yaxis="y2",
        )
    )
    fig_curve.update_layout(
        title=f"Elasticity Tradeoff Curve (at current {inputs.discount_pct:.0f}% discount, ε = {inputs.elasticity:.2f})",
        xaxis_title="Strategic Price Change (%)",
        yaxis=dict(title=f"EBITDA ({cur})"),
        yaxis2=dict(title=f"Total Revenue ({cur})", overlaying="y", side="right"),
        height=340,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig_curve, use_container_width=True)


# ==================== TAB 4: CASE STUDY & PROOF OF WORK ====================
with tab4:
    st.subheader("Consulting Case Study Framing & Proof of Work")

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(
            """
            #### 1. Commercial Problem Statement (SCQA)
            - **Situation:** A growth-stage D2C apparel brand relies on perpetual 15–28% promotional discounting to drive top-line order volume.
            - **Complication:** Rising CAC, 18%+ Return/RTO logistics drag, and deep markdowns erode contribution margin even as GMV grows.
            - **Question:** *How should the brand optimize list price and discount depth under elastic demand to maximize monthly EBITDA without pricing out of the market?*
            - **Answer:** Shift from promo-led volume chasing toward margin-accretive price realization anchored by the 2D sensitivity sweet spot and RTO reduction.
            """
        )

        st.markdown(
            """
            #### 2. Core Equations (Formula Audit)
            1. **Elastic Volume:**  
               `New Volume = Base Volume × [1 + ε × ((Net Price − Base MRP) / Base MRP)]`
            2. **Net Revenue (Post-RTO):**  
               `Net Revenue = Net Realized Price × Gross Orders × (1 − Return Rate)`
            3. **Pre-Marketing Contribution Margin (CM2):**  
               `CM2 = Net Revenue − (Unit COGS × Retained) − (Var Cost × Gross) − (0.85 × Var Cost × Returns)`
            4. **Break-Even Retained Units:**  
               `Break-Even = (Fixed Overhead + Marketing Spend) / CM2 per Retained Unit`
            """
        )

    with c_right:
        base_sc_row = scenario_df.loc[scenario_df["Scenario"] == "Base Case"].iloc[0]
        base_margin = float(base_sc_row["EBITDA Margin %"])
        opt_margin = float(sweet_spot["ebitda_margin_pct"])
        margin_lift_pp = opt_margin - base_margin
        base_ebitda = float(base_sc_row["EBITDA"])
        opt_ebitda = float(sweet_spot["ebitda"])
        ebitda_lift_pct = (
            ((opt_ebitda - base_ebitda) / abs(base_ebitda)) * 100.0
            if abs(base_ebitda) > 1e-6
            else 0.0
        )

        st.markdown("#### 3. Resume-Ready Impact Bullets (Live Calibrated)")
        resume_text = (
            f"• Built an interactive AI Pricing & Profitability Simulator (Python, Streamlit, Plotly) modeling price elasticity (ε={inputs.elasticity:.1f}), "
            f"RTO logistics drag, and unit economics across 3 commercial scenarios, identifying a pricing sweet spot that lifted projected EBITDA margin by "
            f"{margin_lift_pp:+.1f} percentage points ({ebitda_lift_pct:+.0f}% EBITDA growth).\n"
            f"• Integrated a Gemini-powered strategy engine with automated margin-leakage guardrails and a natural-language What-If parser to translate "
            f"live P&L simulation JSON into quantified executive pricing recommendations."
        )
        st.code(resume_text, language="markdown")

        st.markdown("#### 4. Full P&L Comparison (Base Case vs. Current vs. Sweet Spot)")
        opt_inputs = SimulationInputs(
            **{
                **inputs.to_dict(),
                "price_change_pct": float(sweet_spot["price_change_pct"]),
                "discount_pct": float(sweet_spot["discount_pct"]),
            }
        )
        base_inputs = SimulationInputs(
            **{
                **inputs.to_dict(),
                "price_change_pct": 0.0,
                "discount_pct": 15.0,
                "return_rto_rate_pct": 18.0,
            }
        )
        base_out = run_simulation(base_inputs)
        opt_out = run_simulation(opt_inputs)

        pnl_rows = [
            ("GMV (at Adjusted MRP)", base_out.gross_merchandise_value, outputs.gross_merchandise_value, opt_out.gross_merchandise_value),
            ("(-) Discount Leakage", -base_out.discount_leakage, -outputs.discount_leakage, -opt_out.discount_leakage),
            ("(-) Returns / RTO Leakage", -base_out.return_revenue_leakage, -outputs.return_revenue_leakage, -opt_out.return_revenue_leakage),
            ("Net Revenue", base_out.total_revenue, outputs.total_revenue, opt_out.total_revenue),
            ("(-) COGS", -base_out.total_cogs, -outputs.total_cogs, -opt_out.total_cogs),
            ("Gross Profit", base_out.gross_profit, outputs.gross_profit, opt_out.gross_profit),
            ("(-) Fulfillment & Reverse Logistics", -base_out.total_variable_cost, -outputs.total_variable_cost, -opt_out.total_variable_cost),
            ("Contribution Profit (CM2)", base_out.contribution_profit_pre_mktg, outputs.contribution_profit_pre_mktg, opt_out.contribution_profit_pre_mktg),
            ("(-) Marketing / CAC Spend", -base_out.marketing_spend, -outputs.marketing_spend, -opt_out.marketing_spend),
            ("(-) Fixed Overhead", -base_out.fixed_costs, -outputs.fixed_costs, -opt_out.fixed_costs),
            ("EBITDA / Net Profit", base_out.ebitda, outputs.ebitda, opt_out.ebitda),
        ]
        pnl_df = pd.DataFrame(
            [
                {
                    "P&L Line Item": name,
                    "Base Case": format_currency(b, cur),
                    "Current Live": format_currency(c, cur),
                    "2D Sweet Spot": format_currency(o, cur),
                }
                for name, b, c, o in pnl_rows
            ]
        )
        st.dataframe(pnl_df, use_container_width=True, hide_index=True)
