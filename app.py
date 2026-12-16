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
    test_gemini_connection,
)
from analytics import (
    SCENARIO_PRESETS,
    apply_scenario_preset,
    build_12_month_projection,
    build_competitor_benchmark,
    build_scenario_comparison,
    build_sensitivity_grid,
    build_tornado_sensitivity,
    solve_goal_seek,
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
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
        color: #F8FAFC;
        padding: 1.25rem 1.55rem;
        border-radius: 14px;
        margin-bottom: 0.9rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
    }
    .hero-banner h1 {
        font-size: 1.55rem;
        font-weight: 750;
        margin: 0 0 0.25rem 0;
        color: #FFFFFF;
        letter-spacing: -0.01em;
    }
    .hero-banner p {
        margin: 0;
        color: #CBD5E1;
        font-size: 0.92rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        padding: 0.45rem 0.9rem;
        border-radius: 10px;
        font-size: 0.85rem;
        color: #F8FAFC;
        white-space: nowrap;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.6rem;
        transition: border-color 0.15s ease;
    }
    .kpi-card:hover {
        border-color: #93C5FD;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.4rem;
        margin-bottom: 0.2rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
    }
    .delta-pos {
        font-size: 0.74rem;
        font-weight: 600;
        color: #047857;
        background: #ECFDF5;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
    }
    .delta-neg {
        font-size: 0.74rem;
        font-weight: 600;
        color: #B91C1C;
        background: #FEF2F2;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
    }
    .delta-neu {
        font-size: 0.74rem;
        font-weight: 600;
        color: #475569;
        background: #F1F5F9;
        padding: 0.1rem 0.45rem;
        border-radius: 999px;
    }
    .kpi-value {
        font-size: 1.4rem;
        font-weight: 750;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.79rem;
        color: #475569;
        margin-top: 0.22rem;
    }
    .guardrail-strip {
        border-radius: 10px;
        padding: 0.65rem 1rem;
        margin: 0.25rem 0 0.75rem 0;
        border-left: 5px solid;
        font-size: 0.9rem;
    }
    .guardrail-critical {
        background: #FEF2F2;
        border-color: #DC2626;
        color: #7F1D1D;
    }
    .guardrail-warning {
        background: #FFFBEB;
        border-color: #D97706;
        color: #78350F;
    }
    .guardrail-healthy {
        background: #ECFDF5;
        border-color: #059669;
        color: #064E3B;
    }
    .verdict-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #2563EB;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.75rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.16rem 0.58rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
    }
    .sidebar-stat {
        font-size: 0.8rem;
        color: #334155;
        background: #F1F5F9;
        padding: 0.35rem 0.6rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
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
    if "pinned_scenarios" not in st.session_state:
        st.session_state["pinned_scenarios"] = []
    if "pin_name_input" not in st.session_state:
        st.session_state["pin_name_input"] = "Custom Strategy 1"


def _reset_currency_defaults() -> None:
    """Callback when currency changes or model is reset."""
    new_cur = st.session_state["currency"]
    defaults = SimulationInputs.default_for_currency(new_cur).to_dict()
    for key in INPUT_KEYS:
        if key != "currency":
            st.session_state[key] = defaults[key]
    st.session_state["what_if_result"] = None
    st.session_state["pinned_scenarios"] = []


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


def _apply_single_field_cb(field_name: str, value: float) -> None:
    st.session_state[field_name] = float(value)
    st.session_state["what_if_result"] = None


def _pin_current_strategy_cb() -> None:
    name = str(st.session_state.get("pin_name_input", "")).strip()
    pinned: list[dict[str, Any]] = st.session_state.get("pinned_scenarios", [])
    if not name:
        name = f"Snapshot {len(pinned) + 1}"
    # Replace if same name exists, else append (max 4 pinned)
    pinned = [p for p in pinned if p["name"] != name]
    pinned.append({"name": name, "inputs": _current_inputs().to_dict()})
    st.session_state["pinned_scenarios"] = pinned[-4:]
    st.session_state["pin_name_input"] = f"Custom Strategy {len(st.session_state['pinned_scenarios']) + 1}"


def _clear_pinned_cb() -> None:
    st.session_state["pinned_scenarios"] = []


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


def _set_what_if_example_cb(example: str) -> None:
    st.session_state["what_if_text"] = example


def _fmt_signed_currency(value: float, currency: str) -> str:
    formatted = format_currency(value, currency, compact=True)
    return f"+{formatted}" if value > 0 else formatted


def _render_kpi_card(
    col: Any,
    label: str,
    value: str,
    subtext: str,
    delta_text: str | None = None,
    delta_polarity: str = "neu",
) -> None:
    delta_html = ""
    if delta_text:
        cls = (
            "delta-pos"
            if delta_polarity == "pos"
            else ("delta-neg" if delta_polarity == "neg" else "delta-neu")
        )
        delta_html = f'<span class="{cls}">{delta_text}</span>'

    col.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <div class="kpi-label">{label}</div>
                {delta_html}
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_default_api_key() -> str:
    candidate_names = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "gemini_api_key")
    try:
        for name in candidate_names:
            secret_key = st.secrets.get(name, "")
            if secret_key:
                return str(secret_key).strip()
    except Exception:
        pass
    for name in candidate_names:
        env_key = os.environ.get(name, "")
        if env_key:
            return env_key.strip()
    return ""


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
        if not st.session_state.get("gemini_api_key"):
            st.session_state["gemini_api_key"] = _get_default_api_key()
        api_key_input = st.text_input(
            "Google Gemini API Key",
            key="gemini_api_key",
            type="password",
            help="Optional. Leave blank to use the built-in deterministic consulting engine & NLP parser.",
        )
        if st.button("🔌 Test Gemini Key", use_container_width=True):
            ok, msg = test_gemini_connection(api_key_input)
            if ok:
                st.success(msg)
            else:
                st.error(msg)
        st.caption(
            "Works out of the box without a key. For permanent hosting, add `GEMINI_API_KEY` in Streamlit App Settings → Secrets."
        )

    st.divider()
    st.markdown("### 1. Pricing & Demand")
    live_realized_preview = (
        float(st.session_state["base_mrp"])
        * (1.0 + float(st.session_state["price_change_pct"]) / 100.0)
        * (1.0 - float(st.session_state["discount_pct"]) / 100.0)
    )
    st.markdown(
        f"<div class='sidebar-stat'>Net Realized Price: <strong>{format_currency(live_realized_preview, cur)}</strong></div>",
        unsafe_allow_html=True,
    )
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
base_case_inputs = apply_scenario_preset(inputs, "Base Case")
base_case_out = run_simulation(base_case_inputs)

sensitivity = build_sensitivity_grid(inputs)
sweet_spot = sensitivity["sweet_spot"]
benchmark = build_competitor_benchmark(inputs, outputs)
alerts = evaluate_margin_leakage_alerts(inputs, outputs, benchmark)
pinned_list = st.session_state.get("pinned_scenarios", [])
scenario_df = build_scenario_comparison(inputs, pinned_scenarios=pinned_list)
tornado_df = build_tornado_sensitivity(inputs)
projection_df = build_12_month_projection(inputs)
cache_sig = json.dumps(inputs.to_dict(), sort_keys=True) + "|" + str(bool(api_key_input.strip())) + "|" + str(hash(api_key_input.strip()))
verdict_cache: dict[str, dict[str, Any]] = st.session_state.setdefault("_verdict_cache", {})
if cache_sig in verdict_cache:
    verdict = verdict_cache[cache_sig]
else:
    verdict = generate_executive_recommendation(
        inputs=inputs,
        outputs=outputs,
        sweet_spot=sweet_spot,
        alerts=alerts,
        api_key=api_key_input,
    )
    if "Live API" in verdict["source"] or not api_key_input.strip():
        verdict_cache.clear()
        verdict_cache[cache_sig] = verdict

# -------------------- HERO HEADER & PRESET BUTTONS --------------------
status_badge = (
    "🟢 Profitable"
    if outputs.ebitda > 0 and outputs.contribution_margin_per_unit > 0
    else ("🟡 Margin Tight" if outputs.ebitda >= 0 else "🔴 Loss-Making")
)
gap_to_sweet = sweet_spot["ebitda"] - outputs.ebitda
gap_text = (
    f"Sweet Spot Upside: +{format_currency(gap_to_sweet, cur, compact=True)}/mo"
    if gap_to_sweet > 100
    else "At Optimal Profit Sweet Spot 🎯"
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <h1>📊 AI Pricing & Profitability Simulator — D2C Apparel Strategy</h1>
            <p>
                Interactive unit-economics, elasticity, Tornado sensitivity & AI advisory workbench.
                Model how pricing power, promos, and RTO drag reshape EBITDA in real time.
            </p>
        </div>
        <div class="hero-pill">
            <strong>{status_badge}</strong> &nbsp;|&nbsp; {outputs.ebitda_margin_pct:.1f}% EBITDA<br/>
            <span style="font-size:0.78rem; color:#E2E8F0;">{gap_text}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

p_col1, p_col2, p_col3, p_col4, p_col5, p_col6 = st.columns([1.1, 1.15, 1.25, 1.5, 1.1, 0.9])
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
    "💎 Premium Tier",
    use_container_width=True,
    on_click=_apply_preset_cb,
    args=("Premium Positioning",),
)
p_col4.button(
    f"🎯 Sweet Spot ({sweet_spot['price_change_pct']:+.0f}% / {sweet_spot['discount_pct']:.0f}% off)",
    type="primary",
    use_container_width=True,
    on_click=_apply_sweet_spot_cb,
    args=(sweet_spot["price_change_pct"], sweet_spot["discount_pct"]),
)
with p_col5:
    with st.popover(f"📍 Pin ({len(pinned_list)})", use_container_width=True):
        st.caption("Save your current sliders to compare side-by-side in Tab 2.")
        st.text_input("Snapshot Name", key="pin_name_input")
        pc_1, pc_2 = st.columns(2)
        pc_1.button("Save Pin", use_container_width=True, on_click=_pin_current_strategy_cb)
        pc_2.button("Clear All", use_container_width=True, on_click=_clear_pinned_cb)
p_col6.button(
    "↺ Reset",
    use_container_width=True,
    on_click=_reset_currency_defaults,
)

# -------------------- NATURAL LANGUAGE WHAT-IF BAR --------------------
with st.container(border=True):
    wf_c1, wf_c2 = st.columns([4.6, 1.2])
    wf_c1.text_input(
        "💬 Natural Language 'What-If' Bar",
        key="what_if_text",
        placeholder="Ask e.g.: What happens if COGS rises 12% and I run a 15% festive sale?",
    )
    wf_c2.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
    wf_c2.button(
        "Simulate What-If",
        use_container_width=True,
        on_click=_apply_what_if_cb,
    )

    ex_cols = st.columns(3)
    examples = [
        ("🎉 Festive Sale + 12% COGS Spike", "What happens if COGS rises 12% and I run a 15% festive sale?"),
        ("💎 +10% Price, 5% Cap, 14% RTO", "Raise price 10%, cut discount to 5%, and return rate drops to 14%"),
        ("📈 +20% Ads, +15% Freight, ε = -1.5", "Marketing spend increases 20%, shipping rises 15%, elasticity -1.5"),
    ]
    for idx, (label, ex_text) in enumerate(examples):
        ex_cols[idx].button(
            label,
            key=f"ex_btn_{idx}",
            use_container_width=True,
            on_click=_set_what_if_example_cb,
            args=(ex_text,),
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

# -------------------- LIVE KPI STRIP WITH BASE CASE DELTAS --------------------
ebitda_delta_vs_base = outputs.ebitda - base_case_out.ebitda
rev_delta_vs_base = outputs.total_revenue - base_case_out.total_revenue
vol_delta_vs_base = outputs.net_retained_units - base_case_out.net_retained_units
gm_delta_pp = outputs.gross_margin_pct - base_case_out.gross_margin_pct
cm_delta = outputs.contribution_margin_per_unit - base_case_out.contribution_margin_per_unit
price_delta_vs_base = outputs.net_realized_price - base_case_out.net_realized_price
ebitda_margin_bps = (outputs.ebitda_margin_pct - base_case_out.ebitda_margin_pct) * 100.0


def _pol(val: float) -> str:
    if abs(val) < 1e-3:
        return "neu"
    return "pos" if val > 0 else "neg"


k1, k2, k3, k4 = st.columns(4)
_render_kpi_card(
    k1,
    "Net Realized Price",
    format_currency(outputs.net_realized_price, cur),
    f"Adj. MRP {format_currency(outputs.adjusted_mrp, cur)} • {inputs.discount_pct:.0f}% off",
    delta_text=f"{_fmt_signed_currency(price_delta_vs_base, cur)} vs Base" if abs(price_delta_vs_base) >= 1 else "At Base",
    delta_polarity=_pol(price_delta_vs_base),
)
_render_kpi_card(
    k2,
    "Retained Volume",
    f"{outputs.net_retained_units:,.0f} units",
    f"{outputs.projected_gross_volume:,.0f} gross orders • {outputs.returned_units:,.0f} returns/RTO",
    delta_text=f"{vol_delta_vs_base:+,.0f} vs Base" if abs(vol_delta_vs_base) >= 1 else "At Base",
    delta_polarity=_pol(vol_delta_vs_base),
)
_render_kpi_card(
    k3,
    "Gross Margin %",
    f"{outputs.gross_margin_pct:.1f}%",
    f"Gross Profit {format_currency(outputs.gross_profit, cur, compact=True)} • COGS {format_currency(inputs.unit_cogs, cur)}/u",
    delta_text=f"{gm_delta_pp:+.1f} pp vs Base" if abs(gm_delta_pp) >= 0.05 else "At Base",
    delta_polarity=_pol(gm_delta_pp),
)
_render_kpi_card(
    k4,
    "Contribution Margin / Unit",
    format_currency(outputs.contribution_margin_per_unit, cur),
    f"CM2 Margin {outputs.contribution_margin_pct:.1f}% (pre-marketing)",
    delta_text=f"{_fmt_signed_currency(cm_delta, cur)} vs Base" if abs(cm_delta) >= 1 else "At Base",
    delta_polarity=_pol(cm_delta),
)

k5, k6, k7, k8 = st.columns(4)
_render_kpi_card(
    k5,
    "Total Net Revenue",
    format_currency(outputs.total_revenue, cur, compact=True),
    f"GMV {format_currency(outputs.gross_merchandise_value, cur, compact=True)} before promo & RTO",
    delta_text=f"{_fmt_signed_currency(rev_delta_vs_base, cur)} vs Base" if abs(rev_delta_vs_base) >= 1 else "At Base",
    delta_polarity=_pol(rev_delta_vs_base),
)
_render_kpi_card(
    k6,
    "EBITDA / Net Profit",
    format_currency(outputs.ebitda, cur, compact=True),
    f"EBITDA Margin: {outputs.ebitda_margin_pct:.1f}%",
    delta_text=f"{_fmt_signed_currency(ebitda_delta_vs_base, cur)} ({ebitda_margin_bps:+.0f} bps)"
    if abs(ebitda_delta_vs_base) >= 1
    else "At Base",
    delta_polarity=_pol(ebitda_delta_vs_base),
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
be_ok = (
    outputs.break_even_gross_orders is not None
    and outputs.break_even_gross_orders <= inputs.market_capacity
)
_render_kpi_card(
    k7,
    "Break-Even Volume",
    be_val,
    be_sub,
    delta_text="Within Cap" if be_ok else "Exceeds Cap",
    delta_polarity="pos" if be_ok else "neg",
)
ltv_val = f"{outputs.ltv_to_cac_ratio:.2f}x" if outputs.ltv_to_cac_ratio is not None else "N/A"
cac_sub = (
    f"Blended CAC {format_currency(outputs.blended_cac_per_retained_order, cur)} • {outputs.expected_orders_per_customer:.2f}x orders/cust"
    if outputs.blended_cac_per_retained_order is not None
    else "Set volume > 0"
)
ltv_pol = (
    "pos"
    if (outputs.ltv_to_cac_ratio or 0) >= 3.0
    else ("neu" if (outputs.ltv_to_cac_ratio or 0) >= 2.5 else "neg")
)
_render_kpi_card(
    k8,
    "12-Mo LTV : CAC",
    ltv_val,
    cac_sub,
    delta_text="Target ≥ 3.0x",
    delta_polarity=ltv_pol,
)

# -------------------- COMPACT GUARDRAIL HEALTH STRIP --------------------
crit_count = sum(1 for a in alerts if a["severity"] == "critical")
warn_count = sum(1 for a in alerts if a["severity"] == "warning")
top_alert = alerts[0]
strip_cls = (
    "guardrail-critical"
    if crit_count > 0
    else ("guardrail-warning" if warn_count > 0 else "guardrail-healthy")
)
strip_summary = (
    f"🚨 {crit_count} Critical • ⚠️ {warn_count} Warning"
    if (crit_count + warn_count) > 0
    else "✅ All Commercial Guardrails Passing"
)
st.markdown(
    f"""
    <div class="guardrail-strip {strip_cls}">
        <strong>{strip_summary}</strong> &nbsp;|&nbsp;
        <strong>Top Signal:</strong> {top_alert['title']} (<code>{top_alert['metric']}</code>) — {top_alert['detail']}
    </div>
    """,
    unsafe_allow_html=True,
)
if len(alerts) > 1:
    with st.expander(f"View All {len(alerts)} Margin-Leakage Diagnostics", expanded=False):
        for a in alerts:
            icon = "🚨" if a["severity"] == "critical" else ("⚠️" if a["severity"] == "warning" else "✅")
            st.markdown(f"- {icon} **{a['title']}** (`{a['metric']}`): {a['detail']}")

# -------------------- MAIN ANALYTICAL TABS --------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🤖 P&L Waterfall, AI Advisor & Goal Seek",
        "📊 Scenarios, 12-Mo Trajectory & Competitors",
        "🔥 2D Heatmap, Tornado & Elasticity",
        "📑 Consulting Case Study & Proof of Work",
    ]
)

# ==================== TAB 1: WATERFALL, AI ADVISOR & GOAL SEEK ====================
with tab1:
    col_wf, col_ai = st.columns([1.22, 1.0])

    with col_wf:
        st.subheader("Monthly P&L Bridge (GMV → EBITDA)")
        wf_labels = [
            "GMV (MRP)",
            "Discount Leakage",
            "Returns / RTO",
            "Net Revenue",
            "Unit COGS",
            "Logistics & Fees",
            "Marketing / CAC",
            "Fixed Overhead",
            "EBITDA",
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
            height=410,
            margin=dict(t=28, b=20, l=15, r=15),
            yaxis_title=f"Monthly Amount ({cur})",
            xaxis_tickangle=-20,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            showlegend=False,
        )
        st.plotly_chart(fig_wf, use_container_width=True)

        # Unit Economics Stack per Retained Order
        if outputs.net_retained_units > 0:
            st.markdown("##### Per-Retained-Order Unit Economics Split")
            u_cogs = inputs.unit_cogs
            u_log = outputs.total_variable_cost / outputs.net_retained_units
            u_mktg = outputs.marketing_spend / outputs.net_retained_units
            u_fix = outputs.fixed_costs / outputs.net_retained_units
            u_prof = outputs.ebitda / outputs.net_retained_units

            fig_unit = go.Figure()
            for name, val, color in [
                ("Unit COGS", u_cogs, "#64748B"),
                ("Logistics + RTO", u_log, "#F59E0B"),
                ("Marketing / CAC", u_mktg, "#8B5CF6"),
                ("Fixed Overhead", u_fix, "#3B82F6"),
                ("Net Profit / Unit", u_prof, "#059669" if u_prof >= 0 else "#DC2626"),
            ]:
                fig_unit.add_trace(
                    go.Bar(
                        name=name,
                        y=["Unit Split"],
                        x=[val],
                        orientation="h",
                        marker_color=color,
                        text=[f"{name}: {format_currency(val, cur)}"],
                        hovertemplate=f"{name}: {format_currency(val, cur)}<extra></extra>",
                    )
                )
            fig_unit.update_layout(
                barmode="relative",
                height=145,
                margin=dict(t=10, b=20, l=10, r=10),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                xaxis_title=f"Per Retained Unit Breakdown ({cur}) vs Realized Price {format_currency(outputs.net_realized_price, cur)}",
                yaxis_visible=False,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_unit, use_container_width=True)

    with col_ai:
        st.subheader("AI Commercial Strategy Verdict")
        st.markdown(
            f"""
            <div class="verdict-card">
                <span class="badge-pill">{verdict['source']}</span>
                <h4 style="margin:0.55rem 0 0.25rem 0; color:#0F172A;">{verdict['headline']}</h4>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for idx, bullet in enumerate(verdict["bullets"], start=1):
            st.markdown(f"**{idx}.** {bullet}")

        dl1, dl2 = st.columns(2)
        memo_md = generate_executive_memo_markdown(
            inputs=inputs,
            outputs=outputs,
            sweet_spot=sweet_spot,
            verdict=verdict,
            alerts=alerts,
        )
        dl1.download_button(
            label="📥 Executive Memo (.md)",
            data=memo_md,
            file_name="d2c_pricing_executive_memo.md",
            mime="text/markdown",
            use_container_width=True,
        )
        dl2.download_button(
            label="📊 Scenario Data (.csv)",
            data=scenario_df.to_csv(index=False),
            file_name="d2c_scenario_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # Target EBITDA Goal Seek Solver
        with st.container(border=True):
            st.markdown("##### 🎯 Target EBITDA Goal Seek")
            default_goal = max(
                float(round(outputs.ebitda * 1.25, -3)),
                float(round(sweet_spot["ebitda"] * 0.9, -3)),
            )
            target_ebitda = st.number_input(
                f"Desired Monthly EBITDA ({cur})",
                value=float(default_goal),
                step=float(50000.0 if cur == "INR" else 2000.0),
            )
            goal_solutions = solve_goal_seek(inputs, target_ebitda)
            for g_idx, sol in enumerate(goal_solutions):
                g_c1, g_c2 = st.columns([3.3, 1.0])
                if sol["achievable"]:
                    g_c1.markdown(
                        f"✅ **{sol['lever']}:** {sol['summary']} "
                        f"*(hits {format_currency(sol['resulting_ebitda'], cur, compact=True)} / {sol['resulting_margin_pct']:.1f}%)*"
                    )
                    g_c2.button(
                        "Apply",
                        key=f"goal_apply_{g_idx}",
                        use_container_width=True,
                        on_click=_apply_single_field_cb,
                        args=(sol["field"], sol["required_value"]),
                    )
                else:
                    g_c1.caption(f"⚪ **{sol['lever']}:** {sol['summary']}")

        with st.expander("🔍 Inspect Live Simulation JSON (Sent to LLM)", expanded=False):
            st.code(json.dumps(verdict["payload"], indent=2), language="json")


# ==================== TAB 2: SCENARIOS, 12-MO TRAJECTORY & BENCHMARKS ====================
with tab2:
    st.subheader("Commercial Scenarios & Pinned Strategies")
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
        lambda x: _fmt_signed_currency(x, cur)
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
            title="Monthly Revenue vs. EBITDA by Strategy",
            barmode="group",
            height=400,
            yaxis_title=f"Monthly Amount ({cur})",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with sc_col2:
        fig_proj = go.Figure()
        palette = {
            "Base Case": "#64748B",
            "Volume Push": "#DC2626",
            "Premium Positioning": "#059669",
            "Current Live": "#2563EB",
        }
        for sc_name in ["Base Case", "Volume Push", "Premium Positioning", "Current Live"]:
            sub = projection_df[projection_df["Scenario"] == sc_name]
            fig_proj.add_trace(
                go.Scatter(
                    x=sub["Month"],
                    y=sub["Cumulative EBITDA"],
                    name=sc_name,
                    mode="lines+markers",
                    line=dict(
                        color=palette[sc_name],
                        width=3 if sc_name in ("Premium Positioning", "Current Live") else 2,
                        dash="dot" if sc_name == "Base Case" else "solid",
                    ),
                )
            )
        fig_proj.update_layout(
            title="12-Month Cumulative EBITDA Trajectory (Repeat-Cohort Compounding)",
            height=400,
            yaxis_title=f"Cumulative EBITDA ({cur})",
            hovermode="x unified",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_proj, use_container_width=True)

    # Competitor Benchmark Bar (Full Width for Clean Labels)
    bm_df = benchmark["df"]
    bar_colors = ["#2563EB" if is_sim else "#CBD5E1" for is_sim in bm_df["IsSimulated"]]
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
        title=f"Competitor Price Benchmark — {benchmark['positioning']} (Price Index: {benchmark['price_index_vs_median']:.0f})",
        height=320,
        xaxis_title=f"Selling Price ({cur})",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=20, r=50, t=55, b=30),
    )
    st.plotly_chart(fig_bm, use_container_width=True)


# ==================== TAB 3: 2D HEATMAP, TORNADO & ELASTICITY ====================
with tab3:
    hm_c1, hm_c2 = st.columns([2.1, 1.1])
    with hm_c1:
        heatmap_metric = st.radio(
            "Heatmap Metric",
            options=["EBITDA / Net Profit", "EBITDA Margin %", "Total Revenue"],
            horizontal=True,
        )
    with hm_c2:
        st.success(
            f"**2D Sweet Spot:** `{sweet_spot['price_change_pct']:+.0f}%` Price | "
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
        title=f"2D Sensitivity Matrix: Price Change (-20%..+20%) vs. Discount % (0%..30%) — {heatmap_metric}",
        xaxis_title="Promotional Discount %",
        yaxis_title="Strategic Price Change %",
        height=450,
        margin=dict(t=50, b=35, l=60, r=20),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        fig_tornado = go.Figure()
        fig_tornado.add_trace(
            go.Bar(
                name="Adverse Shock (EBITDA Δ)",
                y=tornado_df["Lever"],
                x=tornado_df["Downside Δ"],
                orientation="h",
                marker_color="#EF4444",
                text=[_fmt_signed_currency(v, cur) for v in tornado_df["Downside Δ"]],
                textposition="auto",
                customdata=tornado_df["Driver Note"],
                hovertemplate="%{y}<br>%{customdata}<br>Impact: %{text}<extra></extra>",
            )
        )
        fig_tornado.add_trace(
            go.Bar(
                name="Favorable Shock (EBITDA Δ)",
                y=tornado_df["Lever"],
                x=tornado_df["Upside Δ"],
                orientation="h",
                marker_color="#059669",
                text=[_fmt_signed_currency(v, cur) for v in tornado_df["Upside Δ"]],
                textposition="auto",
                customdata=tornado_df["Driver Note"],
                hovertemplate="%{y}<br>%{customdata}<br>Impact: %{text}<extra></extra>",
            )
        )
        fig_tornado.add_vline(x=0, line_color="#0F172A", line_width=1.5)
        fig_tornado.update_layout(
            title="Tornado Sensitivity: Which Lever Moves EBITDA Most?",
            barmode="overlay",
            height=380,
            xaxis_title=f"Monthly EBITDA Change ({cur})",
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=10, r=20, t=55, b=30),
        )
        st.plotly_chart(fig_tornado, use_container_width=True)

    with t_col2:
        p_range = np.linspace(-20, 20, 21)
        curve_rev, curve_ebitda = [], []
        for pc in p_range:
            c_in = SimulationInputs(**{**inputs.to_dict(), "price_change_pct": float(pc)})
            c_out = run_simulation(c_in)
            curve_rev.append(c_out.total_revenue)
            curve_ebitda.append(c_out.ebitda)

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
            title=f"Elasticity Tradeoff (at {inputs.discount_pct:.0f}% discount, ε = {inputs.elasticity:.2f})",
            xaxis_title="Strategic Price Change (%)",
            yaxis=dict(title=f"EBITDA ({cur})"),
            yaxis2=dict(title=f"Total Revenue ({cur})", overlaying="y", side="right"),
            height=380,
            hovermode="x unified",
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
            - **Answer:** Shift from promo-led volume chasing toward margin-accretive price realization anchored by the 2D sensitivity sweet spot, Tornado lever prioritization, and RTO reduction.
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
            f"RTO logistics drag, Tornado sensitivity, and Target EBITDA Goal Seek across 3 commercial scenarios, identifying a pricing sweet spot that lifted "
            f"projected EBITDA margin by {margin_lift_pp:+.1f} percentage points ({ebitda_lift_pct:+.0f}% EBITDA growth).\n"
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
        opt_out = run_simulation(opt_inputs)

        pnl_rows = [
            ("GMV (at Adjusted MRP)", base_case_out.gross_merchandise_value, outputs.gross_merchandise_value, opt_out.gross_merchandise_value),
            ("(-) Discount Leakage", -base_case_out.discount_leakage, -outputs.discount_leakage, -opt_out.discount_leakage),
            ("(-) Returns / RTO Leakage", -base_case_out.return_revenue_leakage, -outputs.return_revenue_leakage, -opt_out.return_revenue_leakage),
            ("Net Revenue", base_case_out.total_revenue, outputs.total_revenue, opt_out.total_revenue),
            ("(-) COGS", -base_case_out.total_cogs, -outputs.total_cogs, -opt_out.total_cogs),
            ("Gross Profit", base_case_out.gross_profit, outputs.gross_profit, opt_out.gross_profit),
            ("(-) Fulfillment & Reverse Logistics", -base_case_out.total_variable_cost, -outputs.total_variable_cost, -opt_out.total_variable_cost),
            ("Contribution Profit (CM2)", base_case_out.contribution_profit_pre_mktg, outputs.contribution_profit_pre_mktg, opt_out.contribution_profit_pre_mktg),
            ("(-) Marketing / CAC Spend", -base_case_out.marketing_spend, -outputs.marketing_spend, -opt_out.marketing_spend),
            ("(-) Fixed Overhead", -base_case_out.fixed_costs, -outputs.fixed_costs, -opt_out.fixed_costs),
            ("EBITDA / Net Profit", base_case_out.ebitda, outputs.ebitda, opt_out.ebitda),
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
