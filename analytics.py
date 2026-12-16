"""Scenario modeling, 2D sensitivity heatmap, and competitive benchmarking."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from engine import (
    CURRENCY_CONFIG,
    SimulationInputs,
    SimulationOutputs,
    run_simulation,
)


SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Base Case": {
        "tag": "Current Baseline",
        "description": "Status quo list price with standard 15% sitewide promotional discounting.",
        "price_change_pct": 0.0,
        "discount_pct": 15.0,
        "return_rto_rate_pct": 18.0,
    },
    "Volume Push": {
        "tag": "Promo-Led Growth",
        "description": "Aggressive discounting (28% off + 5% price cut) to chase top-line volume.",
        "price_change_pct": -5.0,
        "discount_pct": 28.0,
        "return_rto_rate_pct": 20.0,  # Promo buyers typically exhibit slightly higher RTO/returns
    },
    "Premium Positioning": {
        "tag": "Margin Expansion",
        "description": "Brand-led +10% MRP lift with strict 5% promo cap to protect unit economics.",
        "price_change_pct": 10.0,
        "discount_pct": 5.0,
        "return_rto_rate_pct": 15.0,  # Higher-intent full-price shoppers return slightly less
    },
}


def apply_scenario_preset(inputs: SimulationInputs, preset_name: str) -> SimulationInputs:
    """Return a copy of inputs updated with the named commercial preset."""
    preset = SCENARIO_PRESETS[preset_name]
    return replace(
        inputs,
        price_change_pct=preset["price_change_pct"],
        discount_pct=preset["discount_pct"],
        return_rto_rate_pct=preset["return_rto_rate_pct"],
    )


def build_scenario_comparison(
    inputs: SimulationInputs,
    pinned_scenarios: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Evaluate Base Case, Volume Push, Premium Positioning, Current Live, and Pinned Snapshots."""
    rows: list[dict[str, Any]] = []
    scenarios: list[tuple[str, SimulationInputs]] = [
        (name, apply_scenario_preset(inputs, name)) for name in SCENARIO_PRESETS
    ]
    scenarios.append(("Current Live", inputs))
    if pinned_scenarios:
        for pin in pinned_scenarios:
            pin_inputs = SimulationInputs(**pin["inputs"])
            scenarios.append((f"📌 {pin['name']}", pin_inputs))

    base_out: SimulationOutputs | None = None
    for name, sc_inputs in scenarios:
        out = run_simulation(sc_inputs)
        if name == "Base Case":
            base_out = out
        rows.append(
            {
                "Scenario": name,
                "Price Change %": sc_inputs.price_change_pct,
                "Discount %": sc_inputs.discount_pct,
                "Return / RTO %": sc_inputs.return_rto_rate_pct,
                "Net Realized Price": out.net_realized_price,
                "Gross Orders": out.projected_gross_volume,
                "Retained Units": out.net_retained_units,
                "Total Revenue": out.total_revenue,
                "Gross Margin %": out.gross_margin_pct,
                "CM / Unit": out.contribution_margin_per_unit,
                "EBITDA": out.ebitda,
                "EBITDA Margin %": out.ebitda_margin_pct,
                "Break-Even Retained": out.break_even_retained_units,
                "LTV : CAC": out.ltv_to_cac_ratio,
            }
        )

    df = pd.DataFrame(rows)
    if base_out is not None:
        df["EBITDA vs Base"] = df["EBITDA"] - base_out.ebitda
        df["EBITDA Margin Δ (bps)"] = (df["EBITDA Margin %"] - base_out.ebitda_margin_pct) * 100.0
    return df


def build_sensitivity_grid(
    inputs: SimulationInputs,
    price_changes: list[int] | None = None,
    discounts: list[int] | None = None,
) -> dict[str, Any]:
    """Generate a 2D sensitivity matrix across Price Change (-20%..+20%) vs Discount (0%..30%).

    Returns matrices for EBITDA, EBITDA Margin %, and Total Revenue, plus the exact
    profit-maximizing sweet spot.
    """
    if price_changes is None:
        price_changes = list(range(-20, 25, 5))  # [-20, -15, -10, -5, 0, 5, 10, 15, 20]
    if discounts is None:
        discounts = list(range(0, 35, 5))  # [0, 5, 10, 15, 20, 25, 30]

    n_rows = len(price_changes)
    n_cols = len(discounts)

    ebitda_matrix = np.zeros((n_rows, n_cols), dtype=float)
    margin_matrix = np.zeros((n_rows, n_cols), dtype=float)
    revenue_matrix = np.zeros((n_rows, n_cols), dtype=float)
    retained_matrix = np.zeros((n_rows, n_cols), dtype=float)

    best_ebitda = float("-inf")
    best_point: dict[str, Any] = {}

    for r_idx, p_chg in enumerate(price_changes):
        for c_idx, disc in enumerate(discounts):
            cell_inputs = replace(
                inputs,
                price_change_pct=float(p_chg),
                discount_pct=float(disc),
            )
            cell_out = run_simulation(cell_inputs)
            ebitda_matrix[r_idx, c_idx] = cell_out.ebitda
            margin_matrix[r_idx, c_idx] = cell_out.ebitda_margin_pct
            revenue_matrix[r_idx, c_idx] = cell_out.total_revenue
            retained_matrix[r_idx, c_idx] = cell_out.net_retained_units

            if cell_out.ebitda > best_ebitda:
                best_ebitda = cell_out.ebitda
                best_point = {
                    "price_change_pct": float(p_chg),
                    "discount_pct": float(disc),
                    "ebitda": cell_out.ebitda,
                    "ebitda_margin_pct": cell_out.ebitda_margin_pct,
                    "total_revenue": cell_out.total_revenue,
                    "net_realized_price": cell_out.net_realized_price,
                    "net_retained_units": cell_out.net_retained_units,
                    "row_idx": r_idx,
                    "col_idx": c_idx,
                }

    return {
        "price_changes": price_changes,
        "discounts": discounts,
        "ebitda_matrix": ebitda_matrix,
        "margin_matrix": margin_matrix,
        "revenue_matrix": revenue_matrix,
        "retained_matrix": retained_matrix,
        "sweet_spot": best_point,
    }


def build_competitor_benchmark(
    inputs: SimulationInputs,
    outputs: SimulationOutputs,
) -> dict[str, Any]:
    """Compare simulated net realized price against 4 category peers."""
    cfg = CURRENCY_CONFIG.get(inputs.currency, CURRENCY_CONFIG["INR"])
    peers = cfg["competitors"]
    peer_prices = [p["price"] for p in peers]
    category_median = float(np.median(peer_prices))
    max_peer_price = max(peer_prices)
    min_peer_price = min(peer_prices)

    sim_price = outputs.net_realized_price
    price_index_vs_median = (sim_price / category_median * 100.0) if category_median > 0 else 100.0

    if sim_price > max_peer_price * 1.05:
        positioning = "Overpriced Risk — Above Highest Peer"
        status = "warning"
    elif sim_price >= category_median * 1.15:
        positioning = "Premium Tier — Requires Brand Proof"
        status = "info"
    elif sim_price >= category_median * 0.85:
        positioning = "Competitive Core — Well Aligned"
        status = "healthy"
    elif sim_price >= min_peer_price * 0.9:
        positioning = "Value Challenger — Margin Watch"
        status = "info"
    else:
        positioning = "Deep Discount Floor — Brand Dilution Risk"
        status = "warning"

    rows = [
        {
            "Brand": p["name"],
            "Price": p["price"],
            "Tier": p["tier"],
            "IsSimulated": False,
        }
        for p in peers
    ]
    rows.append(
        {
            "Brand": "Your Brand (Net Realized)",
            "Price": round(sim_price, 2),
            "Tier": "Simulated Strategy",
            "IsSimulated": True,
        }
    )
    df = pd.DataFrame(rows).sort_values("Price", ascending=True).reset_index(drop=True)

    return {
        "df": df,
        "category_median": category_median,
        "price_index_vs_median": price_index_vs_median,
        "positioning": positioning,
        "status": status,
    }


def build_tornado_sensitivity(inputs: SimulationInputs) -> pd.DataFrame:
    """Compute one-at-a-time EBITDA sensitivity across key commercial levers (Tornado Chart)."""
    base_ebitda = run_simulation(inputs).ebitda

    specs: list[tuple[str, str, SimulationInputs, SimulationInputs]] = [
        (
            "List Price (±5 pp)",
            "Elasticity-adjusted pricing power",
            replace(inputs, price_change_pct=inputs.price_change_pct + 5.0),
            replace(inputs, price_change_pct=inputs.price_change_pct - 5.0),
        ),
        (
            "Discount Depth (±5 pp)",
            "Promo reduction vs. deeper markdown",
            replace(inputs, discount_pct=max(0.0, inputs.discount_pct - 5.0)),
            replace(inputs, discount_pct=min(40.0, inputs.discount_pct + 5.0)),
        ),
        (
            "Return / RTO Rate (±5 pp)",
            "RTO reduction vs. higher returns",
            replace(inputs, return_rto_rate_pct=max(0.0, inputs.return_rto_rate_pct - 5.0)),
            replace(inputs, return_rto_rate_pct=min(45.0, inputs.return_rto_rate_pct + 5.0)),
        ),
        (
            "Unit COGS (±10%)",
            "Sourcing savings vs. raw material inflation",
            replace(inputs, unit_cogs=inputs.unit_cogs * 0.90),
            replace(inputs, unit_cogs=inputs.unit_cogs * 1.10),
        ),
        (
            "Fulfillment & Fees (±15%)",
            "Logistics efficiency vs. freight inflation",
            replace(inputs, variable_cost_per_unit=inputs.variable_cost_per_unit * 0.85),
            replace(inputs, variable_cost_per_unit=inputs.variable_cost_per_unit * 1.15),
        ),
        (
            "Marketing / CAC Spend (±15%)",
            "Ad efficiency vs. CAC inflation",
            replace(inputs, marketing_spend=inputs.marketing_spend * 0.85),
            replace(inputs, marketing_spend=inputs.marketing_spend * 1.15),
        ),
        (
            "Baseline Demand (±10%)",
            "Organic brand pull / traffic swing",
            replace(inputs, base_volume=int(round(inputs.base_volume * 1.10))),
            replace(inputs, base_volume=max(100, int(round(inputs.base_volume * 0.90)))),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for label, note, fav_in, adv_in in specs:
        fav_ebitda = run_simulation(fav_in).ebitda
        adv_ebitda = run_simulation(adv_in).ebitda
        fav_delta = fav_ebitda - base_ebitda
        adv_delta = adv_ebitda - base_ebitda
        low_delta = min(fav_delta, adv_delta)
        high_delta = max(fav_delta, adv_delta)
        rows.append(
            {
                "Lever": label,
                "Driver Note": note,
                "Downside Δ": low_delta,
                "Upside Δ": high_delta,
                "Total Swing": high_delta - low_delta,
            }
        )

    return pd.DataFrame(rows).sort_values("Total Swing", ascending=True).reset_index(drop=True)


def solve_goal_seek(inputs: SimulationInputs, target_ebitda: float) -> list[dict[str, Any]]:
    """Find single-lever adjustments that achieve the user's target monthly EBITDA."""
    results: list[dict[str, Any]] = []

    # 1. Discount % solver (0% to 40% in 0.5% steps)
    disc_candidates = []
    for d in np.arange(0.0, 40.5, 0.5):
        out = run_simulation(replace(inputs, discount_pct=float(d)))
        if out.ebitda >= target_ebitda:
            disc_candidates.append((abs(float(d) - inputs.discount_pct), float(d), out))
    if disc_candidates:
        _, req_d, out_d = min(disc_candidates, key=lambda x: x[0])
        results.append(
            {
                "lever": "Promotional Discount %",
                "field": "discount_pct",
                "achievable": True,
                "current_value": inputs.discount_pct,
                "required_value": req_d,
                "unit": "%",
                "resulting_ebitda": out_d.ebitda,
                "resulting_margin_pct": out_d.ebitda_margin_pct,
                "summary": f"Adjust Discount from {inputs.discount_pct:.1f}% → {req_d:.1f}%",
            }
        )
    else:
        results.append(
            {
                "lever": "Promotional Discount %",
                "field": "discount_pct",
                "achievable": False,
                "current_value": inputs.discount_pct,
                "required_value": 0.0,
                "unit": "%",
                "resulting_ebitda": run_simulation(replace(inputs, discount_pct=0.0)).ebitda,
                "resulting_margin_pct": run_simulation(replace(inputs, discount_pct=0.0)).ebitda_margin_pct,
                "summary": "Target not reachable via discount cuts alone (even at 0% discount).",
            }
        )

    # 2. Strategic Price Change % solver (-20% to +25% in 0.5% steps)
    price_candidates = []
    for p in np.arange(-20.0, 25.5, 0.5):
        out = run_simulation(replace(inputs, price_change_pct=float(p)))
        if out.ebitda >= target_ebitda:
            price_candidates.append((abs(float(p) - inputs.price_change_pct), float(p), out))
    if price_candidates:
        _, req_p, out_p = min(price_candidates, key=lambda x: x[0])
        results.append(
            {
                "lever": "Strategic Price Change %",
                "field": "price_change_pct",
                "achievable": True,
                "current_value": inputs.price_change_pct,
                "required_value": min(20.0, max(-20.0, req_p)),
                "unit": "%",
                "resulting_ebitda": out_p.ebitda,
                "resulting_margin_pct": out_p.ebitda_margin_pct,
                "summary": f"Adjust Price from {inputs.price_change_pct:+.1f}% → {req_p:+.1f}%",
            }
        )
    else:
        max_p_out = run_simulation(replace(inputs, price_change_pct=20.0))
        results.append(
            {
                "lever": "Strategic Price Change %",
                "field": "price_change_pct",
                "achievable": False,
                "current_value": inputs.price_change_pct,
                "required_value": 20.0,
                "unit": "%",
                "resulting_ebitda": max_p_out.ebitda,
                "resulting_margin_pct": max_p_out.ebitda_margin_pct,
                "summary": "Target exceeds max feasible profit across -20%..+25% price range.",
            }
        )

    # 3. Return / RTO Rate % solver (0% to 45% in 0.5% steps)
    rto_candidates = []
    for r in np.arange(0.0, 45.5, 0.5):
        out = run_simulation(replace(inputs, return_rto_rate_pct=float(r)))
        if out.ebitda >= target_ebitda:
            rto_candidates.append((abs(float(r) - inputs.return_rto_rate_pct), float(r), out))
    if rto_candidates:
        _, req_r, out_r = min(rto_candidates, key=lambda x: x[0])
        results.append(
            {
                "lever": "Return & RTO Rate %",
                "field": "return_rto_rate_pct",
                "achievable": True,
                "current_value": inputs.return_rto_rate_pct,
                "required_value": req_r,
                "unit": "%",
                "resulting_ebitda": out_r.ebitda,
                "resulting_margin_pct": out_r.ebitda_margin_pct,
                "summary": f"Reduce Return/RTO from {inputs.return_rto_rate_pct:.1f}% → {req_r:.1f}%",
            }
        )
    else:
        zero_rto_out = run_simulation(replace(inputs, return_rto_rate_pct=0.0))
        results.append(
            {
                "lever": "Return & RTO Rate %",
                "field": "return_rto_rate_pct",
                "achievable": False,
                "current_value": inputs.return_rto_rate_pct,
                "required_value": 0.0,
                "unit": "%",
                "resulting_ebitda": zero_rto_out.ebitda,
                "resulting_margin_pct": zero_rto_out.ebitda_margin_pct,
                "summary": "Target not reachable via RTO reduction alone (even at 0% returns).",
            }
        )

    return results


def build_12_month_projection(inputs: SimulationInputs) -> pd.DataFrame:
    """Project 12-month cumulative EBITDA across scenarios with repeat-cohort compounding."""
    scenarios = {
        "Base Case": apply_scenario_preset(inputs, "Base Case"),
        "Volume Push": apply_scenario_preset(inputs, "Volume Push"),
        "Premium Positioning": apply_scenario_preset(inputs, "Premium Positioning"),
        "Current Live": inputs,
    }

    rows: list[dict[str, Any]] = []
    repeat_share = min(max(inputs.repeat_rate_pct / 100.0, 0.0), 0.65)
    for sc_name, sc_in in scenarios.items():
        out = run_simulation(sc_in)
        cum_ebitda = 0.0
        cum_rev = 0.0
        for month in range(1, 13):
            # Repeat cohorts gradually add low-CAC contribution over Months 1-12
            cohort_boost = 1.0 + 0.35 * repeat_share * (1.0 - float(np.exp(-month / 4.0)))
            monthly_rev = out.total_revenue * cohort_boost
            monthly_cm2 = out.contribution_profit_pre_mktg * cohort_boost
            monthly_ebitda = monthly_cm2 - sc_in.marketing_spend - sc_in.fixed_costs
            cum_rev += monthly_rev
            cum_ebitda += monthly_ebitda
            rows.append(
                {
                    "Month": f"M{month}",
                    "MonthNum": month,
                    "Scenario": sc_name,
                    "Monthly EBITDA": monthly_ebitda,
                    "Cumulative EBITDA": cum_ebitda,
                    "Cumulative Revenue": cum_rev,
                }
            )
    return pd.DataFrame(rows)
