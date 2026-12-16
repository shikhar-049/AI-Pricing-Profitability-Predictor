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


def build_scenario_comparison(inputs: SimulationInputs) -> pd.DataFrame:
    """Evaluate Base Case, Volume Push, Premium Positioning, and Current Live Strategy."""
    rows: list[dict[str, Any]] = []
    scenarios: list[tuple[str, SimulationInputs]] = [
        (name, apply_scenario_preset(inputs, name)) for name in SCENARIO_PRESETS
    ]
    scenarios.append(("Current Live", inputs))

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
