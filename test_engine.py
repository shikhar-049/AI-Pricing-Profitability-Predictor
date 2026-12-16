"""Unit tests for the D2C financial engine, sensitivity grid, and AI fallback parser."""

from __future__ import annotations

import pytest

from ai_advisor import (
    evaluate_margin_leakage_alerts,
    generate_executive_recommendation,
    parse_what_if_query,
)
from analytics import (
    build_competitor_benchmark,
    build_scenario_comparison,
    build_sensitivity_grid,
)
from engine import SimulationInputs, calculate_elastic_volume, run_simulation


def test_elastic_volume_formula() -> None:
    # 15% discount with -1.2 elasticity should increase volume by +18%
    vol = calculate_elastic_volume(
        base_volume=1000.0,
        base_price=2000.0,
        new_price=1700.0,
        elasticity=-1.2,
    )
    assert vol == pytest.approx(1180.0)

    # Extreme price hike should clamp volume cleanly at 0
    zero_vol = calculate_elastic_volume(
        base_volume=1000.0,
        base_price=100.0,
        new_price=250.0,
        elasticity=-1.5,
    )
    assert zero_vol == 0.0


def test_base_case_pnl_consistency() -> None:
    inputs = SimulationInputs.default_for_currency("INR")
    out = run_simulation(inputs)

    assert out.net_realized_price == pytest.approx(2499.0 * 0.85)
    assert out.projected_gross_volume == pytest.approx(3500 * 1.18)
    assert out.net_retained_units == pytest.approx(out.projected_gross_volume * 0.82)
    assert out.gross_profit == pytest.approx(out.total_revenue - out.total_cogs)
    assert out.ebitda == pytest.approx(
        out.contribution_profit_pre_mktg - inputs.marketing_spend - inputs.fixed_costs
    )
    assert out.break_even_gross_orders is not None
    assert out.break_even_gross_orders > 0


def test_negative_contribution_margin_triggers_critical_alert() -> None:
    inputs = SimulationInputs.default_for_currency("INR")
    inputs.discount_pct = 40.0
    inputs.unit_cogs = 1800.0  # Exceeds realized price (~1499)
    out = run_simulation(inputs)

    assert out.contribution_margin_per_unit < 0
    assert out.break_even_gross_orders is None

    alerts = evaluate_margin_leakage_alerts(inputs, out)
    severities = {a["severity"] for a in alerts}
    titles = {a["title"] for a in alerts}
    assert "critical" in severities
    assert "Negative Unit Contribution Margin" in titles
    assert "Unachievable Break-Even Volume" in titles


def test_scenarios_and_sensitivity_sweet_spot() -> None:
    inputs = SimulationInputs.default_for_currency("INR")
    df = build_scenario_comparison(inputs)
    assert set(df["Scenario"]) == {
        "Base Case",
        "Volume Push",
        "Premium Positioning",
        "Current Live",
    }

    grid = build_sensitivity_grid(inputs)
    sweet = grid["sweet_spot"]
    base_out = run_simulation(inputs)
    assert sweet["ebitda"] >= base_out.ebitda
    assert grid["ebitda_matrix"].shape == (9, 7)


def test_competitor_benchmark_and_ai_fallback() -> None:
    inputs = SimulationInputs.default_for_currency("USD")
    out = run_simulation(inputs)
    bm = build_competitor_benchmark(inputs, out)
    assert len(bm["df"]) == 5
    assert bm["price_index_vs_median"] > 0

    grid = build_sensitivity_grid(inputs)
    alerts = evaluate_margin_leakage_alerts(inputs, out, bm)
    verdict = generate_executive_recommendation(
        inputs, out, grid["sweet_spot"], alerts, api_key=None
    )
    assert len(verdict["bullets"]) == 3


def test_nl_what_if_parser_fallback() -> None:
    inputs = SimulationInputs.default_for_currency("INR")
    res = parse_what_if_query(
        "What happens if COGS rises 12% and I run a 20% festive sale?",
        inputs,
        api_key=None,
    )
    assert res["updated_inputs"].unit_cogs == pytest.approx(round(inputs.unit_cogs * 1.12, 1))
    assert res["updated_inputs"].discount_pct == pytest.approx(20.0)
    assert len(res["changes"]) == 2
