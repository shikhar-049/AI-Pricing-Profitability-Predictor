"""Core D2C E-Commerce / Apparel financial, elasticity, and unit-economics engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


CURRENCY_CONFIG: dict[str, dict[str, Any]] = {
    "INR": {
        "symbol": "₹",
        "code": "INR",
        "mrp_default": 2499.0,
        "mrp_min": 500.0,
        "mrp_max": 10000.0,
        "mrp_step": 50.0,
        "cogs_default": 780.0,
        "cogs_min": 100.0,
        "cogs_max": 5000.0,
        "cogs_step": 20.0,
        "var_cost_default": 210.0,
        "var_cost_min": 30.0,
        "var_cost_max": 1000.0,
        "var_cost_step": 10.0,
        "fixed_costs_default": 1100000.0,
        "fixed_costs_min": 100000.0,
        "fixed_costs_max": 5000000.0,
        "fixed_costs_step": 25000.0,
        "mktg_spend_default": 1650000.0,
        "mktg_spend_min": 0.0,
        "mktg_spend_max": 5000000.0,
        "mktg_spend_step": 25000.0,
        "competitors": [
            {"name": "Value D2C (e.g., Bewakoof)", "price": 1299.0, "tier": "Mass / Value"},
            {"name": "Trend D2C (e.g., Snitch)", "price": 1799.0, "tier": "Accessible Trend"},
            {"name": "Global Fast Fashion (Zara Basics)", "price": 2490.0, "tier": "Mid-Premium"},
            {"name": "Premium D2C (e.g., Rare Rabbit)", "price": 3299.0, "tier": "Premium"},
        ],
    },
    "USD": {
        "symbol": "$",
        "code": "USD",
        "mrp_default": 75.0,
        "mrp_min": 15.0,
        "mrp_max": 300.0,
        "mrp_step": 1.0,
        "cogs_default": 23.0,
        "cogs_min": 3.0,
        "cogs_max": 150.0,
        "cogs_step": 1.0,
        "var_cost_default": 7.0,
        "var_cost_min": 1.0,
        "var_cost_max": 40.0,
        "var_cost_step": 0.5,
        "fixed_costs_default": 32000.0,
        "fixed_costs_min": 2000.0,
        "fixed_costs_max": 150000.0,
        "fixed_costs_step": 1000.0,
        "mktg_spend_default": 48000.0,
        "mktg_spend_min": 0.0,
        "mktg_spend_max": 150000.0,
        "mktg_spend_step": 1000.0,
        "competitors": [
            {"name": "Fast Value (e.g., Boohoo / Shein)", "price": 34.0, "tier": "Mass / Value"},
            {"name": "Core D2C (e.g., Gymshark / Cuts)", "price": 58.0, "tier": "Accessible Core"},
            {"name": "Elevated Basics (e.g., Everlane)", "price": 78.0, "tier": "Mid-Premium"},
            {"name": "Premium Athleisure (e.g., Vuori)", "price": 98.0, "tier": "Premium"},
        ],
    },
}


@dataclass
class SimulationInputs:
    """Interactive business levers for the D2C Apparel pricing model."""

    currency: str = "INR"
    base_mrp: float = 2499.0
    price_change_pct: float = 0.0
    discount_pct: float = 15.0
    elasticity: float = -1.2
    base_volume: int = 3500
    market_capacity: int = 7500
    unit_cogs: float = 780.0
    variable_cost_per_unit: float = 210.0  # Forward shipping, packaging, payment gateway
    return_rto_rate_pct: float = 18.0
    reverse_logistics_factor: float = 0.85  # Reverse shipping/refurbishment share of variable cost
    fixed_costs: float = 1100000.0
    marketing_spend: float = 1650000.0
    repeat_rate_pct: float = 28.0

    @classmethod
    def default_for_currency(cls, currency: str = "INR") -> "SimulationInputs":
        """Build default inputs calibrated to the selected currency."""
        cfg = CURRENCY_CONFIG.get(currency, CURRENCY_CONFIG["INR"])
        return cls(
            currency=cfg["code"],
            base_mrp=cfg["mrp_default"],
            unit_cogs=cfg["cogs_default"],
            variable_cost_per_unit=cfg["var_cost_default"],
            fixed_costs=cfg["fixed_costs_default"],
            marketing_spend=cfg["mktg_spend_default"],
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize inputs to a plain dictionary."""
        return asdict(self)


@dataclass
class SimulationOutputs:
    """Full P&L, unit economics, and diagnostic KPIs."""

    # Pricing & Demand
    adjusted_mrp: float
    net_realized_price: float
    effective_price_delta_pct: float
    projected_gross_volume: float
    returned_units: float
    net_retained_units: float

    # Revenue Waterfall
    gross_merchandise_value: float
    discount_leakage: float
    return_revenue_leakage: float
    total_revenue: float

    # Cost Structure & Unit Economics
    total_cogs: float
    gross_profit: float
    gross_margin_pct: float
    forward_fulfillment_cost: float
    reverse_logistics_cost: float
    total_variable_cost: float
    contribution_profit_pre_mktg: float
    contribution_margin_per_unit: float
    contribution_margin_pct: float

    # Profitability & Customer Economics
    marketing_spend: float
    fixed_costs: float
    ebitda: float
    ebitda_margin_pct: float
    break_even_retained_units: float | None
    break_even_gross_orders: float | None
    blended_cac_per_retained_order: float | None
    expected_orders_per_customer: float
    ltv_12m_contribution: float
    ltv_to_cac_ratio: float | None
    capacity_utilization_pct: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize outputs to a plain dictionary."""
        return asdict(self)


def calculate_elastic_volume(
    base_volume: float,
    base_price: float,
    new_price: float,
    elasticity: float,
) -> float:
    """Compute demand-adjusted gross order volume via linear price elasticity.

    Formula:
        New Volume = Base Volume * (1 + Elasticity * ((New Price - Base Price) / Base Price))
    Clamped at 0 so extreme price hikes do not produce negative demand.
    """
    if base_price <= 0 or base_volume <= 0:
        return 0.0
    price_delta_ratio = (new_price - base_price) / base_price
    volume = base_volume * (1.0 + elasticity * price_delta_ratio)
    return max(0.0, volume)


def run_simulation(inputs: SimulationInputs) -> SimulationOutputs:
    """Execute the full D2C P&L and unit-economics model for given inputs."""
    adjusted_mrp = max(0.0, inputs.base_mrp * (1.0 + inputs.price_change_pct / 100.0))
    discount_factor = max(0.0, 1.0 - inputs.discount_pct / 100.0)
    net_realized_price = adjusted_mrp * discount_factor

    effective_price_delta_pct = (
        ((net_realized_price - inputs.base_mrp) / inputs.base_mrp) * 100.0
        if inputs.base_mrp > 0
        else 0.0
    )

    projected_gross_volume = calculate_elastic_volume(
        base_volume=float(inputs.base_volume),
        base_price=inputs.base_mrp,
        new_price=net_realized_price,
        elasticity=inputs.elasticity,
    )

    return_rate = min(max(inputs.return_rto_rate_pct / 100.0, 0.0), 0.99)
    returned_units = projected_gross_volume * return_rate
    net_retained_units = projected_gross_volume - returned_units

    # Revenue waterfall
    gross_merchandise_value = adjusted_mrp * projected_gross_volume
    discount_leakage = (adjusted_mrp - net_realized_price) * projected_gross_volume
    return_revenue_leakage = net_realized_price * returned_units
    total_revenue = net_realized_price * net_retained_units

    # Cost structure
    total_cogs = inputs.unit_cogs * net_retained_units
    gross_profit = total_revenue - total_cogs
    gross_margin_pct = (gross_profit / total_revenue * 100.0) if total_revenue > 0 else 0.0

    # Forward shipping & payment fees occur on shipped orders; reverse logistics occurs on returns/RTO
    forward_fulfillment_cost = inputs.variable_cost_per_unit * projected_gross_volume
    reverse_logistics_cost = (
        inputs.variable_cost_per_unit * inputs.reverse_logistics_factor * returned_units
    )
    total_variable_cost = forward_fulfillment_cost + reverse_logistics_cost

    # Pre-marketing Contribution Margin (CM2)
    contribution_profit_pre_mktg = gross_profit - total_variable_cost
    contribution_margin_per_unit = (
        contribution_profit_pre_mktg / net_retained_units
        if net_retained_units > 0
        else (
            net_realized_price
            - inputs.unit_cogs
            - (inputs.variable_cost_per_unit * (1.0 + return_rate * inputs.reverse_logistics_factor) / (1.0 - return_rate))
        )
    )
    contribution_margin_pct = (
        (contribution_profit_pre_mktg / total_revenue * 100.0) if total_revenue > 0 else 0.0
    )

    # Bottom-line profitability
    ebitda = contribution_profit_pre_mktg - inputs.marketing_spend - inputs.fixed_costs
    ebitda_margin_pct = (ebitda / total_revenue * 100.0) if total_revenue > 0 else 0.0

    # Break-even volume (in retained units & corresponding gross orders)
    overhead_and_mktg = inputs.fixed_costs + inputs.marketing_spend
    if contribution_margin_per_unit > 0:
        break_even_retained_units = overhead_and_mktg / contribution_margin_per_unit
        break_even_gross_orders = break_even_retained_units / (1.0 - return_rate)
    else:
        break_even_retained_units = None
        break_even_gross_orders = None

    # Customer retention & LTV:CAC diagnostics
    blended_cac = (
        inputs.marketing_spend / net_retained_units if net_retained_units > 0 else None
    )
    repeat_prob = min(max(inputs.repeat_rate_pct / 100.0, 0.0), 0.85)
    expected_orders_per_customer = 1.0 / (1.0 - repeat_prob)
    ltv_12m_contribution = max(0.0, contribution_margin_per_unit) * expected_orders_per_customer

    # Paid CAC reflects new-customer share of orders (1 / expected_orders_per_customer)
    paid_new_customers = (
        net_retained_units / expected_orders_per_customer if net_retained_units > 0 else 0.0
    )
    effective_cac_per_new_customer = (
        inputs.marketing_spend / paid_new_customers if paid_new_customers > 0 else None
    )
    ltv_to_cac_ratio = (
        ltv_12m_contribution / effective_cac_per_new_customer
        if effective_cac_per_new_customer and effective_cac_per_new_customer > 0
        else None
    )

    capacity_utilization_pct = (
        (projected_gross_volume / inputs.market_capacity * 100.0)
        if inputs.market_capacity > 0
        else 0.0
    )

    return SimulationOutputs(
        adjusted_mrp=adjusted_mrp,
        net_realized_price=net_realized_price,
        effective_price_delta_pct=effective_price_delta_pct,
        projected_gross_volume=projected_gross_volume,
        returned_units=returned_units,
        net_retained_units=net_retained_units,
        gross_merchandise_value=gross_merchandise_value,
        discount_leakage=discount_leakage,
        return_revenue_leakage=return_revenue_leakage,
        total_revenue=total_revenue,
        total_cogs=total_cogs,
        gross_profit=gross_profit,
        gross_margin_pct=gross_margin_pct,
        forward_fulfillment_cost=forward_fulfillment_cost,
        reverse_logistics_cost=reverse_logistics_cost,
        total_variable_cost=total_variable_cost,
        contribution_profit_pre_mktg=contribution_profit_pre_mktg,
        contribution_margin_per_unit=contribution_margin_per_unit,
        contribution_margin_pct=contribution_margin_pct,
        marketing_spend=inputs.marketing_spend,
        fixed_costs=inputs.fixed_costs,
        ebitda=ebitda,
        ebitda_margin_pct=ebitda_margin_pct,
        break_even_retained_units=break_even_retained_units,
        break_even_gross_orders=break_even_gross_orders,
        blended_cac_per_retained_order=blended_cac,
        expected_orders_per_customer=expected_orders_per_customer,
        ltv_12m_contribution=ltv_12m_contribution,
        ltv_to_cac_ratio=ltv_to_cac_ratio,
        capacity_utilization_pct=capacity_utilization_pct,
    )


def format_currency(value: float, currency: str = "INR", compact: bool = False) -> str:
    """Format monetary values cleanly in INR (lakhs/crores) or USD (K/M)."""
    symbol = CURRENCY_CONFIG.get(currency, CURRENCY_CONFIG["INR"])["symbol"]
    sign = "-" if value < 0 else ""
    abs_val = abs(value)

    if compact:
        if currency == "INR":
            if abs_val >= 1e7:
                return f"{sign}{symbol}{abs_val / 1e7:.2f} Cr"
            if abs_val >= 1e5:
                return f"{sign}{symbol}{abs_val / 1e5:.2f} L"
            if abs_val >= 1e3:
                return f"{sign}{symbol}{abs_val / 1e3:.1f}K"
        else:
            if abs_val >= 1e6:
                return f"{sign}{symbol}{abs_val / 1e6:.2f}M"
            if abs_val >= 1e3:
                return f"{sign}{symbol}{abs_val / 1e3:.1f}K"

    return f"{sign}{symbol}{abs_val:,.0f}"
