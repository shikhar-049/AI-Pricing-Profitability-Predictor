"""AI Strategy Layer: Margin Leakage Diagnostics, Gemini Integration, and NL What-If Parser."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

import requests

from engine import SimulationInputs, SimulationOutputs, format_currency, run_simulation


GEMINI_MODELS = (
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)


def evaluate_margin_leakage_alerts(
    inputs: SimulationInputs,
    outputs: SimulationOutputs,
    benchmark: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Run automated commercial guardrails and margin-leakage checks."""
    alerts: list[dict[str, str]] = []
    cur = inputs.currency

    # 1. Negative Contribution Margin
    if outputs.contribution_margin_per_unit <= 0:
        alerts.append(
            {
                "severity": "critical",
                "title": "Negative Unit Contribution Margin",
                "metric": f"{format_currency(outputs.contribution_margin_per_unit, cur)} / unit",
                "detail": (
                    "Every shipped & retained unit loses cash before fixed overhead and marketing. "
                    "Immediately raise realized price, cap discounting, or lower unit COGS/fulfillment."
                ),
            }
        )

    # 2. Break-Even Volume vs. Realistic Market Capacity
    if outputs.break_even_gross_orders is None:
        alerts.append(
            {
                "severity": "critical",
                "title": "Unachievable Break-Even Volume",
                "metric": "Infinite (CM ≤ 0)",
                "detail": (
                    "Break-even cannot be reached at current unit economics because variable costs "
                    "and COGS exceed net realized price."
                ),
            }
        )
    elif outputs.break_even_gross_orders > inputs.market_capacity:
        excess_pct = (
            (outputs.break_even_gross_orders - inputs.market_capacity)
            / max(inputs.market_capacity, 1)
            * 100.0
        )
        alerts.append(
            {
                "severity": "critical",
                "title": "Break-Even Exceeds Market Capacity",
                "metric": f"{outputs.break_even_gross_orders:,.0f} vs {inputs.market_capacity:,} cap (+{excess_pct:.0f}%)",
                "detail": (
                    "Required break-even orders exceed your realistic monthly market capacity. "
                    "Scaling volume alone will not fix profitability under this cost/discount structure."
                ),
            }
        )

    # 3. Operating Loss (EBITDA < 0)
    if outputs.ebitda < 0:
        alerts.append(
            {
                "severity": "critical",
                "title": "Negative Monthly EBITDA",
                "metric": f"{format_currency(outputs.ebitda, cur, compact=True)} ({outputs.ebitda_margin_pct:.1f}%)",
                "detail": (
                    "Current pricing and spend structure generates an operating loss. "
                    "Test the 2D Sensitivity Sweet Spot or reduce promotional depth."
                ),
            }
        )

    # 4. Top-line Leakage (Discounts + Returns/RTO as % of GMV)
    if outputs.gross_merchandise_value > 0:
        leakage_pct = (
            (outputs.discount_leakage + outputs.return_revenue_leakage)
            / outputs.gross_merchandise_value
            * 100.0
        )
        if leakage_pct >= 30.0:
            alerts.append(
                {
                    "severity": "warning",
                    "title": "High GMV Margin Leakage (Promos + RTO)",
                    "metric": f"{leakage_pct:.1f}% of GMV leaked",
                    "detail": (
                        f"Discounts ({inputs.discount_pct:.0f}%) and Returns/RTO ({inputs.return_rto_rate_pct:.0f}%) "
                        "erode nearly a third of gross merchandise value while still incurring forward/reverse shipping."
                    ),
                }
            )

    # 5. Weak LTV:CAC Ratio
    if outputs.ltv_to_cac_ratio is not None and outputs.ltv_to_cac_ratio < 2.5:
        alerts.append(
            {
                "severity": "warning",
                "title": "Sub-Threshold LTV : CAC Payback",
                "metric": f"{outputs.ltv_to_cac_ratio:.2f}x (target ≥ 3.0x)",
                "detail": (
                    "12-month contribution LTV does not comfortably cover customer acquisition cost. "
                    "Improve repeat purchase rate or trim paid acquisition burn."
                ),
            }
        )

    # 6. Competitive Pricing Guardrail
    if benchmark and benchmark.get("status") == "warning":
        alerts.append(
            {
                "severity": "warning",
                "title": "Competitive Positioning Risk",
                "metric": f"{benchmark['price_index_vs_median']:.0f} Price Index vs Peers",
                "detail": f"{benchmark['positioning']}. Verify brand equity supports this price gap.",
            }
        )

    if not alerts:
        alerts.append(
            {
                "severity": "healthy",
                "title": "Healthy Commercial Guardrails",
                "metric": f"{outputs.ebitda_margin_pct:.1f}% EBITDA | {outputs.ltv_to_cac_ratio:.1f}x LTV:CAC"
                if outputs.ltv_to_cac_ratio is not None
                else f"{outputs.ebitda_margin_pct:.1f}% EBITDA Margin",
                "detail": (
                    "Contribution margin is positive, break-even sits comfortably within market capacity, "
                    "and unit economics support sustainable scaling."
                ),
            }
        )

    return alerts


def build_simulation_payload(
    inputs: SimulationInputs,
    outputs: SimulationOutputs,
    sweet_spot: dict[str, Any],
    alerts: list[dict[str, str]],
) -> dict[str, Any]:
    """Assemble a clean JSON snapshot of the simulation for LLM inspection."""
    return {
        "business_model": "D2C E-Commerce Apparel",
        "currency": inputs.currency,
        "inputs": inputs.to_dict(),
        "outputs": {
            "net_realized_price": round(outputs.net_realized_price, 2),
            "projected_gross_volume": round(outputs.projected_gross_volume, 1),
            "net_retained_units": round(outputs.net_retained_units, 1),
            "total_revenue": round(outputs.total_revenue, 2),
            "gross_margin_pct": round(outputs.gross_margin_pct, 2),
            "contribution_margin_per_unit": round(outputs.contribution_margin_per_unit, 2),
            "ebitda": round(outputs.ebitda, 2),
            "ebitda_margin_pct": round(outputs.ebitda_margin_pct, 2),
            "break_even_gross_orders": (
                round(outputs.break_even_gross_orders, 1)
                if outputs.break_even_gross_orders is not None
                else None
            ),
            "ltv_to_cac_ratio": (
                round(outputs.ltv_to_cac_ratio, 2)
                if outputs.ltv_to_cac_ratio is not None
                else None
            ),
        },
        "sensitivity_sweet_spot": {
            "price_change_pct": sweet_spot.get("price_change_pct"),
            "discount_pct": sweet_spot.get("discount_pct"),
            "ebitda": round(float(sweet_spot.get("ebitda", 0.0)), 2),
            "ebitda_margin_pct": round(float(sweet_spot.get("ebitda_margin_pct", 0.0)), 2),
        },
        "alerts": [
            {"severity": a["severity"], "title": a["title"], "metric": a["metric"]}
            for a in alerts
        ],
    }


def _compute_counterfactuals(
    inputs: SimulationInputs,
    outputs: SimulationOutputs,
    sweet_spot: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact P&L counterfactuals so recommendations cite verified math."""
    # Counterfactual 1: Cut discount by 10pp (or to 0%)
    target_disc = max(0.0, inputs.discount_pct - 10.0)
    disc_out = run_simulation(replace(inputs, discount_pct=target_disc))

    # Counterfactual 2: Sweet spot from 2D sensitivity grid
    opt_p = float(sweet_spot.get("price_change_pct", inputs.price_change_pct))
    opt_d = float(sweet_spot.get("discount_pct", inputs.discount_pct))
    opt_out = run_simulation(replace(inputs, price_change_pct=opt_p, discount_pct=opt_d))

    # Counterfactual 3: Reduce Return / RTO rate by 4pp
    target_rto = max(0.0, inputs.return_rto_rate_pct - 4.0)
    rto_out = run_simulation(replace(inputs, return_rto_rate_pct=target_rto))

    def _pct_delta(new_val: float, old_val: float) -> float:
        if abs(old_val) < 1e-6:
            return 0.0
        return ((new_val - old_val) / abs(old_val)) * 100.0

    return {
        "discount_cut": {
            "from_disc": inputs.discount_pct,
            "to_disc": target_disc,
            "volume_delta_pct": _pct_delta(disc_out.net_retained_units, outputs.net_retained_units),
            "ebitda_delta": disc_out.ebitda - outputs.ebitda,
            "ebitda_delta_pct": _pct_delta(disc_out.ebitda, outputs.ebitda),
        },
        "sweet_spot": {
            "price_change_pct": opt_p,
            "discount_pct": opt_d,
            "volume_delta_pct": _pct_delta(opt_out.net_retained_units, outputs.net_retained_units),
            "ebitda_delta": opt_out.ebitda - outputs.ebitda,
            "margin_bps_delta": (opt_out.ebitda_margin_pct - outputs.ebitda_margin_pct) * 100.0,
            "opt_ebitda": opt_out.ebitda,
            "opt_margin_pct": opt_out.ebitda_margin_pct,
        },
        "rto_reduction": {
            "from_rto": inputs.return_rto_rate_pct,
            "to_rto": target_rto,
            "ebitda_delta": rto_out.ebitda - outputs.ebitda,
        },
    }


def _strip_json_fences(raw: str) -> str:
    """Remove optional ```json ... ``` wrappers returned by LLMs."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _call_gemini(prompt: str, api_key: str, json_mode: bool = False) -> tuple[str, str]:
    """Invoke Gemini via REST API using x-goog-api-key header and return (text, model_used)."""
    clean_key = api_key.strip().strip('"').strip("'")
    payload: dict[str, Any] = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": clean_key,
    }

    last_err: Exception | None = None
    for model_name in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=18)
            if resp.status_code == 404:
                last_err = RuntimeError(f"Model {model_name} returned 404")
                continue
            if not resp.ok:
                err_msg = resp.text[:220]
                try:
                    err_json = resp.json()
                    err_msg = err_json.get("error", {}).get("message", err_msg)
                except Exception:
                    pass
                raise RuntimeError(f"HTTP {resp.status_code}: {err_msg}")
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise ValueError("Empty candidates list from Gemini API.")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts).strip()
            return text, model_name
        except Exception as exc:
            last_err = exc
            if "HTTP 400" in str(exc) or "HTTP 401" in str(exc) or "HTTP 403" in str(exc):
                break  # Key/auth errors won't be fixed by switching model

    raise RuntimeError(str(last_err or "Gemini API call failed"))


def test_gemini_connection(api_key: str) -> tuple[bool, str]:
    """Run a lightweight connectivity check for the provided Gemini API key."""
    if not api_key or not api_key.strip():
        return False, "No API key provided."
    try:
        text, model_used = _call_gemini(
            "Reply with exactly the single word: OK",
            api_key=api_key,
            json_mode=False,
        )
        return True, f"Connected to {model_used} ({text[:20]})"
    except Exception as exc:
        return False, str(exc)


def generate_executive_recommendation(
    inputs: SimulationInputs,
    outputs: SimulationOutputs,
    sweet_spot: dict[str, Any],
    alerts: list[dict[str, str]],
    api_key: str | None = None,
) -> dict[str, Any]:
    """Generate a 3-bullet McKinsey-style commercial verdict using Gemini or fallback."""
    payload = build_simulation_payload(inputs, outputs, sweet_spot, alerts)
    cf = _compute_counterfactuals(inputs, outputs, sweet_spot)
    cur = inputs.currency

    if api_key and api_key.strip():
        prompt = (
            "You are a Principal Pricing Strategy Consultant reviewing a live D2C Apparel P&L simulation.\n"
            "Write an Executive Recommendation with EXACTLY 3 concise, quantified commercial bullets.\n"
            "Rules:\n"
            "- Only cite numbers present in the simulation JSON or verified counterfactuals below.\n"
            "- Bullet 1: Pricing & Discount optimization (reference the sweet spot or discount cut impact).\n"
            "- Bullet 2: Unit Economics & Return/RTO leakage lever.\n"
            "- Bullet 3: Break-even capacity / CAC efficiency next action.\n"
            "- Output JSON with key 'bullets' (list of 3 strings) and 'headline' (1 short sentence).\n\n"
            f"SIMULATION_JSON:\n{json.dumps(payload, indent=2)}\n\n"
            f"VERIFIED_COUNTERFACTUALS:\n{json.dumps(cf, indent=2)}"
        )
        try:
            raw, model_used = _call_gemini(prompt, api_key=api_key, json_mode=True)
            parsed = json.loads(_strip_json_fences(raw))
            bullets = parsed.get("bullets", [])
            headline = parsed.get("headline", "AI Commercial Verdict")
            if isinstance(bullets, list) and len(bullets) >= 3:
                return {
                    "headline": str(headline),
                    "bullets": [str(b) for b in bullets[:3]],
                    "source": f"{model_used} (Live API)",
                    "payload": payload,
                }
        except Exception as exc:
            fallback_reason = f"Rule Engine Fallback ({exc})"
        else:
            fallback_reason = "Rule Engine Fallback (Incomplete Gemini JSON)"
    else:
        fallback_reason = "Deterministic Consulting Rule Engine (No API Key)"

    # Deterministic, math-grounded 3-bullet verdict
    ss = cf["sweet_spot"]
    dc = cf["discount_cut"]
    rto = cf["rto_reduction"]

    if abs(ss["ebitda_delta"]) > 1.0:
        b1 = (
            f"**Optimize Price & Promo Mix:** Moving from `{inputs.price_change_pct:+.0f}%` price / "
            f"`{inputs.discount_pct:.0f}%` discount to the sensitivity sweet spot "
            f"(`{ss['price_change_pct']:+.0f}%` price, `{ss['discount_pct']:.0f}%` discount) shifts "
            f"retained volume by **{ss['volume_delta_pct']:+.1f}%** while lifting monthly EBITDA by "
            f"**+{format_currency(ss['ebitda_delta'], cur, compact=True)}** "
            f"(**{ss['margin_bps_delta']:+.0f} bps** margin expansion to **{ss['opt_margin_pct']:.1f}%**)."
        )
    elif inputs.discount_pct > 0:
        b1 = (
            f"**Hold Pricing Discipline:** You are already near the profit-maximizing sweet spot. "
            f"Cutting discounts further from `{dc['from_disc']:.0f}%` to `{dc['to_disc']:.0f}%` would "
            f"adjust volume by **{dc['volume_delta_pct']:+.1f}%** with an EBITDA impact of "
            f"**{format_currency(dc['ebitda_delta'], cur, compact=True)}**."
        )
    else:
        b1 = (
            f"**Zero-Discount Baseline Active:** Current strategy captures full list-price realization "
            f"at **{format_currency(outputs.net_realized_price, cur)}**/unit with **{outputs.gross_margin_pct:.1f}%** gross margin."
        )

    b2 = (
        f"**Plug Return & Fulfillment Leakage:** Each returned/RTO unit forfeits net revenue while burning "
        f"two-way logistics. Reducing Return/RTO from `{rto['from_rto']:.0f}%` to `{rto['to_rto']:.0f}%` "
        f"(via COD verification & fit-quiz nudges) unlocks **+{format_currency(rto['ebitda_delta'], cur, compact=True)}/mo** "
        f"in pure bottom-line EBITDA without any ad spend increase."
    )

    if outputs.break_even_gross_orders is None:
        b3 = (
            "**Fix Unit Economics Before Scaling:** Contribution margin per retained unit is currently non-positive "
            f"(**{format_currency(outputs.contribution_margin_per_unit, cur)}**). Pause paid acquisition until CM/unit exceeds zero."
        )
    else:
        ltv_text = (
            f"**{outputs.ltv_to_cac_ratio:.2f}x** LTV:CAC"
            if outputs.ltv_to_cac_ratio is not None
            else "N/A LTV:CAC"
        )
        headroom = inputs.market_capacity - outputs.break_even_gross_orders
        cap_note = (
            f"**{headroom:,.0f} orders** of safety margin below market capacity"
            if headroom >= 0
            else f"**{abs(headroom):,.0f} orders above** market capacity (unsustainable)"
        )
        b3 = (
            f"**Scale Within Guardrails:** Break-even requires **{outputs.break_even_gross_orders:,.0f} gross orders/mo** "
            f"({cap_note}) with {ltv_text}. Focus retention efforts on pushing repeat rate past "
            f"`{min(60, inputs.repeat_rate_pct + 5):.0f}%` to compound organic profit."
        )

    headline = (
        f"Profit-Maximizing Sweet Spot Identified at {ss['price_change_pct']:+.0f}% Price / "
        f"{ss['discount_pct']:.0f}% Discount"
        if ss["ebitda_delta"] > 100
        else "Current Pricing Strategy Reviewed Across Elasticity & Margin Guardrails"
    )

    return {
        "headline": headline,
        "bullets": [b1, b2, b3],
        "source": fallback_reason,
        "payload": payload,
    }


def _extract_number_near(text: str, patterns: list[str]) -> tuple[float, bool] | None:
    """Extract (value, is_relative_pct) from text matching any regex pattern."""
    for pat in patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            val = float(match.group(1))
            is_pct = "%" in match.group(0) or "percent" in match.group(0).lower()
            return val, is_pct
    return None


def parse_what_if_query(
    query: str,
    current_inputs: SimulationInputs,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Translate a natural-language What-If scenario into updated SimulationInputs."""
    clean_query = query.strip()
    if not clean_query:
        return {
            "updated_inputs": current_inputs,
            "changes": [],
            "source": "No query entered",
            "rationale": "Enter a scenario such as 'COGS rises 12% and I run a 15% festive sale'.",
        }

    # Try Gemini structured JSON parsing first if an API key is supplied
    if api_key and api_key.strip():
        schema_prompt = (
            "You convert a natural-language pricing/cost scenario into JSON parameter updates "
            "for a D2C Apparel simulator.\n"
            f"CURRENT_INPUTS: {json.dumps(current_inputs.to_dict())}\n"
            f"USER_QUERY: {clean_query}\n\n"
            "Allowed fields to update (include ONLY fields that should change):\n"
            "- price_change_pct (float, -20 to 20)\n"
            "- discount_pct (float, 0 to 40)\n"
            "- elasticity (float, -3.0 to -0.2)\n"
            "- base_volume (int, >= 100)\n"
            "- unit_cogs (float, > 0)\n"
            "- variable_cost_per_unit (float, > 0)\n"
            "- return_rto_rate_pct (float, 0 to 50)\n"
            "- fixed_costs (float, >= 0)\n"
            "- marketing_spend (float, >= 0)\n"
            "- repeat_rate_pct (float, 0 to 70)\n\n"
            "Return JSON with:\n"
            '{"updates": {<field>: <new_value>}, "changes": ["short description", ...], "rationale": "1 sentence"}'
        )
        try:
            raw, model_used = _call_gemini(schema_prompt, api_key=api_key, json_mode=True)
            parsed = json.loads(_strip_json_fences(raw))
            updates = parsed.get("updates", {})
            if isinstance(updates, dict) and updates:
                new_inputs = current_inputs
                allowed = set(current_inputs.to_dict().keys()) - {"currency"}
                applied: dict[str, Any] = {}
                for k, v in updates.items():
                    if k in allowed:
                        applied[k] = int(round(float(v))) if k == "base_volume" else float(v)
                new_inputs = replace(new_inputs, **applied)
                return {
                    "updated_inputs": new_inputs,
                    "changes": [str(c) for c in parsed.get("changes", [])],
                    "source": f"{model_used} (NL Parser)",
                    "rationale": str(parsed.get("rationale", "Applied AI-parsed scenario deltas.")),
                }
        except Exception:
            pass  # Fall through cleanly to deterministic NLP parser

    # Deterministic NLP parser fallback
    updated = current_inputs
    changes: list[str] = []
    q = clean_query.lower()

    # 1. COGS relative or absolute change
    cogs_rel = re.search(
        r"(?:cogs|product cost|unit cost|manufacturing)\s+(?:rises?|increases?|goes up|up|jumps?)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    cogs_drop = re.search(
        r"(?:cogs|product cost|unit cost|manufacturing)\s+(?:falls?|drops?|decreases?|cuts?|down|reduces?)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if cogs_rel:
        pct = float(cogs_rel.group(1))
        new_cogs = round(updated.unit_cogs * (1 + pct / 100.0), 1)
        changes.append(f"Unit COGS +{pct:.1f}% ({updated.unit_cogs:.0f} → {new_cogs:.0f})")
        updated = replace(updated, unit_cogs=new_cogs)
    elif cogs_drop:
        pct = float(cogs_drop.group(1))
        new_cogs = round(updated.unit_cogs * max(0.1, 1 - pct / 100.0), 1)
        changes.append(f"Unit COGS -{pct:.1f}% ({updated.unit_cogs:.0f} → {new_cogs:.0f})")
        updated = replace(updated, unit_cogs=new_cogs)

    # 2. Discount / Festive Sale
    disc_abs = re.search(
        r"(?:run\s+a?\s*|set\s+|offer\s+|at\s+|to\s+)?(\d+(?:\.\d+)?)\s*%\s*(?:festive\s+|flash\s+|seasonal\s+)?(?:sale|discount|promo|off)",
        q,
    ) or re.search(
        r"(?:discount|promo|sale)\s+(?:to|at|of|=)\s*(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if disc_abs:
        new_disc = min(40.0, max(0.0, float(disc_abs.group(1))))
        changes.append(f"Discount % set to {new_disc:.1f}% (was {updated.discount_pct:.1f}%)")
        updated = replace(updated, discount_pct=new_disc)

    # 3. Price Change %
    price_up = re.search(
        r"(?:raise|increase|hike|lift)\s+(?:base\s+)?(?:price|mrp)s?\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    price_down = re.search(
        r"(?:cut|lower|reduce|drop)\s+(?:base\s+)?(?:price|mrp)s?\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if price_up:
        delta = float(price_up.group(1))
        new_pc = min(20.0, max(-20.0, updated.price_change_pct + delta))
        changes.append(f"Price Adjustment {updated.price_change_pct:+.0f}% → {new_pc:+.0f}%")
        updated = replace(updated, price_change_pct=new_pc)
    elif price_down:
        delta = float(price_down.group(1))
        new_pc = min(20.0, max(-20.0, updated.price_change_pct - delta))
        changes.append(f"Price Adjustment {updated.price_change_pct:+.0f}% → {new_pc:+.0f}%")
        updated = replace(updated, price_change_pct=new_pc)

    # 4. Shipping / Variable Cost
    ship_up = re.search(
        r"(?:shipping|logistics|fulfillment|variable cost)s?\s+(?:rises?|increases?|up)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    ship_down = re.search(
        r"(?:shipping|logistics|fulfillment|variable cost)s?\s+(?:falls?|drops?|decreases?|down)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if ship_up:
        pct = float(ship_up.group(1))
        new_vc = round(updated.variable_cost_per_unit * (1 + pct / 100.0), 1)
        changes.append(f"Variable Cost/Unit +{pct:.1f}% ({updated.variable_cost_per_unit:.0f} → {new_vc:.0f})")
        updated = replace(updated, variable_cost_per_unit=new_vc)
    elif ship_down:
        pct = float(ship_down.group(1))
        new_vc = round(updated.variable_cost_per_unit * max(0.1, 1 - pct / 100.0), 1)
        changes.append(f"Variable Cost/Unit -{pct:.1f}% ({updated.variable_cost_per_unit:.0f} → {new_vc:.0f})")
        updated = replace(updated, variable_cost_per_unit=new_vc)

    # 5. Return / RTO Rate
    rto_abs = re.search(
        r"(?:returns?|rto(?:\s+rate)?)\s+(?:drops?\s+to|falls?\s+to|rises?\s+to|at|to|=)\s*(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if rto_abs:
        new_rto = min(50.0, max(0.0, float(rto_abs.group(1))))
        changes.append(f"Return/RTO Rate set to {new_rto:.1f}% (was {updated.return_rto_rate_pct:.1f}%)")
        updated = replace(updated, return_rto_rate_pct=new_rto)

    # 6. Marketing / CAC Spend
    mktg_up = re.search(
        r"(?:marketing|ad spend|ads|cac spend)\s+(?:rises?|increases?|up|grows?)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    mktg_down = re.search(
        r"(?:marketing|ad spend|ads|cac spend)\s+(?:cuts?|drops?|decreases?|falls?|down)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if mktg_up:
        pct = float(mktg_up.group(1))
        new_mktg = round(updated.marketing_spend * (1 + pct / 100.0), 0)
        changes.append(f"Marketing Spend +{pct:.1f}%")
        updated = replace(updated, marketing_spend=new_mktg)
    elif mktg_down:
        pct = float(mktg_down.group(1))
        new_mktg = round(updated.marketing_spend * max(0.0, 1 - pct / 100.0), 0)
        changes.append(f"Marketing Spend -{pct:.1f}%")
        updated = replace(updated, marketing_spend=new_mktg)

    # 7. Elasticity
    elast_match = re.search(r"elasticity\s+(?:is|to|at|=|becomes)?\s*(-?\d+(?:\.\d+)?)", q)
    if elast_match:
        val = float(elast_match.group(1))
        if val > 0:
            val = -val
        val = min(-0.2, max(-3.0, val))
        changes.append(f"Price Elasticity set to {val:.2f} (was {updated.elasticity:.2f})")
        updated = replace(updated, elasticity=val)

    # 8. Repeat Rate
    rep_match = re.search(
        r"(?:repeat(?:\s+purchase)?\s+rate|retention)\s+(?:hits?|reaches?|is|to|at|=)?\s*(\d+(?:\.\d+)?)\s*%",
        q,
    )
    if rep_match:
        val = min(70.0, max(0.0, float(rep_match.group(1))))
        changes.append(f"Repeat Rate set to {val:.1f}% (was {updated.repeat_rate_pct:.1f}%)")
        updated = replace(updated, repeat_rate_pct=val)

    rationale = (
        "Parsed scenario levers and applied live P&L recalculation."
        if changes
        else "Could not detect explicit parameter deltas. Try phrases like 'COGS rises 12% and run a 15% festive sale'."
    )

    return {
        "updated_inputs": updated,
        "changes": changes,
        "source": "Built-in NLP Parser (No API Key)",
        "rationale": rationale,
    }


def generate_executive_memo_markdown(
    inputs: SimulationInputs,
    outputs: SimulationOutputs,
    sweet_spot: dict[str, Any],
    verdict: dict[str, Any],
    alerts: list[dict[str, str]],
) -> str:
    """Render a downloadable 1-page consulting memo in Markdown for proof-of-work."""
    cur = inputs.currency
    be_str = (
        f"{outputs.break_even_gross_orders:,.0f} gross orders"
        if outputs.break_even_gross_orders is not None
        else "Unachievable (CM <= 0)"
    )
    ltv_cac_str = f"{outputs.ltv_to_cac_ratio:.2f}x" if outputs.ltv_to_cac_ratio else "N/A"
    bullets_md = "\n".join(f"- {b}" for b in verdict["bullets"])
    alerts_md = "\n".join(
        f"- **[{a['severity'].upper()}] {a['title']}** ({a['metric']}): {a['detail']}"
        for a in alerts
    )

    return f"""# Executive Pricing & Profitability Memo — D2C Apparel Case Study

**Prepared with:** AI Pricing & Profitability Simulator  
**Engine Mode:** {verdict['source']}  

---

## 1. Commercial Headline
> **{verdict['headline']}**

## 2. Live P&L & Unit Economics Snapshot
| Metric | Simulated Value |
| :--- | ---: |
| Base MRP / Price Adjustment / Discount | {format_currency(inputs.base_mrp, cur)} / {inputs.price_change_pct:+.0f}% / {inputs.discount_pct:.0f}% |
| Net Realized Selling Price | {format_currency(outputs.net_realized_price, cur)} |
| Price Elasticity of Demand | {inputs.elasticity:.2f} |
| Projected Gross Orders / Net Retained Units | {outputs.projected_gross_volume:,.0f} / {outputs.net_retained_units:,.0f} |
| Return & RTO Rate | {inputs.return_rto_rate_pct:.1f}% |
| **Total Net Revenue** | **{format_currency(outputs.total_revenue, cur)}** |
| Gross Margin % | {outputs.gross_margin_pct:.1f}% |
| Contribution Margin / Retained Unit (CM2) | {format_currency(outputs.contribution_margin_per_unit, cur)} ({outputs.contribution_margin_pct:.1f}%) |
| **Monthly EBITDA / Net Profit** | **{format_currency(outputs.ebitda, cur)} ({outputs.ebitda_margin_pct:.1f}%)** |
| Break-Even Volume (vs. {inputs.market_capacity:,} cap) | {be_str} |
| 12-Month LTV : CAC Ratio | {ltv_cac_str} |

## 3. Recommended Commercial Actions
{bullets_md}

## 4. Automated Margin-Leakage Diagnostics
{alerts_md}

## 5. 2D Sensitivity Sweet Spot (Price Change -20%..+20% vs. Discount 0%..30%)
- **Optimal Strategy:** `{sweet_spot.get('price_change_pct', 0):+.0f}%` Price Change & `{sweet_spot.get('discount_pct', 0):.0f}%` Discount
- **Optimal Monthly EBITDA:** {format_currency(float(sweet_spot.get('ebitda', 0.0)), cur)} ({float(sweet_spot.get('ebitda_margin_pct', 0.0)):.1f}% EBITDA margin)
"""
