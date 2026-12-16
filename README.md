# AI Pricing & Profitability Simulator — D2C Apparel Strategy

An interactive commercial strategy & unit-economics simulator built with **Python, Streamlit, Plotly, and Gemini 2.5 Flash** (with a deterministic consulting rule-engine fallback). Designed to model **price elasticity, discount leakage, return/RTO logistics drag, 2D profit sensitivity, and competitive price positioning**.

---

## 1. Consulting Case Framing (SCQA)

- **Situation:** A growth-stage D2C apparel brand drives monthly order volume through recurring 15%–28% promotional discounts.
- **Complication:** Heavy markdowns, 18%+ Return/RTO rates (burning two-way shipping), and rising paid CAC compress unit contribution margins—meaning higher GMV often yields *lower* EBITDA.
- **Question:** *What combination of list price and discount depth maximizes monthly EBITDA under elastic demand without pricing the brand out of its peer set?*
- **Answer:** Shifting from promo-led volume chasing (`Volume Push`: 28% off) toward disciplined realization (`Premium Positioning` / 2D Sweet Spot) sacrifices low-intent promo orders while expanding Gross Margin, Contribution Margin per unit, and bottom-line EBITDA.

### Profitability Issue Tree
```mermaid
flowchart LR
    A["Monthly EBITDA"] --> B["Contribution Profit (CM2)"]
    A --> C["Marketing & Fixed Overhead"]
    B --> D["Net Revenue (Post-RTO)"]
    B --> E["Unit COGS & Two-Way Logistics"]
    D --> F["Net Realized Price = Adj. MRP × (1 − Discount %)"]
    D --> G["Retained Units = Elastic Volume × (1 − Return Rate)"]
    F --> H["Elastic Demand: Vol₀ × (1 + ε × ΔP / P₀)"]
```

---

## 2. Core Features Implemented

1. **Dynamic Financial & Elasticity Engine (`engine.py`)**
   - Couples price and demand via $\text{New Volume} = \text{Base Volume} \times \left(1 + \varepsilon \times \frac{\text{New Price} - \text{Base MRP}}{\text{Base MRP}}\right)$.
   - Full D2C apparel P&L waterfall: **GMV → Discount Leakage → Return/RTO Leakage → Net Revenue → COGS → Forward & Reverse Logistics → Marketing/CAC → Fixed Overhead → EBITDA**.
   - Computes **Break-Even Volume**, **Blended CAC**, and **12-Month LTV : CAC** from repeat purchase rate.
   - Supports dual market calibration (**INR ₹** and **USD $**).

2. **Scenario & Sensitivity Analysis (`analytics.py`)**
   - **3 Preset Scenarios:** *Base Case*, *Volume Push*, and *Premium Positioning* benchmarked side-by-side.
   - **2D Sensitivity Heatmap:** Evaluates 63 price-change (-20% to +20%) × discount (0% to 30%) combinations, flagging the exact **profit-maximizing sweet spot**.
   - **Competitor Benchmark Bar:** Plots simulated net realized price against 4 category peers + category median.

3. **AI Strategy Layer (`ai_advisor.py`)**
   - **Executive Recommendation:** Reads live simulation JSON and generates a 3-bullet quantified commercial verdict via **Gemini 2.5 Flash** (or a built-in counterfactual rule engine when no key is supplied).
   - **Margin-Leakage Alerts:** Automated guardrails for negative CM/unit, break-even exceeding market capacity, high GMV leakage, and sub-threshold LTV:CAC.
   - **Natural Language "What-If" Bar:** Parses queries like *"What happens if COGS rises 12% and I run a 15% festive sale?"* and shows before/after P&L deltas.
   - **1-Page Executive Memo Export:** Downloadable Markdown consulting brief reflecting your live model.

---

## 3. Run Locally

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
pytest -v

# 4. Launch the simulator
streamlit run app.py
```

---

## 4. Deploy Free Live Link (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository, branch (`main`), and main file path `app.py`.
4. *(Optional)* In **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-google-ai-studio-key"
   ```
   *(Even without a key, the built-in consulting engine and NLP parser work seamlessly for recruiters!)*
5. Click **Deploy** — you will get a live `https://<your-app>.streamlit.app` URL to link directly on your resume and LinkedIn.

---

## 5. Resume Impact Bullets (Template)

> *Update `X%` / `Y bps` with the exact numbers displayed in **Tab 4 → Consulting Case Study & Proof of Work** of your deployed app.*

- **Built an interactive AI Pricing & Profitability Simulator** (Python, Streamlit, Plotly) modeling price elasticity, RTO logistics drag, and unit economics across 3 commercial scenarios, identifying a pricing sweet spot that lifted projected EBITDA margin by **+X.X percentage points** (**+Y% EBITDA growth**).
- **Integrated an LLM-powered strategy engine** (Gemini API + deterministic counterfactual fallback) to automate margin-leakage diagnostics, parse natural-language What-If scenarios, and generate executive pricing memos from live P&L JSON.
