# Aurora Utensils Manufacturing (AUM) – Forecasting & Liquidity Planning

## Live Demo

The dashboard is deployed on Streamlit Cloud and can be accessed here:

👉 https://aum-revenue-liquidity-planning-dashboard.streamlit.app/

The free host puts the app to sleep after 12 hours without visitors. If you see its sleeping page, press the button there. The app is back in about a minute.

## Project Overview

This project simulates **Aurora Utensils Manufacturing (AUM)**, a mid-size stainless-steel utensils and kitchenware manufacturer, to build a comprehensive **forecasting and liquidity planning system**. Aurora's sales history is a public utensil sales dataset from Kaggle. It is demo data, not the sales of a real company (see `docs/data_inventory.md`), and it holds units but no prices, so revenue is units × an assumed price of ₹250. Macroeconomic data comes from FRED and U.S. Census sources.

## About Aurora Utensils Manufacturing (AUM)

Aurora Utensils Manufacturing is a fictional mid-size company operating in the consumer durables manufacturing sector. AUM produces stainless-steel utensils and kitchenware products, selling both domestically and internationally. Like many manufacturing firms, AUM faces challenges with:

- Seasonal demand fluctuations  
- Working capital management  
- Cash flow timing mismatches between receivables and payables  
- Sensitivity to macroeconomic cycles  

## Project Objectives

- **Revenue / Demand Forecasting** – Build ML models to predict future sales and demand patterns  
- **Liquidity Simulation** – Derive working capital metrics (DSO, DIO, DPO, cash conversion cycle) using realistic financial ratios  
- **Liquidity Risk Classification** – Classify liquidity status as **Safe / At Risk / Critical**  
- **Interactive Dashboard** – Deliver a Streamlit-based decision support tool for financial planning  

## ML Problems

| Problem                         | Type                     | Description                                                                 |
|---------------------------------|--------------------------|-----------------------------------------------------------------------------|
| Revenue Forecasting             | Time-Series Regression   | Predict monthly/quarterly revenue using historical sales and macro indicators |
| Liquidity Risk Classification   | Rules, no ML             | Classify liquidity health into Safe / At Risk / Critical from a score         |

## Forecast Accuracy

Gradient Boosting makes the 12-month forecast. It learns how much each month grew over the same month of the year before. In tests on 2019 and 2020, each from the sales known at the end of the year before, its average error (MAPE) was 3.5%. Repeating the year before gave 5.7%. Simple growth rules did about as well as the model: 4.1% with last year's growth added, 3.0% with the compound yearly growth so far (CAGR) added. Two test years are few, and the method was chosen with their results in view. `docs/walkthrough.md` has the scores of all models and the limits.

## Phase 8 Planning Features

| Feature                         | Description                                                                 |
|---------------------------------|-----------------------------------------------------------------------------|
| What-If Liquidity Planner       | Adjust DSO, DIO, DPO, gross margin, and fixed costs; see live CCC and risk band |
| Cash Buffer & Covenant Simulation | Simulate 72-month cash balance trajectory with scenario multipliers         |
| Revenue Scenarios               | Apply Base / Optimistic (+10%) / Pessimistic (−10%) to forecasted months    |

> **Note:** Phase 8 is a pure planning/UI layer – Phase 5/6 data artifacts are not changed by it.

---

## Data Policy

**Critical:** This project follows strict data integrity rules.

### Raw Data Sources

- **Core Sales Data:** Utensil sales dataset from Kaggle (units sold per day, store and item)  
- **Macro Data:** Industrial Production Index and Manufacturers' Shipments from FRED  

### What We DO

- ✅ Use only public datasets as raw inputs  
- ✅ Clean, aggregate, and join tables from these sources  
- ✅ Derive new columns using transparent formulas (e.g., DSO, DPO, cash balance)  
- ✅ Apply industry-standard financial ratios to simulate working capital  

### What We DO NOT Do

- ❌ Fabricate new orders, customers, or time periods  
- ❌ Generate synthetic transactional data  
- ❌ Invent AR/AP aging data without clear derivation methodology  

### Liquidity Variable Derivation

Since the sales dataset does not include invoice-level AR/AP data, the liquidity figures use assumed ratios:

- **Cash Conversion Cycle:** DSO + DIO − DPO (45 + 60 − 40 = 65 days)  
- **Operating Cash Flow:** revenue × (gross margin − fixed costs) = revenue × 15%  
- **Liquidity Score:** 0.15 − (CCC / 365) × 0.2. The assumed ratios are the same in every month, so every month scores 0.1144 and is rated At Risk. In the What-If Liquidity Planner you can change the ratios and see when the rating changes  
- **Cash Balance (dashboard only):** starting cash + operating cash flow of every month so far  

All formulas and assumptions are documented in `config/settings.yaml` and the notebooks.

---

## Project Structure

```text
aum-revenue-liquidity-planning-dashboard/
├── data/
│   ├── raw/              # Untouched downloads from public sources
│   ├── external/         # Macro/industry/financial data
│   ├── interim/          # Cleaned, staged versions
│   └── processed/        # Final ML-ready tables
├── notebooks/
│   ├── 01_eda_sales.ipynb
│   ├── 02_eda_macro.ipynb
│   ├── 03_model_revenue_forecast.ipynb
│   └── 04_model_liquidity_risk.ipynb
├── src/
│   ├── data/             # Data loading and feature engineering
│   ├── models/           # ML model implementations
│   └── viz/              # Visualization utilities
├── app/
│   └── dashboard.py      # Streamlit application
├── tests/                # Checks for the forecast
├── docs/                 # Project documentation
├── config/               # Configuration files
├── reports/
│   └── figures/          # Exported charts and figures
├── README.md
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.10+
- pip or conda

Tested with Python 3.12, scikit-learn 1.10 and pandas 3.1 on Windows 11. The saved model file opens only with scikit-learn 1.10 and pandas 3 (Python 3.12 or newer); with older versions, run notebook 03 first.

### Installation

```bash
# Clone the project
git clone https://github.com/sr-dotcom/aum-revenue-liquidity-planning-dashboard.git
cd aum-revenue-liquidity-planning-dashboard

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

### Run Order

1. **(Optional)** Run `notebooks/01_eda_sales.ipynb` – EDA only
2. Run `notebooks/03_model_revenue_forecast.ipynb` – generates forecast artifacts
3. Run `notebooks/04_model_liquidity_risk.ipynb` – generates liquidity artifacts
4. Run `python tests/test_forecasting.py` – checks the forecast and the saved files
5. Run `streamlit run app/dashboard.py` – launches dashboard

> Phases 3–4 (feature engineering and macro alignment) are covered inside the modelling notebooks and documentation.

## Running the Dashboard

You can either use the hosted Streamlit app or run the dashboard locally.

### Option A – Use the hosted app (recommended for demo)

1. Open the live app in your browser:
   https://aum-revenue-liquidity-planning-dashboard.streamlit.app/
2. Navigate using the top tabs:
   - **Overview** – Key revenue and liquidity KPIs
   - **Revenue Forecast** – 12-month forecast, scenarios, and download
   - **Liquidity Risk** – Structural score, What‑If planner, and cash simulation

### Option B – Run locally (development)

From the project root:

```bash
streamlit run app/dashboard.py
```

The app will open at http://localhost:8501.

Phase 8 planning features (What‑If sliders, cash buffer simulation, and scenario selectors) are available on the Revenue Forecast and Liquidity Risk tabs after you generate the Phase 5/6 artifacts.

## Project Workflow

| Phase | Description | Notebook/File |
|---|---|---|
| 1–2 | Data acquisition & EDA | `01_eda_sales.ipynb`, `02_eda_macro.ipynb` |
| 5 | Revenue Forecasting | `03_model_revenue_forecast.ipynb` |
| 6 | Liquidity Risk Classification | `04_model_liquidity_risk.ipynb` |
| 7 | Dashboard | `app/dashboard.py` |
| 8 | Planning Enhancements | What-If, scenarios, cash simulation (UI-only) |

## Key Outputs

| Artifact | Location |
|---|---|
| 12-month forecast | `data/interim/revenue_forecast_12m.csv` |
| Trained model | `models/revenue_forecaster.pkl` |
| Liquidity risk table | `data/interim/liquidity_risk_table.csv` |

## Documentation

- **Project Charter:** `docs/project_charter.md`
- **ML Problem Definition:** `docs/ml_problem_definition.md`
- **Walkthrough:** `docs/walkthrough.md`

## License

This project is for educational and demonstration purposes only and is not intended for production use.
