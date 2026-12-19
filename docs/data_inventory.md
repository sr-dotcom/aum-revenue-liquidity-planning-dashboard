# Data Inventory: Aurora Utensils Manufacturing

This document catalogs all datasets used in the AUM Forecasting & Liquidity Planning project.

> **Data Policy**: All base data comes from public sources. We may clean, aggregate, and join tables, but we do not add orders or customers of our own.

---

## Dataset Inventory

| Dataset Name | Source / Provider | Time Coverage | Granularity | Role in Project | Status |
|-------------|-------------------|---------------|-------------|-----------------|--------|
| **Sales Dataset of a Medium-Scale Utensil Manufacturing Company** | Kaggle | 2016-01 to 2020-12 | Units per day, store and item | Sales history; saved at `data/raw/utensil_sales.csv` | ✅ Downloaded |
| **Manufacturers' Shipments – Total Manufacturing** | FRED (AMTMVS) | Monthly, multi-year | Industry-level | Manufacturing shipments for macro context; saved at `data/external/mfg_shipments.csv` | ✅ Downloaded |
| **Industrial Production Index – Manufacturing** | FRED (IPMAN) | Monthly, multi-year | Macro index | Manufacturing cycle feature; saved at `data/external/ipman.csv` | ✅ Downloaded |
| **SEC Financial Statement Data Sets** | SEC EDGAR | Annual/Quarterly | Firm-level | Realistic DSO/DPO/margin ranges for liquidity simulation | 🔲 Optional |

---

## Dataset Details

### 1. Sales Dataset of a Medium-Scale Utensil Manufacturing Company (Core)

- **Purpose**: Serves as Aurora Utensils Manufacturing's transaction history
- **Content**: units sold per day, store and item, with district and state; no prices
- **Notes**: 
  - This is demo data, not the sales of a real company. Its dates were moved: only with every date three years earlier does the week repeat correctly (Sunday best, Monday weakest), and what is left is pure random noise. The first values equal the Kaggle competition "Store Item Demand Forecasting Challenge" (2013–2017). This is why 2020 shows no effect of Covid, and why the macro data of 2016–2020 cannot explain these sales
  - We will aggregate to monthly granularity for time-series forecasting
  - Product categories should reflect utensils/kitchenware manufacturing

### 2. Manufacturers' Shipments – Total Manufacturing (AMTMVS)

- **FRED Series ID**: AMTMVS
- **Source URL**: https://fred.stlouisfed.org/series/AMTMVS
- **Download Location**: `data/external/mfg_shipments.csv`
- **Purpose**: Total value of manufacturers' shipments for the manufacturing sector
- **Expected Columns**: DATE, AMTMVS (or VALUE)
- **Notes**: 
  - Seasonally adjusted monthly data
  - Use 2016-01 to 2020-12 window to match sales data
  - Provides context for Aurora's performance relative to industry

### 3. Industrial Production Index – Manufacturing (IPMAN)

- **FRED Series ID**: IPMAN
- **Source URL**: https://fred.stlouisfed.org/series/IPMAN
- **Download Location**: `data/external/ipman.csv`
- **Purpose**: Captures manufacturing sector business cycles
- **Expected Columns**: DATE, IPMAN (or VALUE)
- **Notes**: 
  - Consider both index levels and YoY growth rates as features
  - Use 2016-01 to 2020-12 window to match sales data
  - Useful for macro-adjusted forecasting and scenario analysis

### 4. SEC Financial Statement Data Sets (Optional)

- **Source URL**: https://www.sec.gov/dera/data/financial-statement-data-sets
- **Purpose**: Validate and calibrate DSO, DPO, gross margin, inventory turnover assumptions
- **Candidates**:
  - SEC 10-K filings from comparable manufacturing companies
  - XBRL extracts with standardized financial metrics
- **Notes**: Used to derive realistic ranges for working capital simulation, not as direct model input

---

## Data Pipeline Status

| Stage | Description | Status |
|-------|-------------|--------|
| **Raw** (`data/raw/`) | Original downloaded files | ✅ Sales data loaded |
| **External** (`data/external/`) | Macro/industry data files | ✅ FRED data loaded |
| **Interim** (`data/interim/`) | Cleaned and staged data | ✅ monthly_sales.csv created |
| **Processed** (`data/processed/`) | ML-ready feature tables | Empty: the features are built in memory |
