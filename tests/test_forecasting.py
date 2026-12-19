"""
Checks for the 12-month revenue forecast.

Run from the project root: python tests/test_forecasting.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.load_data import load_config, load_macro_ip_data, load_macro_msi_data
from data.make_features import build_forecasting_features
from models.forecasting import AuroraRevenueForecaster

CONFIG = load_config()
SALES = pd.read_csv(ROOT / "data/interim/monthly_sales.csv", parse_dates=["year_month"])
IP, MSI = load_macro_ip_data(CONFIG), load_macro_msi_data(CONFIG)


def forecast(sales=SALES, ip=IP, msi=MSI, **kind):
    return AuroraRevenueForecaster(CONFIG, **kind).fit(sales, ip, msi).predict()["revenue_forecast"].values


def test_future_rows_match_training_rows():
    """A forecast one month ahead must equal the prediction on that month's training row."""
    rows = build_forecasting_features(SALES).set_index("month")
    for month in pd.date_range("2019-01-01", "2020-12-01", freq="MS"):
        forecaster = AuroraRevenueForecaster(CONFIG).fit(SALES[SALES["year_month"] < month])
        expected = forecaster._predict_revenue(forecaster.model, rows.loc[[month]]).iloc[0]
        got = forecaster.predict(1)["revenue_forecast"].iloc[0]
        assert np.isclose(got, expected), f"{month:%Y-%m}: forecast {got:,.0f}, training row gives {expected:,.0f}"


def test_macro_values_after_the_last_sale_are_not_used():
    """The forecast must not change when the macro files end with the sales history."""
    end = SALES["year_month"].max()
    cut = forecast(ip=IP[IP["date"] <= end], msi=MSI[MSI["date"] <= end])
    assert np.allclose(forecast(), cut), "later macro values change the forecast"


def test_error_one_month_ahead():
    """docs/walkthrough.md quotes this error. It would be far lower if the model had seen the tested months."""
    error = AuroraRevenueForecaster(CONFIG).fit(SALES, IP, MSI).get_validation_metrics()["MAPE"]
    assert abs(error - 3.2) < 0.5, f"the error is now {error:.1f}%, not 3.2%"


def test_error_over_twelve_months():
    """docs/walkthrough.md quotes these errors; the README and the dashboard show their average."""
    year = SALES["year_month"].dt.year
    sales = {y: SALES.loc[year == y, "total_revenue"].values for y in (2016, 2017, 2018, 2019, 2020)}
    for tested, gb, rf, rule, cagr, naive in ((2019, 3.3, 3.6, 3.7, 1.0, 7.8), (2020, 3.6, 4.2, 4.4, 5.1, 3.7)):
        known, last = SALES[year < tested], sales[tested - 1]
        for name, quoted, guess in (("Gradient Boosting", gb, forecast(known)), ("Random Forest", rf, forecast(known, model_type="random_forest")),
                                    ("Last year's growth", rule, last * last.sum() / sales[tested - 2].sum()),
                                    ("CAGR", cagr, last * (last.sum() / sales[2016].sum()) ** (1 / (tested - 2017))), ("Seasonal Naive-12", naive, last)):
            error = np.mean(np.abs(sales[tested] - guess) / sales[tested]) * 100
            assert abs(error - quoted) < 0.5, f"{name} {tested}: the error is now {error:.1f}%, not {quoted}%"


def test_the_peak_grows():
    """Trees cannot go above the highest value they learned: with revenue as the target July fell below last July."""
    assert forecast()[6] > SALES["total_revenue"].max()


def test_saved_files_hold_the_current_forecast():
    """The dashboard only reads saved files. scikit-learn versions differ by about 0.1%, so 1% is allowed."""
    saved = pd.read_csv(ROOT / "data/interim/revenue_forecast_12m.csv")["revenue_forecast"]
    assert np.allclose(saved, forecast(), rtol=0.01), "revenue_forecast_12m.csv is out of date: run notebook 03"
    for name in ("liquidity_base_table", "liquidity_risk_table"):
        table = pd.read_csv(ROOT / f"data/interim/{name}.csv")
        in_table = table.loc[table["is_forecast"], "revenue"]
        assert np.allclose(in_table, saved), f"{name}.csv is out of date: run notebook 04"


if __name__ == "__main__":
    failed = 0
    for name, test in [(n, t) for n, t in globals().items() if n.startswith("test_")]:
        try:
            test()
            print("PASS", name)
        except AssertionError as error:
            failed += 1
            print("FAIL", name, "-", error)
    sys.exit(failed)
