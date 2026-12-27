# Yes Bank Stock Closing Price Prediction

A standalone Python time-series analysis and regression project predicting Yes Bank's monthly closing stock price using 185 months of OHLC data (`Jul-05` to `Nov-20`).

## Highlights
- **Dataset:** 185 monthly rows (`Jul-05` – `Nov-20`), 0 missing values, 0 duplicates (embedded in `yes_bank_prediction.py` and mirrored in `data/yes_bank_stock_prices.csv`).
- **Key Market Stats:** Mean `Close` **105.20 INR**, median **62.54 INR**, peak `High` **404.00 INR** (`Aug-18`), peak `Close` **367.90 INR** (`Jul-18`), lowest `Low` **5.55 INR** (`Mar-20`), lowest `Close` **9.98 INR** (`Mar-09`).
- **Market Regimes:** Growth (`2005–2013`: 102 months), Rally (`2014–2018`: 56 months), Crisis (`2018–2020`: 27 months).
- **Hypothesis Verification:** `Corr(Close(n), Open(n+1)) = 0.99995`. Contemporaneous correlations with `Close`: `Low` (`0.99536`), `High` (`0.98505`), `Open` (`0.97797`).
- **Exploratory Analysis:** 20 UBM (Univariate, Bivariate, Multivariate) visualizations using Matplotlib, Seaborn, and Plotly (interactive candlestick chart).
- **Feature Engineering:** Calendar features, intra-month spread/body metrics, IQR outlier audit, and strictly causal (`.shift(1)`) lagged features (`Prev_Close`, `MA_3_Lag`, `MA_6_Lag`, `MA_12_Lag`, `Volatility_3M_Lag`).
- **Modeling:** Chronological 80/20 split, leak-free `StandardScaler`, 5-fold `TimeSeriesSplit` + `GridSearchCV` across 6 models (`LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `DecisionTreeRegressor`, `RandomForestRegressor`):
  - **Experiment A (OHLC Baseline):** `['Open', 'High', 'Low']` → raw `Close` (148 train / 37 test).
  - **Experiment B (Causal Pre-Trade):** `['Open', 'Prev_Close', 'MA_3_Lag']` → `log1p(Close)` inverted with `expm1` (145 train / 37 test).
- **Explainability:** Actual vs. Predicted plot, residual diagnostics, and standardized linear coefficients.

## Project Structure
```text
yes-bank-stock-prediction/
├── data/
│   └── yes_bank_stock_prices.csv
├── yes_bank_prediction.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python yes_bank_prediction.py
```

## Notes & Caveats
- Experiment A uses same-month `High` and `Low` values (unavailable prior to month close); Experiment B represents the strictly causal pre-trade forecasting setup.
- The chronological test window (`Nov-17` to `Nov-20`) spans the post-September 2018 crisis period.
- `variance_inflation_factor` is computed on uncentered OHLC values without an intercept column.
- Running the script locally opens 21 Matplotlib figures sequentially plus one interactive Plotly chart.
