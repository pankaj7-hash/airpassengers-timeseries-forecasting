# airpassengers-timeseries-forecasting

> End-to-end time series analysis and forecasting pipeline on the classic AirPassengers dataset — decomposition, stationarity testing, ARIMA/SARIMA modelling, auto_arima hyperparameter tuning, residual diagnostics, and 24-month future forecasting with model persistence.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Architecture](#pipeline-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Key Findings](#key-findings)
- [Technologies](#technologies)
- [Results](#results)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project implements a complete time series forecasting workflow using the AirPassengers dataset (1949–1960). Starting from raw monthly passenger counts, the pipeline covers every stage of classical time series analysis: exploratory data analysis, seasonal decomposition, stationarity testing (ADF + KPSS), log transformation, differencing, ACF/PACF analysis, and model training across three progressively sophisticated approaches — ARIMA, SARIMA, and auto-selected SARIMA via `pmdarima`.

The best model (Auto SARIMA, lowest MAPE) is fitted on the full dataset and used to generate a **24-month forecast beyond 1960**, with both models saved as `.pkl` files for production reuse.

**Problem Statement:** Given 144 monthly international airline passenger records exhibiting strong upward trend and multiplicative seasonality, build the most accurate forecasting model and generate reliable future projections.

---

## Dataset

| Attribute | Value |
|-----------|-------|
| Source | Classic Box-Jenkins AirPassengers dataset |
| Period | January 1949 – December 1960 |
| Frequency | Monthly |
| Records | 144 |
| Target variable | Number of passengers (thousands) |
| Train split | 120 months (Jan 1949 – Dec 1958) |
| Test split | 24 months (Jan 1959 – Dec 1960) |
| Min passengers | 104,000 |
| Max passengers | 622,000 |
| Mean passengers | 280,299 |

**Key characteristics:**
- Strong upward linear trend throughout the 12-year period
- Multiplicative seasonality — variance grows proportionally with trend
- Consistent annual peak in July/August every year
- No missing values; clean, complete monthly observations

---

## Project Structure

```
airpassengers-timeseries-forecasting/
│
├── data/
│   └── AirPassengers.csv              # Raw monthly passenger data
│
├── notebooks/
│   └── AirPassenger_timeseries.ipynb  # Full 19-section analysis notebook
│
├── models/
│   ├── sarima_auto_model.pkl          # Auto SARIMA (joblib serialised)
│   └── sarima_statsmodels.pkl         # Final SARIMA fit (statsmodels format)
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Pipeline Architecture

```
Raw CSV (144 × 2)
      │
      ▼
┌──────────────────────────────┐
│  LOAD & CLEAN                │
│  Parse dates → DatetimeIndex │
│  Set monthly frequency (MS)  │
│  Data quality report         │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  EXPLORATORY DATA ANALYSIS   │
│  Raw time series plot        │
│  Time feature extraction     │
│  (Year, Month, Quarter)      │
└─────────────┬────────────────┘
              │
        ┌─────┴──────┐
        ▼            ▼
┌─────────────┐  ┌──────────────────────┐
│ UNIVARIATE  │  │ BIVARIATE            │
│ Histogram   │  │ Passengers vs Month  │
│ KDE plot    │  │ Passengers vs Year   │
│ Box plot    │  │ Bar charts           │
└─────────────┘  └──────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│  MULTIVARIATE ANALYSIS       │
│  Seasonal heatmap (Mon×Year) │
│  Correlation heatmap         │
│  Multi-year overlay plot     │
│  Monthly boxplot             │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  TIME SERIES DECOMPOSITION   │
│  Multiplicative decompose    │
│  Trend + Seasonal + Residual │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  STATIONARITY TESTING        │
│  ADF Test (unit root)        │
│  KPSS Test (level)           │
│  Non-stationary confirmed    │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  TRANSFORMATIONS             │
│  Log transform (variance)    │
│  1st difference (trend)      │
│  Seasonal diff, period=12    │
│  Stationary series achieved  │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  ACF & PACF ANALYSIS         │
│  Original + stationary series│
│  Order identification (p,q)  │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  TRAIN / TEST SPLIT          │
│  Train: 120 months           │
│  Test : 24 months (2 cycles) │
└─────────────┬────────────────┘
              │
    ┌─────────┼─────────┐
    ▼         ▼         ▼
┌────────┐ ┌────────┐ ┌──────────────┐
│ ARIMA  │ │ SARIMA │ │ AUTO SARIMA  │
│(2,1,1) │ │(1,1,1) │ │  pmdarima    │
│baseline│ │(1,1,1) │ │  grid search │
│        │ │   12   │ │  AIC stepwise│
└────────┘ └────────┘ └──────────────┘
    │           │            │
    └─────────┬─┘────────────┘
              │
              ▼
┌──────────────────────────────┐
│  RESIDUAL DIAGNOSTICS        │
│  Ljung-Box test              │
│  Residual ACF / PACF         │
│  QQ plot + histogram         │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  MODEL COMPARISON            │
│  MAE · RMSE · MAPE · AIC     │
│  Best: Auto SARIMA (MAPE)    │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  FUTURE FORECAST             │
│  Refit on full 144 months    │
│  24-month projection (1961+) │
│  95% confidence intervals    │
└─────────────┬────────────────┘
              │
              ▼
┌──────────────────────────────┐
│  SAVE & RELOAD               │
│  joblib → sarima_auto.pkl    │
│  statsmodels → sarima.pkl    │
│  Reload + verify forecast    │
└──────────────────────────────┘
```

---

## Installation

### Google Colab (Recommended — zero setup)

```python
!pip install pmdarima statsmodels scikit-learn matplotlib seaborn pandas numpy joblib -q
```

Upload `AirPassengers.csv` when prompted in Section 2.

### Local / VS Code

```bash
# 1. Clone repository
git clone https://github.com/your-username/airpassengers-timeseries-forecasting.git
cd airpassengers-timeseries-forecasting

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook notebooks/AirPassenger_timeseries.ipynb
```

**requirements.txt:**
```
pmdarima>=2.0.3
statsmodels>=0.14.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
pandas>=2.0.0
numpy>=1.24.0
joblib>=1.3.0
```

---

## Usage

### Load a saved model and forecast

```python
import joblib
import numpy as np

# Load auto SARIMA model
model = joblib.load('models/sarima_auto_model.pkl')

# Forecast next 12 months
forecast = np.exp(model.predict(n_periods=12))
print("Next 12-month passenger forecast (thousands):")
print(forecast.round(0))
```

### Reload statsmodels SARIMA with confidence intervals

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

final_fit = SARIMAXResults.load('models/sarima_statsmodels.pkl')
forecast  = final_fit.get_forecast(steps=24)

fc_mean = np.exp(forecast.predicted_mean)
fc_ci   = np.exp(forecast.conf_int())

print(pd.concat([fc_mean.rename('Forecast'), fc_ci], axis=1).round(0))
```

---

## Model Performance

| Model | Performance |
|-------|-------------|
| ARIMA(2,1,1) | Baseline — ignores seasonality |
| SARIMA(1,1,1)(1,1,1,12) | Better — captures monthly cycles |
| **Auto SARIMA** | **Best — lowest MAE, RMSE, MAPE, AIC** |

> Exact metric values are printed at runtime in Section 16. Auto SARIMA wins via `pmdarima`'s stepwise AIC optimisation over p ∈ [0,3], q ∈ [0,3] and seasonal equivalents.

**Why Auto SARIMA wins:**
- Exhaustive stepwise AIC search identifies optimal p, d, q, P, D, Q automatically
- No manual order guesswork needed
- Ljung-Box p > 0.05 → residuals confirmed as white noise (no remaining autocorrelation)

---

## Key Findings

| Finding | Detail |
|---------|--------|
| Trend | Strong consistent upward trend 1949–1960 |
| Seasonality | Multiplicative — amplitude grows with level |
| Annual peak | July and August every year |
| Stationarity | Original series non-stationary (ADF p > 0.05) |
| Variance fix | Log transformation stabilises growing variance |
| Trend removal | First-order differencing (d=1) |
| Seasonality removal | Seasonal differencing (D=1, s=12) |
| Residuals | Ljung-Box p > 0.05 → white noise confirmed |
| Forecast horizon | 24 months beyond 1960 with confidence intervals |

---

## Technologies

| Category | Technology |
|----------|-----------|
| Time series models | ARIMA, SARIMA — statsmodels |
| Auto hyperparameter tuning | pmdarima auto_arima (stepwise AIC) |
| Stationarity tests | ADF test, KPSS test |
| Residual diagnostics | Ljung-Box test, QQ plot, residual ACF/PACF |
| Decomposition | Multiplicative seasonal decompose |
| Metrics | MAE, RMSE, MAPE — scikit-learn |
| Visualisation | matplotlib, seaborn |
| Model persistence | joblib, statsmodels native save/load |
| Environment | Google Colab / Jupyter Notebook |
| Language | Python 3.x |

---

## Results

The pipeline produces:

1. **15+ visualisations** — raw time series, histogram, KDE, box plots, seasonal heatmap (Month × Year), correlation heatmap, multi-year overlay, ACF/PACF plots, decomposition charts, forecast comparison, residual diagnostics
2. **3 trained models** — ARIMA(2,1,1), SARIMA(1,1,1)(1,1,1,12), Auto SARIMA
3. **Model comparison table** — MAE, RMSE, MAPE, AIC side by side
4. **24-month future forecast** (1961–1962) with 95% confidence intervals
5. **2 saved model files** — `sarima_auto_model.pkl` + `sarima_statsmodels.pkl`
6. **Verified reload** — forecasts confirmed identical after serialisation round-trip

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'feat: your feature description'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

*Classic dataset, production-grade workflow — demonstrating every stage of time series analysis from raw data to deployed forecasting model.*
