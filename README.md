# Options Risk Engine
### Volatility Forecasting · Options Pricing · Portfolio VaR
> A unified quant pipeline: forecast volatility → price options accurately → compute portfolio risk.

---

## Overview

Most options tools do one thing. This engine does three — in sequence, as a single pipeline:

1. **Volatility Waves** — forecasts forward volatility using Monte Carlo path simulation and historical vol regime analysis
2. **Options Pricing** — prices options using both Black-Scholes and Monte Carlo (GBM + Merton Jump Diffusion), with Greeks via finite difference
3. **Portfolio VaR Engine** — computes Value-at-Risk under the forecasted volatility surface, not naive historical vol

The result: a more accurate risk picture than any single-model approach.

---

## Pipeline Architecture

```
Historical Price Data
        │
        ▼
┌─────────────────────┐
│  Volatility Waves   │  ← Monte Carlo vol paths, regime detection,
│  Forecasting Engine │    rolling percentile classification
└─────────┬───────────┘
          │  forecasted σ surface
          ▼
┌─────────────────────┐
│  Options Pricing    │  ← GBM + Jump Diffusion paths, BS comparison,
│  Simulator          │    Greeks (Δ, Γ, Θ, V) via finite difference
└─────────┬───────────┘
          │  priced positions + Greeks
          ▼
┌─────────────────────┐
│  Portfolio VaR      │  ← Historical + Parametric + Monte Carlo VaR,
│  Engine             │    stress testing, drawdown analysis
└─────────────────────┘
```

---

## Project Structure

```
options-risk-engine/
├── data/                    # Data storage directory
├── modules/
│   ├── __init__.py
│   ├── vol_forecaster.py    # Volatility forecasting module
│   ├── options_pricer.py    # Options pricing module
│   └── var_engine.py        # VaR calculation module
├── outputs/
│   └── charts/              # Generated charts and plots
├── config.py                # Configuration parameters
├── data_loader.py            # Data fetching and preprocessing
├── run_pipeline.py          # Main pipeline runner
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## Module 1 — Volatility Forecasting

- Monte Carlo simulation of forward volatility paths (10,000 scenarios)
- Rolling volatility percentile classification: LOW / NORMAL / HIGH / EXTREME
- GBM on log-volatility (vol-of-vol model)
- Output: forecasted σ distribution used as input to pricing module

```python
from modules.vol_forecaster import VolatilityForecaster
from data_loader import DataLoader

loader = DataLoader(ticker="^NSEI", lookback_days=252)
data = loader.fetch_data()
clean_df = loader.get_clean_dataframe()

vf = VolatilityForecaster(clean_df, lookback_window=252)
vol_surface = vf.forecast(horizon=30, simulations=10000)
# Returns: {mean_vol, vol_percentile, regime, path_matrix, confidence_interval}
```

---

## Module 2 — Options Pricing & Greeks

- **GBM paths** — standard geometric Brownian motion simulation
- **Merton Jump Diffusion** — adds Poisson-distributed jumps for fat-tail pricing
- **Black-Scholes** — closed-form baseline with convergence comparison
- **Greeks via finite difference** — bump-and-reprice for Δ, Γ, Θ, Vega
- Sensitivity heatmaps: option price vs IV × DTE surface

```python
from modules.options_pricer import OptionsPricer

pricer = OptionsPricer(spot=18500, strike=18600, dte=7, 
                       vol=vol_surface['mean_vol'], r=0.065, option_type='CE')

# Black-Scholes
bs_result = pricer.black_scholes()

# Monte Carlo GBM
mc_gbm = pricer.monte_carlo_gbm(simulations=10000)

# Monte Carlo Jump Diffusion
mc_jump = pricer.monte_carlo_jump_diffusion(simulations=10000)

# Greeks
greeks = pricer.greeks_finite_difference()

# Convergence analysis
pricer.convergence_analysis()

# Sensitivity heatmap
pricer.sensitivity_heatmap()
```

---

## Module 3 — Portfolio VaR Engine

- **Historical VaR** — empirical loss distribution from price history
- **Parametric VaR** — variance-covariance method with vol-adjusted σ
- **Monte Carlo VaR** — full simulation using forecasted vol surface
- Confidence levels: 95%, 99%, 99.9%
- Stress testing: 2008 crisis, COVID crash, custom shock scenarios

```python
from modules.var_engine import VaREngine

positions = [
    {'type': 'CE', 'quantity': 10, 'entry_price': 142.30, 'strike': 18600, 'dte': 7},
    {'type': 'PE', 'quantity': 10, 'entry_price': 120.50, 'strike': 18400, 'dte': 7}
]

var_engine = VaREngine(
    returns=clean_df['log_returns'],
    vol_surface=vol_surface,
    positions=positions,
    spot_price=18500
)

# Historical VaR
hist_var = var_engine.historical_var(confidence=0.99)

# Parametric VaR
param_var = var_engine.parametric_var(confidence=0.99)

# Monte Carlo VaR
mc_var = var_engine.monte_carlo_var(confidence=0.99, simulations=10000)

# Stress testing
stress = var_engine.stress_test(scenario="COVID_CRASH")

# Plot distribution
var_engine.plot_var_distribution()
```

---

## Installation

1. **Clone or navigate to the project directory:**
```bash
cd options-risk-engine
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the pipeline:**
```bash
python run_pipeline.py --ticker "^NSEI" --strike 18600 --dte 7 --model all
```

---

## Usage

### Command Line Interface

```bash
# Basic usage (uses defaults from config.py)
python run_pipeline.py

# Custom ticker and strike
python run_pipeline.py --ticker "^NSEI" --strike 18600 --dte 7

# Use specific pricing model
python run_pipeline.py --model gbm

# Custom output directory
python run_pipeline.py --output my_outputs
```

### Programmatic Usage

```python
from run_pipeline import run_pipeline

# Run with custom parameters
run_pipeline(
    ticker="^NSEI",
    strike=18600,
    dte=7,
    model="all",
    output_dir="outputs"
)
```

---

## Configuration

Edit `config.py` to customize:

- **Market Parameters**: Ticker, risk-free rate
- **Options Parameters**: Default DTE, strike offsets
- **Monte Carlo Parameters**: Number of simulations
- **VaR Parameters**: Confidence levels
- **Volatility Regimes**: Percentile thresholds
- **Stress Test Scenarios**: Custom shock parameters

---

## Outputs

The pipeline generates:

1. **Charts** (in `outputs/charts/`):
   - `vol_forecast.png` - Volatility forecast paths
   - `convergence.png` - Monte Carlo convergence analysis
   - `sensitivity_heatmap.png` - Option price sensitivity
   - `var_distribution.png` - P&L distribution with VaR markers

2. **Reports** (in `outputs/`):
   - `report_YYYYMMDD_HHMMSS.txt` - Summary report with all metrics

3. **Terminal Output**:
   - Real-time progress and summary statistics

---

## Stack

- `Python 3.7+`
- `numpy` - Numerical computations
- `scipy` - Statistical functions
- `pandas` - Data manipulation
- `matplotlib` - Plotting
- `seaborn` - Enhanced visualizations
- `yfinance` - Market data fetching

---

## Features

✅ **Unified Pipeline** - All three modules work together seamlessly  
✅ **Multiple Pricing Models** - Black-Scholes, GBM, Jump Diffusion  
✅ **Comprehensive Greeks** - Delta, Gamma, Theta, Vega, Rho  
✅ **Advanced VaR** - Historical, Parametric, and Monte Carlo methods  
✅ **Stress Testing** - Pre-configured and custom scenarios  
✅ **Visualization** - Automatic chart generation  
✅ **Error Handling** - Robust error handling and logging  
✅ **CLI Support** - Easy command-line interface  

---

## Notes

- Built for NIFTY 50 options (`^NSEI`), but architecture is portable to other markets
- Default parameters optimized for Indian markets (risk-free rate: 6.5%)
- All volatility calculations are annualized
- Greeks are computed via finite difference (bump-and-reprice)

---

## License

This project merges code from three separate repositories:
1. Volatility-Waves-Monte-Carlo-Paths
2. Monte-Carlo-Option-Pricing-Simulator
3. Portfolio-Risk-Monte-Carlo-VaR-Engine

---

*Built for quantitative options analysis. Architecture directly portable to US markets (SPX, NDX) and brokers including Interactive Brokers and Webull.*
