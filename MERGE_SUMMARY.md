# Merge Summary

This unified project merges code from three separate repositories:

## Source Repositories

1. **Volatility-Waves-Monte-Carlo-Paths**
   - Merged into: `modules/vol_forecaster.py`
   - Key components:
     - Stochastic volatility surface generation
     - Monte Carlo path simulation
     - Volatility regime classification

2. **Monte-Carlo-Option-Pricing-Simulator**
   - Merged into: `modules/options_pricer.py`
   - Key components:
     - Black-Scholes pricing
     - Monte Carlo GBM simulation
     - Option pricing utilities

3. **Portfolio-Risk-Monte-Carlo-VaR-Engine**
   - Merged into: `modules/var_engine.py`
   - Key components:
     - VaR calculations (Historical, Parametric, Monte Carlo)
     - Risk metrics computation
     - Portfolio optimization utilities

## New Components Created

- `config.py` - Centralized configuration
- `data_loader.py` - Unified data fetching and preprocessing
- `run_pipeline.py` - Main pipeline orchestrator
- `README.md` - Comprehensive documentation
- `requirements.txt` - Unified dependencies

## Architecture Improvements

1. **Unified Interface**: All modules now work together seamlessly
2. **Configuration Management**: Centralized config for easy parameter tuning
3. **Data Layer**: Single data loader for all modules
4. **Pipeline Orchestration**: Automated end-to-end execution
5. **Error Handling**: Robust error handling throughout
6. **Visualization**: Automatic chart generation for all modules

## File Mapping

| Source Repo | Original Files | Merged Into |
|------------|---------------|-------------|
| Volatility-Waves | `stochastic_model.py`, `monte_carlo.py`, `surface_renderer.py` | `modules/vol_forecaster.py` |
| Options-Pricing | `main.py`, `utils.py` | `modules/options_pricer.py` |
| VaR-Engine | `main.py`, `monte_carlo.py`, `risk.py`, `data.py`, `optimization.py` | `modules/var_engine.py`, `data_loader.py` |

## Usage

Run the complete pipeline:
```bash
python run_pipeline.py --ticker "^NSEI" --strike 18600 --dte 7
```

Or use individual modules programmatically as shown in README.md.
