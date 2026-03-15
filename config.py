"""
Configuration file for Options Risk Engine
Contains all parameters for volatility forecasting, options pricing, and VaR calculations
"""

# Market Parameters
TICKER = "^NSEI"  # NIFTY 50
RISK_FREE_RATE = 0.065

# Options Parameters
DEFAULT_DTE = [7, 14, 30]  # Days to expiration
STRIKE_OFFSET_OPTIONS = ["ATM", "+1%", "-1%"]  # Strike offset options

# Monte Carlo Parameters
SIMULATIONS = 10000  # Number of Monte Carlo simulations

# VaR Parameters
VAR_CONFIDENCE_LEVELS = [0.95, 0.99, 0.999]  # VaR confidence levels

# Historical Data Parameters
LOOKBACK_PERIOD = 252  # Days for historical analysis

# Volatility Regime Thresholds (percentile-based)
VOL_REGIME_THRESHOLDS = {
    "LOW": 25,      # < 25th percentile
    "NORMAL": 65,   # 25th - 65th percentile
    "HIGH": 85,     # 65th - 85th percentile
    "EXTREME": 100  # > 85th percentile
}

# Jump Diffusion Parameters (Merton Model)
JUMP_LAMBDA = 0.75      # Poisson jump intensity
JUMP_MU = -0.02         # Mean jump size
JUMP_SIGMA = 0.03       # Jump volatility

# Stress Test Scenarios
STRESS_SCENARIOS = {
    "2008_CRISIS": {
        "vol_spike": 1.5,    # +150% volatility
        "spot_drop": -0.40   # -40% spot price
    },
    "COVID_CRASH": {
        "vol_spike": 2.0,    # +200% volatility
        "spot_drop": -0.35   # -35% spot price
    },
    "CUSTOM": {
        "vol_spike": 1.0,    # User-defined
        "spot_drop": 0.0     # User-defined
    }
}

# Greeks Calculation Parameters
GREEKS_BUMP_SIZE = {
    "delta": 1.0,      # Spot bump for delta
    "gamma": 1.0,      # Spot bump for gamma
    "theta": 1,        # Days bump for theta
    "vega": 0.01       # Volatility bump for vega
}

# Convergence Analysis Parameters
CONVERGENCE_MIN_SIMS = 100
CONVERGENCE_MAX_SIMS = 10000
CONVERGENCE_STEP = 100

# Sensitivity Heatmap Parameters
HEATMAP_DTE_RANGE = (1, 30)      # Days to expiration range
HEATMAP_IV_RANGE = (0.1, 0.6)    # Implied volatility range
HEATMAP_RESOLUTION = 30           # Number of points per axis
