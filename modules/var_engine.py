"""
Portfolio VaR Engine Module
Computes Value-at-Risk using historical, parametric, and Monte Carlo methods
Includes stress testing capabilities
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from typing import Dict, List, Optional
import sys
import os

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

warnings.filterwarnings('ignore')


class VaREngine:
    """
    Portfolio Value-at-Risk calculation engine
    """
    
    def __init__(self, returns: pd.Series, vol_surface: Dict, 
                 positions: List[Dict], spot_price: float):
        """
        Initialize VaR engine
        
        Args:
            returns: Historical log returns (pandas Series)
            vol_surface: Output from VolatilityForecaster (dict with path_matrix, mean_vol, etc.)
            positions: List of position dicts with keys: 'type' (CE/PE), 'quantity', 'entry_price', 'strike', 'dte'
            spot_price: Current spot price
        """
        self.returns = returns.dropna()
        self.vol_surface = vol_surface
        self.positions = positions
        self.spot_price = spot_price
        
        # Validate positions
        for pos in positions:
            required_keys = ['type', 'quantity', 'entry_price', 'strike', 'dte']
            if not all(key in pos for key in required_keys):
                raise ValueError(f"Position missing required keys: {required_keys}")
    
    def _compute_portfolio_value(self, spot: float, vol: float, time_horizon: float = 1.0) -> float:
        """
        Compute current portfolio value using Black-Scholes
        
        Args:
            spot: Current spot price
            vol: Current volatility
            time_horizon: Time horizon in days (default 1 day)
        
        Returns:
            Total portfolio value
        """
        from .options_pricer import OptionsPricer
        
        total_value = 0.0
        
        for pos in self.positions:
            pricer = OptionsPricer(
                spot=spot,
                strike=pos['strike'],
                dte=int(pos['dte'] - time_horizon),
                vol=vol,
                option_type=pos['type']
            )
            
            current_price = pricer.black_scholes()['price']
            position_value = pos['quantity'] * current_price
            total_value += position_value
        
        return total_value
    
    def historical_var(self, confidence: float = 0.99) -> Dict:
        """
        Historical VaR: empirical percentile of loss distribution
        
        Args:
            confidence: Confidence level (e.g., 0.99 for 99%)
        
        Returns:
            Dictionary with VaR metrics
        """
        # Compute portfolio returns (assuming positions are delta-weighted)
        # Simplified: use returns directly for portfolio
        portfolio_returns = -self.returns.values  # Negative for losses
        
        # Compute VaR at different horizons
        var_1d = np.percentile(portfolio_returns, (1 - confidence) * 100)
        var_10d = var_1d * np.sqrt(10)  # Scale by sqrt of time
        
        # Expected Shortfall (CVaR)
        threshold = np.percentile(portfolio_returns, (1 - confidence) * 100)
        tail_losses = portfolio_returns[portfolio_returns <= threshold]
        expected_shortfall = np.mean(tail_losses) if len(tail_losses) > 0 else var_1d
        
        # Breach rate (backtesting)
        breach_rate = np.sum(portfolio_returns <= var_1d) / len(portfolio_returns)
        
        return {
            'var_1d': float(var_1d),
            'var_10d': float(var_10d),
            'expected_shortfall': float(expected_shortfall),
            'breach_rate': float(breach_rate),
            'method': 'historical'
        }
    
    def parametric_var(self, confidence: float = 0.99) -> Dict:
        """
        Parametric VaR: variance-covariance method using forecasted vol
        
        Args:
            confidence: Confidence level
        
        Returns:
            Dictionary with VaR metrics
        """
        # Use forecasted volatility from vol_surface
        forecasted_vol = self.vol_surface.get('mean_vol', np.std(self.returns) * np.sqrt(252))
        
        # Mean return (annualized)
        mean_return = np.mean(self.returns) * 252
        
        # Z-score for confidence level
        from scipy.stats import norm
        z_score = norm.ppf(1 - confidence)
        
        # Parametric VaR (1-day)
        var_1d = -(mean_return / 252 + forecasted_vol / np.sqrt(252) * z_score)
        
        # Scale to 10-day
        var_10d = var_1d * np.sqrt(10)
        
        # Expected Shortfall (for normal distribution)
        expected_shortfall = var_1d * (norm.pdf(z_score) / (1 - confidence))
        
        # Breach rate (theoretical)
        breach_rate = 1 - confidence
        
        return {
            'var_1d': float(var_1d),
            'var_10d': float(var_10d),
            'expected_shortfall': float(expected_shortfall),
            'breach_rate': float(breach_rate),
            'method': 'parametric'
        }
    
    def monte_carlo_var(self, confidence: float = 0.99, 
                       simulations: int = None, horizon: int = 1) -> Dict:
        """
        Monte Carlo VaR: simulate P&L distribution using vol_surface paths
        
        Args:
            confidence: Confidence level
            simulations: Number of simulations (default from config)
            horizon: Time horizon in days
        
        Returns:
            Dictionary with VaR metrics
        """
        if simulations is None:
            simulations = config.SIMULATIONS
        
        # Get volatility paths from vol_surface
        if 'path_matrix' not in self.vol_surface:
            raise ValueError("vol_surface must contain 'path_matrix' from VolatilityForecaster")
        
        vol_paths = self.vol_surface['path_matrix']
        n_paths, n_days = vol_paths.shape
        
        # Use available paths or sample
        if n_paths < simulations:
            # Sample with replacement
            path_indices = np.random.choice(n_paths, simulations, replace=True)
        else:
            path_indices = np.random.choice(n_paths, simulations, replace=False)
        
        # Simulate P&L for each path
        pnl_distribution = []
        
        for i, path_idx in enumerate(path_indices):
            # Get volatility at horizon
            vol_at_horizon = vol_paths[path_idx, min(horizon - 1, n_days - 1)]
            
            # Simulate spot price movement using GBM
            dt = horizon / 252.0
            Z = np.random.standard_normal()
            spot_future = self.spot_price * np.exp(
                (config.RISK_FREE_RATE - 0.5 * vol_at_horizon ** 2) * dt +
                vol_at_horizon * np.sqrt(dt) * Z
            )
            
            # Compute portfolio value change
            current_value = self._compute_portfolio_value(self.spot_price, vol_at_horizon, 0)
            future_value = self._compute_portfolio_value(spot_future, vol_at_horizon, horizon)
            pnl = future_value - current_value
            pnl_distribution.append(pnl)
        
        pnl_array = np.array(pnl_distribution)
        
        # Compute VaR
        var_1d = -np.percentile(pnl_array, (1 - confidence) * 100)
        var_10d = var_1d * np.sqrt(10)  # Scale by sqrt of time
        
        # Expected Shortfall (CVaR)
        threshold = -var_1d
        tail_losses = pnl_array[pnl_array <= -var_1d]
        expected_shortfall = -np.mean(tail_losses) if len(tail_losses) > 0 else var_1d
        
        # Breach rate
        breach_rate = np.sum(pnl_array <= -var_1d) / len(pnl_array)
        
        return {
            'var_1d': float(var_1d),
            'var_10d': float(var_10d),
            'expected_shortfall': float(expected_shortfall),
            'breach_rate': float(breach_rate),
            'method': 'monte_carlo',
            'pnl_distribution': pnl_array
        }
    
    def stress_test(self, scenario: str = "COVID_CRASH") -> Dict:
        """
        Apply stress test scenarios to portfolio
        
        Args:
            scenario: Stress scenario name ('2008_CRISIS', 'COVID_CRASH', or 'CUSTOM')
        
        Returns:
            Dictionary with stress test results
        """
        if scenario not in config.STRESS_SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}. Available: {list(config.STRESS_SCENARIOS.keys())}")
        
        stress_params = config.STRESS_SCENARIOS[scenario]
        
        # Apply shocks
        stressed_vol = self.vol_surface.get('mean_vol', 0.20) * (1 + stress_params['vol_spike'])
        stressed_spot = self.spot_price * (1 + stress_params['spot_drop'])
        
        # Compute portfolio value under stress
        current_value = self._compute_portfolio_value(self.spot_price, 
                                                     self.vol_surface.get('mean_vol', 0.20), 0)
        stressed_value = self._compute_portfolio_value(stressed_spot, stressed_vol, 0)
        
        loss = current_value - stressed_value
        
        return {
            'scenario': scenario,
            'current_value': float(current_value),
            'stressed_value': float(stressed_value),
            'loss': float(loss),
            'vol_shock': stress_params['vol_spike'],
            'spot_shock': stress_params['spot_drop']
        }
    
    def plot_var_distribution(self, save_path: str = "outputs/charts/var_distribution.png",
                            confidence: float = 0.99):
        """
        Plot P&L distribution with VaR and Expected Shortfall markers
        
        Args:
            save_path: Path to save the plot
            confidence: Confidence level for VaR
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Get P&L distribution from Monte Carlo VaR
        mc_result = self.monte_carlo_var(confidence=confidence)
        pnl_dist = mc_result.get('pnl_distribution', np.array([]))
        
        if len(pnl_dist) == 0:
            # Fallback: use historical returns
            pnl_dist = -self.returns.values * 1000  # Scale for visualization
        
        var_1d = mc_result['var_1d']
        expected_shortfall = mc_result['expected_shortfall']
        
        # Plot histogram
        fig, ax = plt.subplots(figsize=(12, 6))
        n, bins, patches = ax.hist(pnl_dist, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        
        # Mark VaR line
        ax.axvline(x=-var_1d, color='red', linestyle='--', linewidth=2, 
                  label=f'VaR ({confidence*100:.1f}%): ₹{var_1d:,.0f}')
        
        # Mark Expected Shortfall
        ax.axvline(x=-expected_shortfall, color='orange', linestyle='--', linewidth=2,
                  label=f'Expected Shortfall: ₹{expected_shortfall:,.0f}')
        
        # Color tail region
        for i, patch in enumerate(patches):
            if bins[i] <= -var_1d:
                patch.set_facecolor('red')
                patch.set_alpha(0.5)
        
        ax.set_xlabel('P&L (₹)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Portfolio P&L Distribution with VaR', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"VaR distribution plot saved to {save_path}")


if __name__ == "__main__":
    # Test the VaR engine
    from data_loader import DataLoader
    from vol_forecaster import VolatilityForecaster
    
    loader = DataLoader(ticker="^NSEI", lookback_days=252)
    data = loader.fetch_data()
    clean_df = loader.get_clean_dataframe()
    
    forecaster = VolatilityForecaster(clean_df, lookback_window=252)
    vol_surface = forecaster.forecast(horizon=30, simulations=1000)
    
    # Sample positions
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
    
    hist_var = var_engine.historical_var(confidence=0.99)
    print(f"Historical VaR (99%): ₹{hist_var['var_1d']:,.2f}")
    
    mc_var = var_engine.monte_carlo_var(confidence=0.99, simulations=1000)
    print(f"Monte Carlo VaR (99%): ₹{mc_var['var_1d']:,.2f}")
    
    stress = var_engine.stress_test(scenario="COVID_CRASH")
    print(f"Stress Test Loss: ₹{stress['loss']:,.2f}")
