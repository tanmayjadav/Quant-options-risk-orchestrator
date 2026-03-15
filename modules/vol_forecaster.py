"""
Volatility Forecasting Module
Forecasts forward volatility using Monte Carlo simulation and regime classification
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from typing import Dict, Tuple, Optional
import sys
import os

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

warnings.filterwarnings('ignore')


class VolatilityForecaster:
    """
    Forecasts volatility using Monte Carlo simulation and regime classification
    """
    
    def __init__(self, historical_data: pd.DataFrame, lookback_window: int = 252):
        """
        Initialize volatility forecaster
        
        Args:
            historical_data: DataFrame with 'log_returns' column
            lookback_window: Window size for rolling percentile calculation
        """
        self.historical_data = historical_data.copy()
        self.lookback_window = lookback_window
        
        if 'log_returns' not in historical_data.columns:
            raise ValueError("historical_data must contain 'log_returns' column")
        
        # Compute rolling volatility
        self.returns = historical_data['log_returns']
        self.rolling_vol = self.returns.rolling(window=30).std() * np.sqrt(252)
        self.rolling_vol = self.rolling_vol.dropna()
        
        # Current realized volatility
        self.current_vol = self.rolling_vol.iloc[-1] if len(self.rolling_vol) > 0 else 0.20
        
        # Results storage
        self.vol_percentile = None
        self.regime = None
        self.path_matrix = None
        self.mean_vol = None
        self.confidence_interval = None
    
    def compute_vol_percentile(self) -> int:
        """
        Compute rolling volatility percentile rank (252-day window)
        
        Returns:
            Percentile rank (0-100)
        """
        if len(self.rolling_vol) < self.lookback_window:
            # Use available data if less than lookback_window
            vol_history = self.rolling_vol.values
        else:
            vol_history = self.rolling_vol.iloc[-self.lookback_window:].values
        
        # Compute percentile rank of current vol
        percentile = (np.sum(vol_history <= self.current_vol) / len(vol_history)) * 100
        self.vol_percentile = int(percentile)
        
        return self.vol_percentile
    
    def classify_regime(self) -> str:
        """
        Classify current volatility regime based on percentile thresholds
        
        Returns:
            Regime string: 'LOW', 'NORMAL', 'HIGH', or 'EXTREME'
        """
        if self.vol_percentile is None:
            self.compute_vol_percentile()
        
        percentile = self.vol_percentile
        
        if percentile < config.VOL_REGIME_THRESHOLDS["LOW"]:
            regime = "LOW"
        elif percentile < config.VOL_REGIME_THRESHOLDS["NORMAL"]:
            regime = "NORMAL"
        elif percentile < config.VOL_REGIME_THRESHOLDS["HIGH"]:
            regime = "HIGH"
        else:
            regime = "EXTREME"
        
        self.regime = regime
        return regime
    
    def forecast(self, horizon: int = 30, simulations: int = None) -> Dict:
        """
        Run Monte Carlo simulation of forward volatility paths
        
        Uses GBM on log-volatility (vol-of-vol model)
        
        Args:
            horizon: Forecast horizon in days
            simulations: Number of simulation paths (default from config)
        
        Returns:
            Dictionary with forecast results:
            - mean_vol: Mean forecasted volatility
            - vol_percentile: Current percentile rank
            - regime: Current regime classification
            - path_matrix: Array of shape (simulations, horizon)
            - confidence_interval: Tuple of (5th, 95th) percentile bands
        """
        if simulations is None:
            simulations = config.SIMULATIONS
        
        # Compute percentile and regime
        self.compute_vol_percentile()
        self.classify_regime()
        
        # Estimate vol-of-vol from historical data
        if len(self.rolling_vol) > 30:
            vol_returns = np.diff(np.log(self.rolling_vol.iloc[-252:].values))
            vol_of_vol = np.std(vol_returns) * np.sqrt(252) if len(vol_returns) > 0 else 0.3
        else:
            vol_of_vol = 0.3  # Default vol-of-vol
        
        # Mean reversion speed (theta)
        theta = 0.1  # Mean reversion parameter
        
        # Long-term mean volatility (from historical average)
        if len(self.rolling_vol) > 0:
            vol_mean = np.mean(self.rolling_vol.iloc[-252:].values)
        else:
            vol_mean = self.current_vol
        
        # Initialize path matrix
        self.path_matrix = np.zeros((simulations, horizon))
        
        # Starting volatility for all paths
        log_vol_0 = np.log(self.current_vol)
        
        # Time step (daily)
        dt = 1.0 / 252.0
        
        # Generate paths using GBM on log-volatility
        for i in range(simulations):
            log_vol = log_vol_0
            for t in range(horizon):
                # Mean-reverting log-volatility process
                dW = np.random.normal(0, 1)
                d_log_vol = theta * (np.log(vol_mean) - log_vol) * dt + vol_of_vol * np.sqrt(dt) * dW
                log_vol = log_vol + d_log_vol
                
                # Convert back to volatility and store
                vol = np.exp(log_vol)
                # Clip to reasonable bounds
                vol = np.clip(vol, 0.01, 2.0)
                self.path_matrix[i, t] = vol
        
        # Compute statistics
        self.mean_vol = np.mean(self.path_matrix[:, -1])  # Mean at horizon
        self.confidence_interval = (
            np.percentile(self.path_matrix[:, -1], 5),
            np.percentile(self.path_matrix[:, -1], 95)
        )
        
        return {
            'mean_vol': float(self.mean_vol),
            'vol_percentile': self.vol_percentile,
            'regime': self.regime,
            'path_matrix': self.path_matrix,
            'confidence_interval': self.confidence_interval,
            'current_vol': float(self.current_vol)
        }
    
    def plot(self, save_path: str = "outputs/charts/vol_forecast.png", horizon: int = 30):
        """
        Plot volatility forecast paths
        
        Args:
            save_path: Path to save the plot
            horizon: Forecast horizon to plot
        """
        if self.path_matrix is None:
            raise ValueError("Must call forecast() before plotting")
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot all paths in light gray
        time_axis = np.arange(horizon)
        for i in range(min(100, len(self.path_matrix))):  # Plot subset for clarity
            ax.plot(time_axis, self.path_matrix[i, :horizon], 
                   color='lightgray', alpha=0.1, linewidth=0.5)
        
        # Plot mean path in blue
        mean_path = np.mean(self.path_matrix[:, :horizon], axis=0)
        ax.plot(time_axis, mean_path, color='blue', linewidth=2, label='Mean Path')
        
        # Plot confidence bands
        lower_band = np.percentile(self.path_matrix[:, :horizon], 5, axis=0)
        upper_band = np.percentile(self.path_matrix[:, :horizon], 95, axis=0)
        ax.plot(time_axis, lower_band, 'b--', linewidth=1.5, alpha=0.7, label='5th/95th Percentile')
        ax.plot(time_axis, upper_band, 'b--', linewidth=1.5, alpha=0.7)
        
        # Mark current volatility
        ax.axhline(y=self.current_vol, color='red', linestyle=':', 
                  linewidth=2, label=f'Current Vol: {self.current_vol:.2%}')
        
        # Add regime label with color
        regime_colors = {
            'LOW': 'green',
            'NORMAL': 'blue',
            'HIGH': 'orange',
            'EXTREME': 'red'
        }
        regime_color = regime_colors.get(self.regime, 'black')
        ax.text(0.02, 0.95, f'Regime: {self.regime}\nPercentile: {self.vol_percentile}th',
               transform=ax.transAxes, fontsize=12, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor=regime_color, alpha=0.3))
        
        ax.set_xlabel('Days Ahead', fontsize=12)
        ax.set_ylabel('Volatility', fontsize=12)
        ax.set_title('Volatility Forecast - Monte Carlo Paths', fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Volatility forecast plot saved to {save_path}")


if __name__ == "__main__":
    # Test the volatility forecaster
    from data_loader import DataLoader
    
    loader = DataLoader(ticker="^NSEI", lookback_days=252)
    data = loader.fetch_data()
    clean_df = loader.get_clean_dataframe()
    
    forecaster = VolatilityForecaster(clean_df, lookback_window=252)
    result = forecaster.forecast(horizon=30, simulations=1000)
    
    print(f"Mean Vol: {result['mean_vol']:.4f}")
    print(f"Regime: {result['regime']}")
    print(f"Percentile: {result['vol_percentile']}th")
    
    forecaster.plot()
