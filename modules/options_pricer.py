"""
Options Pricing Module
Prices options using Black-Scholes, Monte Carlo GBM, and Jump Diffusion models
Computes Greeks via finite difference
"""

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
import warnings
from typing import Dict, Tuple, Optional
import sys
import os

# Add parent directory to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

warnings.filterwarnings('ignore')


class OptionsPricer:
    """
    Options pricing using multiple models with Greeks calculation
    """
    
    def __init__(self, spot: float, strike: float, dte: int, vol: float, 
                 r: float = None, option_type: str = 'CE'):
        """
        Initialize options pricer
        
        Args:
            spot: Current spot price
            strike: Strike price
            dte: Days to expiration
            vol: Volatility (annualized)
            r: Risk-free rate (default from config)
            option_type: 'CE' for call, 'PE' for put
        """
        self.spot = float(spot)
        self.strike = float(strike)
        self.dte = int(dte)
        self.vol = float(vol)
        self.r = float(r) if r is not None else config.RISK_FREE_RATE
        self.option_type = option_type.upper()
        
        if self.option_type not in ['CE', 'PE', 'CALL', 'PUT']:
            raise ValueError("option_type must be 'CE'/'CALL' or 'PE'/'PUT'")
        
        # Normalize option type
        if self.option_type in ['CE', 'CALL']:
            self.option_type = 'CE'
            self.is_call = True
        else:
            self.option_type = 'PE'
            self.is_call = False
        
        # Time to expiration in years
        self.T = self.dte / 252.0
    
    def black_scholes(self) -> Dict:
        """
        Black-Scholes closed-form pricing with analytical Greeks
        
        Returns:
            Dictionary with price and Greeks
        """
        S, K, r, sigma, T = self.spot, self.strike, self.r, self.vol, self.T
        
        if T <= 0:
            # At expiration
            if self.is_call:
                price = max(S - K, 0)
            else:
                price = max(K - S, 0)
            return {
                'price': price,
                'delta': 1.0 if (self.is_call and S > K) or (not self.is_call and S < K) else 0.0,
                'gamma': 0.0,
                'theta': 0.0,
                'vega': 0.0,
                'rho': 0.0
            }
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if self.is_call:
            price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            delta = norm.cdf(d1)
        else:
            price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            delta = -norm.cdf(-d1)
        
        # Greeks
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        vega = S * norm.pdf(d1) * np.sqrt(T) / 100  # Per 1% vol change
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - 
                 r * K * np.exp(-r * T) * (norm.cdf(d2) if self.is_call else norm.cdf(-d2))) / 365
        rho = (K * T * np.exp(-r * T) * (norm.cdf(d2) if self.is_call else -norm.cdf(-d2))) / 100
        
        return {
            'price': float(price),
            'delta': float(delta),
            'gamma': float(gamma),
            'theta': float(theta),
            'vega': float(vega),
            'rho': float(rho)
        }
    
    def monte_carlo_gbm(self, simulations: int = None) -> Dict:
        """
        Monte Carlo pricing using Geometric Brownian Motion
        
        Args:
            simulations: Number of simulation paths
        
        Returns:
            Dictionary with price, standard error, and convergence data
        """
        if simulations is None:
            simulations = config.SIMULATIONS
        
        S0, K, r, sigma, T = self.spot, self.strike, self.r, self.vol, self.T
        
        # Time steps (daily)
        steps = max(1, int(self.dte))
        dt = T / steps
        
        # Generate random shocks
        np.random.seed()  # Reset seed for each call
        Z = np.random.standard_normal((simulations, steps))
        
        # GBM paths
        paths = np.zeros((simulations, steps + 1))
        paths[:, 0] = S0
        
        for i in range(simulations):
            for t in range(1, steps + 1):
                paths[i, t] = paths[i, t-1] * np.exp(
                    (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z[i, t-1]
                )
        
        # Compute payoffs
        S_T = paths[:, -1]
        if self.is_call:
            payoffs = np.maximum(S_T - K, 0)
        else:
            payoffs = np.maximum(K - S_T, 0)
        
        # Discount to present value
        price = np.exp(-r * T) * np.mean(payoffs)
        std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(simulations)
        
        # Convergence data (for plotting)
        convergence_data = []
        for n in range(100, simulations + 1, max(1, simulations // 100)):
            sample_price = np.exp(-r * T) * np.mean(payoffs[:n])
            convergence_data.append((n, sample_price))
        
        return {
            'price': float(price),
            'standard_error': float(std_error),
            'convergence_data': convergence_data,
            'paths': paths
        }
    
    def monte_carlo_jump_diffusion(self, simulations: int = None) -> Dict:
        """
        Monte Carlo pricing using Merton Jump Diffusion model
        
        Args:
            simulations: Number of simulation paths
        
        Returns:
            Dictionary with price and path matrix
        """
        if simulations is None:
            simulations = config.SIMULATIONS
        
        S0, K, r, sigma, T = self.spot, self.strike, self.r, self.vol, self.T
        
        # Jump parameters
        lambda_j = config.JUMP_LAMBDA
        mu_j = config.JUMP_MU
        sigma_j = config.JUMP_SIGMA
        
        # Time steps
        steps = max(1, int(self.dte))
        dt = T / steps
        
        # Generate paths
        np.random.seed()  # Reset seed
        paths = np.zeros((simulations, steps + 1))
        paths[:, 0] = S0
        
        for i in range(simulations):
            S = S0
            for t in range(1, steps + 1):
                # Poisson jumps
                N = np.random.poisson(lambda_j * dt)
                jump_sum = 0
                if N > 0:
                    jump_sizes = np.random.normal(mu_j, sigma_j, N)
                    jump_sum = np.sum(jump_sizes)
                
                # GBM component
                Z = np.random.standard_normal()
                dS = (r - 0.5 * sigma ** 2 - lambda_j * (np.exp(mu_j + 0.5 * sigma_j ** 2) - 1)) * dt + \
                     sigma * np.sqrt(dt) * Z + jump_sum
                
                S = S * np.exp(dS)
                paths[i, t] = S
        
        # Compute payoffs
        S_T = paths[:, -1]
        if self.is_call:
            payoffs = np.maximum(S_T - K, 0)
        else:
            payoffs = np.maximum(K - S_T, 0)
        
        price = np.exp(-r * T) * np.mean(payoffs)
        std_error = np.exp(-r * T) * np.std(payoffs) / np.sqrt(simulations)
        
        return {
            'price': float(price),
            'standard_error': float(std_error),
            'paths': paths
        }
    
    def greeks_finite_difference(self) -> Dict:
        """
        Compute Greeks using finite difference (bump and reprice)
        
        Returns:
            Dictionary with all Greeks
        """
        # Base price
        base_price = self.black_scholes()['price']
        
        # Delta: bump spot +/- bump_size
        bump_spot = config.GREEKS_BUMP_SIZE['delta']
        self.spot += bump_spot
        price_up = self.black_scholes()['price']
        self.spot -= 2 * bump_spot
        price_down = self.black_scholes()['price']
        self.spot += bump_spot  # Restore
        
        delta = (price_up - price_down) / (2 * bump_spot)
        
        # Gamma: second order derivative
        gamma = (price_up - 2 * base_price + price_down) / (bump_spot ** 2)
        
        # Theta: bump DTE by -1 day
        bump_dte = config.GREEKS_BUMP_SIZE['theta']
        self.dte -= bump_dte
        self.T = self.dte / 252.0
        price_theta = self.black_scholes()['price']
        self.dte += bump_dte  # Restore
        self.T = self.dte / 252.0
        
        theta = (price_theta - base_price) / bump_dte
        
        # Vega: bump vol by +/- bump_size
        bump_vol = config.GREEKS_BUMP_SIZE['vega']
        self.vol += bump_vol
        price_vol_up = self.black_scholes()['price']
        self.vol -= 2 * bump_vol
        price_vol_down = self.black_scholes()['price']
        self.vol += bump_vol  # Restore
        
        vega = (price_vol_up - price_vol_down) / (2 * bump_vol)
        
        # Rho: bump risk-free rate
        bump_r = 0.001  # 10 bps
        self.r += bump_r
        price_rho_up = self.black_scholes()['price']
        self.r -= 2 * bump_r
        price_rho_down = self.black_scholes()['price']
        self.r += bump_r  # Restore
        
        rho = (price_rho_up - price_rho_down) / (2 * bump_r)
        
        return {
            'delta': float(delta),
            'gamma': float(gamma),
            'theta': float(theta),
            'vega': float(vega),
            'rho': float(rho)
        }
    
    def convergence_analysis(self, save_path: str = "outputs/charts/convergence.png"):
        """
        Run convergence analysis: MC price vs BS price as simulations increase
        
        Args:
            save_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        bs_price = self.black_scholes()['price']
        
        # Run MC from min to max simulations
        sim_range = range(config.CONVERGENCE_MIN_SIMS, 
                         config.CONVERGENCE_MAX_SIMS + 1, 
                         config.CONVERGENCE_STEP)
        
        mc_prices = []
        for n_sims in sim_range:
            mc_result = self.monte_carlo_gbm(simulations=n_sims)
            mc_prices.append(mc_result['price'])
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(sim_range, mc_prices, 'b-', linewidth=2, label='Monte Carlo Price')
        ax.axhline(y=bs_price, color='r', linestyle='--', linewidth=2, label=f'Black-Scholes: {bs_price:.4f}')
        ax.set_xlabel('Number of Simulations', fontsize=12)
        ax.set_ylabel('Option Price', fontsize=12)
        ax.set_title('Monte Carlo Convergence Analysis', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Convergence analysis plot saved to {save_path}")
    
    def sensitivity_heatmap(self, save_path: str = "outputs/charts/sensitivity_heatmap.png"):
        """
        Create sensitivity heatmap: option price vs DTE × IV
        
        Args:
            save_path: Path to save the plot
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Create grid
        dte_range = np.linspace(config.HEATMAP_DTE_RANGE[0], 
                               config.HEATMAP_DTE_RANGE[1], 
                               config.HEATMAP_RESOLUTION)
        iv_range = np.linspace(config.HEATMAP_IV_RANGE[0], 
                              config.HEATMAP_IV_RANGE[1], 
                              config.HEATMAP_RESOLUTION)
        
        price_matrix = np.zeros((len(iv_range), len(dte_range)))
        
        # Store original values
        orig_dte = self.dte
        orig_vol = self.vol
        
        # Compute prices for each combination
        for i, iv in enumerate(iv_range):
            for j, dte in enumerate(dte_range):
                self.vol = iv
                self.dte = int(dte)
                self.T = self.dte / 252.0
                price_matrix[i, j] = self.black_scholes()['price']
        
        # Restore original values
        self.dte = orig_dte
        self.vol = orig_vol
        self.T = self.dte / 252.0
        
        # Plot heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        im = ax.imshow(price_matrix, aspect='auto', origin='lower', 
                      cmap='viridis', interpolation='bilinear')
        
        # Set ticks
        dte_ticks = np.linspace(0, len(dte_range) - 1, 6).astype(int)
        iv_ticks = np.linspace(0, len(iv_range) - 1, 6).astype(int)
        ax.set_xticks(dte_ticks)
        ax.set_xticklabels([f"{dte_range[i]:.0f}" for i in dte_ticks])
        ax.set_yticks(iv_ticks)
        ax.set_yticklabels([f"{iv_range[i]:.2f}" for i in iv_ticks])
        
        ax.set_xlabel('Days to Expiration', fontsize=12)
        ax.set_ylabel('Implied Volatility', fontsize=12)
        ax.set_title(f'Option Price Sensitivity Heatmap ({self.option_type})', 
                    fontsize=14, fontweight='bold')
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Option Price', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Sensitivity heatmap saved to {save_path}")
    
    def animate_simulation(self, n_paths: int = 20, save_path: Optional[str] = None, 
                          show: bool = True, dark_theme: bool = True):
        """
        Animate Monte Carlo simulation paths with real-time price updates
        Similar to the original Monte-Carlo-Option-Pricing-Simulator animation
        
        Args:
            n_paths: Number of paths to animate (default: 20)
            save_path: Path to save animation as GIF (optional)
            show: Whether to display the animation (default: True)
            dark_theme: Use dark theme like original (default: True)
        """
        # CRITICAL: Set interactive backend BEFORE creating any figures
        backend_switched = False
        if show:
            import matplotlib
            current_backend = matplotlib.get_backend()
            print(f"  Current matplotlib backend: {current_backend}")
            
            if current_backend.lower() in ['agg', 'svg', 'pdf', 'ps']:
                # Force switch to interactive backend
                backends_to_try = ['TkAgg', 'Qt5Agg', 'Qt4Agg']
                for backend_name in backends_to_try:
                    try:
                        matplotlib.use(backend_name, force=True)
                        print(f"  ✓ Switched to {backend_name} backend")
                        backend_switched = True
                        break
                    except Exception as e:
                        print(f"  ✗ Failed to set {backend_name}: {e}")
                        continue
                
                if not backend_switched:
                    print(f"  ⚠ WARNING: Could not set interactive backend!")
                    print(f"  Animation may not display. Install tkinter or PyQt5.")
                    print(f"  Try: pip install tk")
                    print(f"  Or manually set: set MPLBACKEND=TkAgg (Windows)")
                    # Don't return - try anyway, might work
            else:
                print(f"  ✓ Using interactive backend: {current_backend}")
        
        # Set dark theme if requested
        if dark_theme:
            plt.style.use('dark_background')
            plt.rcParams['axes.labelcolor'] = 'white'
            plt.rcParams['xtick.color'] = 'white'
            plt.rcParams['ytick.color'] = 'white'
            plt.rcParams['axes.edgecolor'] = 'white'
            plt.rcParams['figure.facecolor'] = '#222222'
            plt.rcParams['axes.facecolor'] = '#222222'
            plt.rcParams['savefig.facecolor'] = '#222222'
        
        # Generate paths using GBM
        S0, K, r, sigma, T = self.spot, self.strike, self.r, self.vol, self.T
        
        # Use daily steps like the original (252 steps per year, or scale with DTE)
        # For better animation, use at least daily granularity
        steps = max(int(self.dte), 30)  # Minimum 30 steps for smooth animation
        # If DTE is small, use more granular steps (e.g., hourly for short DTE)
        if self.dte <= 7:
            steps = self.dte * 4  # 4 steps per day for short DTE
        elif self.dte <= 30:
            steps = self.dte * 2  # 2 steps per day for medium DTE
        else:
            steps = int(self.dte)  # Daily for longer DTE
        
        dt = T / steps
        
        # Generate more paths than we'll animate (for accurate pricing)
        total_paths = max(n_paths, 1000)  # Use at least 1000 for pricing accuracy
        np.random.seed()  # Reset seed
        Z = np.random.standard_normal((total_paths, steps))
        
        # GBM paths
        paths = np.zeros((total_paths, steps + 1))
        paths[:, 0] = S0
        
        for i in range(total_paths):
            for t in range(1, steps + 1):
                paths[i, t] = paths[i, t-1] * np.exp(
                    (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z[i, t-1]
                )
        
        # Time axis in days (matching original style but scaled to DTE)
        t_axis = np.linspace(0, self.dte, steps + 1)
        
        # Compute prices using all paths
        S_T = paths[:, -1]
        if self.is_call:
            payoffs = np.maximum(S_T - K, 0)
        else:
            payoffs = np.maximum(K - S_T, 0)
        
        mc_price = np.exp(-r * T) * np.mean(payoffs)
        bs_result = self.black_scholes()
        bs_price = bs_result['price']
        diff = mc_price - bs_price
        
        # Prepare paths for animation (use first n_paths)
        paths_to_animate = paths[:n_paths, :]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.set_title('Monte Carlo Stock Price Simulation', fontsize=16, 
                    color='white' if dark_theme else 'black')
        ax.set_xlabel('Time (days)', fontsize=12)
        ax.set_ylabel('Stock Price', fontsize=12)
        
        # Set limits
        ax.set_xlim(0, self.dte)
        ax.set_ylim(np.min(paths_to_animate) * 0.95, np.max(paths_to_animate) * 1.05)
        
        # Add strike line
        ax.axhline(y=K, color='yellow', linestyle='--', linewidth=2, alpha=0.7, label=f'Strike: ₹{K:,.0f}')
        
        # Parameters text box
        params_text = (f"Spot: ₹{S0:,.0f}\n"
                      f"Strike: ₹{K:,.0f}\n"
                      f"Volatility: {sigma:.2%}\n"
                      f"Risk-free rate: {r:.2%}\n"
                      f"DTE: {self.dte} days\n"
                      f"Type: {self.option_type}")
        param_box = ax.text(0.02, 0.95, params_text, transform=ax.transAxes, 
                           fontsize=11, color='white' if dark_theme else 'black',
                           va='top', bbox=dict(facecolor='#333333' if dark_theme else '#f0f0f0', 
                                             alpha=0.8, edgecolor='white' if dark_theme else 'black'))
        
        # Price display box
        price_box = ax.text(0.98, 0.95, '', transform=ax.transAxes, 
                           fontsize=11, color='white' if dark_theme else 'black',
                           va='top', ha='right',
                           bbox=dict(facecolor='#333333' if dark_theme else '#f0f0f0',
                                   alpha=0.8, edgecolor='white' if dark_theme else 'black'))
        
        # Plot lines for animation
        lines = [ax.plot([], [], lw=1.5, alpha=0.6)[0] for _ in range(n_paths)]
        
        # Color paths by final value relative to strike
        colors = []
        for i in range(n_paths):
            final_price = paths_to_animate[i, -1]
            if self.is_call:
                # Green if ITM, red if OTM
                color = 'green' if final_price > K else 'red'
            else:
                # Green if ITM, red if OTM
                color = 'green' if final_price < K else 'red'
            colors.append(color)
            lines[i].set_color(color)
        
        # Animation function
        def animate(frame):
            # Update paths up to current frame
            for j, line in enumerate(lines):
                # Ensure we don't go beyond array bounds
                frame_idx = min(frame, steps)
                line.set_data(t_axis[:frame_idx+1], paths_to_animate[j, :frame_idx+1])
            
            # Update price box with current prices
            if frame < steps:
                price_text = (f"MC Price: ₹{mc_price:.2f}\n"
                            f"BS Price: ₹{bs_price:.2f}\n"
                            f"Difference: ₹{diff:.2f}\n"
                            f"Frame: {frame}/{steps}\n"
                            f"Paths: {n_paths}/{total_paths}")
            else:
                price_text = (f"MC Price: ₹{mc_price:.2f}\n"
                            f"BS Price: ₹{bs_price:.2f}\n"
                            f"Difference: ₹{diff:.2f}\n"
                            f"Frame: {steps}/{steps}\n"
                            f"Paths: {n_paths}/{total_paths}\n"
                            f"✓ Complete")
            
            price_box.set_text(price_text)
            
            return lines + [price_box, param_box]
        
        # Create animation - use smaller interval for smoother animation
        # Original uses interval=20, but we'll use 10 for smoother playback
        ani = animation.FuncAnimation(fig, animate, frames=steps+1, 
                                     interval=10, blit=False, repeat=True)
        
        # Add legend
        ax.legend(loc='upper left')
        
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            try:
                # Try to save as GIF (requires pillow)
                ani.save(save_path, writer='pillow', fps=30)
                print(f"Animation saved to {save_path}")
            except Exception as e:
                print(f"Could not save animation as GIF: {e}")
                print("Install pillow: pip install pillow")
        
        # Show if requested
        if show:
            print(f"  Displaying animation window...")
            print(f"  (Close the window to continue)")
            print(f"  Backend: {matplotlib.get_backend()}")
            try:
                # Force figure to be shown
                fig.show()  # Explicitly show the figure first
                # Show with blocking to keep window open
                plt.show(block=True)  # block=True ensures it waits for window to close
                print(f"  Animation window closed.")
            except Exception as e:
                print(f"  ✗ Error showing animation: {e}")
                import traceback
                traceback.print_exc()
                print(f"\n  Troubleshooting:")
                print(f"  1. Check if tkinter is installed: python -c 'import tkinter'")
                print(f"  2. Try setting backend: set MPLBACKEND=TkAgg")
                print(f"  3. Run example_animation.py to test separately")
        else:
            plt.close()
        
        return ani


if __name__ == "__main__":
    # Test the options pricer
    pricer = OptionsPricer(spot=18500, strike=18600, dte=7, vol=0.20, option_type='CE')
    
    bs = pricer.black_scholes()
    print(f"Black-Scholes Price: {bs['price']:.2f}")
    print(f"Delta: {bs['delta']:.4f}, Gamma: {bs['gamma']:.4f}")
    
    mc_gbm = pricer.monte_carlo_gbm(simulations=1000)
    print(f"MC (GBM) Price: {mc_gbm['price']:.2f} ± {mc_gbm['standard_error']:.2f}")
    
    mc_jump = pricer.monte_carlo_jump_diffusion(simulations=1000)
    print(f"MC (Jump) Price: {mc_jump['price']:.2f} ± {mc_jump['standard_error']:.2f}")
    
    greeks = pricer.greeks_finite_difference()
    print(f"Greeks: {greeks}")
