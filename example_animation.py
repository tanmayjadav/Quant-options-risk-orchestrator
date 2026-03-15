"""
Example script to demonstrate Monte Carlo simulation animation
Similar to the original Monte-Carlo-Option-Pricing-Simulator
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.options_pricer import OptionsPricer

# Example parameters
spot = 18500      # Current spot price
strike = 18600    # Strike price
dte = 7          # Days to expiration
vol = 0.20       # Volatility (20%)
r = 0.065        # Risk-free rate (6.5%)
option_type = 'CE'  # Call option

# Create pricer
pricer = OptionsPricer(spot=spot, strike=strike, dte=dte, vol=vol, r=r, option_type=option_type)

# Compute prices
bs = pricer.black_scholes()
mc_gbm = pricer.monte_carlo_gbm(simulations=1000)

print("="*60)
print("OPTIONS PRICING - MONTE CARLO SIMULATION")
print("="*60)
print(f"\nSpot: ₹{spot:,.0f}")
print(f"Strike: ₹{strike:,.0f}")
print(f"DTE: {dte} days")
print(f"Volatility: {vol:.2%}")
print(f"\nBlack-Scholes Price: ₹{bs['price']:.2f}")
print(f"Monte Carlo (GBM) Price: ₹{mc_gbm['price']:.2f} ± ₹{mc_gbm['standard_error']:.2f}")
print(f"Difference: ₹{abs(mc_gbm['price'] - bs['price']):.2f}")
print("\n" + "="*60)
print("\nStarting animation...")
print("(Close the window to continue)\n")

# Show animation
print("\nStarting animation...")
print("(The animation will show 20 paths being drawn over time)")
print("(Close the window when done)\n")

pricer.animate_simulation(
    n_paths=20,           # Number of paths to animate
    save_path=None,        # Set to save as GIF: "outputs/charts/animation.gif"
    show=True,             # Display the animation
    dark_theme=True        # Use dark theme like original
)

print("\nAnimation complete!")
