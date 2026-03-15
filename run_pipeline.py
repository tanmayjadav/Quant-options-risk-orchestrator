"""
Main Pipeline Runner
Runs the complete options risk engine pipeline: data → volatility → pricing → VaR
"""

import argparse
import sys
import os
from datetime import datetime
import warnings

# Ensure matplotlib uses interactive backend for animations (must be before matplotlib imports)
# This is a fallback - the animation method will also try to set it
import matplotlib
current_backend = matplotlib.get_backend()
if current_backend.lower() in ['agg', 'svg', 'pdf', 'ps']:
    backends_to_try = ['TkAgg', 'Qt5Agg', 'Qt4Agg']
    for backend_name in backends_to_try:
        try:
            matplotlib.use(backend_name, force=True)
            print(f"Set matplotlib backend to {backend_name} (was {current_backend})")
            break
        except:
            continue

warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from data_loader import DataLoader
from modules.vol_forecaster import VolatilityForecaster
from modules.options_pricer import OptionsPricer
from modules.var_engine import VaREngine


def run_pipeline(ticker: str = None, strike: float = None, dte: int = None, 
                 model: str = "all", output_dir: str = "outputs", animate: bool = False):
    """
    Run the complete options risk engine pipeline
    
    Args:
        ticker: Ticker symbol (default from config)
        strike: Strike price (default: ATM)
        dte: Days to expiration (default from config)
        model: Pricing model to use ('all', 'bs', 'gbm', 'jump')
        output_dir: Output directory for reports and charts
    """
    print("\n" + "="*60)
    print("OPTIONS RISK ENGINE")
    print("="*60)
    
    # Step 1: Load data
    print("\n[STEP 1] Loading market data...")
    ticker = ticker or config.TICKER
    loader = DataLoader(ticker=ticker, lookback_days=config.LOOKBACK_PERIOD)
    
    try:
        data = loader.fetch_data()
        clean_df = loader.get_clean_dataframe()
        
        if len(clean_df) == 0:
            raise ValueError("No data available after processing")
        
        current_vol = loader.get_current_volatility()
        current_spot = clean_df['Close'].iloc[-1] if 'Close' in clean_df.columns else None
        
        print(f"✓ Loaded {len(clean_df)} days of data")
        if current_spot is not None:
            print(f"✓ Current spot: ₹{current_spot:,.2f}")
        print(f"✓ Current volatility: {current_vol:.2%}")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 2: Volatility Forecasting
    print("\n[STEP 2] Forecasting volatility...")
    try:
        forecaster = VolatilityForecaster(clean_df, lookback_window=config.LOOKBACK_PERIOD)
        vol_surface = forecaster.forecast(horizon=30, simulations=config.SIMULATIONS)
        
        print(f"✓ Mean forecasted vol: {vol_surface['mean_vol']:.2%}")
        print(f"✓ Regime: {vol_surface['regime']}")
        print(f"✓ Percentile: {vol_surface['vol_percentile']}th")
        
        # Plot volatility forecast
        chart_path = os.path.join(output_dir, "charts", "vol_forecast.png")
        forecaster.plot(save_path=chart_path)
    except Exception as e:
        print(f"✗ Error in volatility forecasting: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 3: Options Pricing
    print("\n[STEP 3] Pricing options...")
    try:
        spot = clean_df['Close'].iloc[-1]
        strike = strike or spot  # ATM if not specified
        dte = dte or config.DEFAULT_DTE[0]
        
        # Price Call option
        print(f"\n  Pricing ATM Call | Strike: ₹{strike:,.0f} | DTE: {dte}")
        pricer_ce = OptionsPricer(
            spot=spot,
            strike=strike,
            dte=dte,
            vol=vol_surface['mean_vol'],
            option_type='CE'
        )
        
        # Black-Scholes
        bs_ce = pricer_ce.black_scholes()
        print(f"  BS Price:    ₹{bs_ce['price']:.2f}")
        
        # Monte Carlo GBM
        if model in ['all', 'gbm']:
            mc_gbm_ce = pricer_ce.monte_carlo_gbm(simulations=config.SIMULATIONS)
            print(f"  MC (GBM):    ₹{mc_gbm_ce['price']:.2f}  (±{mc_gbm_ce['standard_error']:.2f})")
        
        # Monte Carlo Jump Diffusion
        if model in ['all', 'jump']:
            mc_jump_ce = pricer_ce.monte_carlo_jump_diffusion(simulations=config.SIMULATIONS)
            print(f"  MC (Jump):   ₹{mc_jump_ce['price']:.2f}  (±{mc_jump_ce['standard_error']:.2f})")
        
        # Greeks
        greeks_ce = pricer_ce.greeks_finite_difference()
        print(f"  Delta: {greeks_ce['delta']:.2f} | Gamma: {greeks_ce['gamma']:.4f} | "
              f"Theta: {greeks_ce['theta']:.1f} | Vega: {greeks_ce['vega']:.1f}")
        
        # Convergence analysis
        conv_path = os.path.join(output_dir, "charts", "convergence.png")
        pricer_ce.convergence_analysis(save_path=conv_path)
        
        # Sensitivity heatmap
        heatmap_path = os.path.join(output_dir, "charts", "sensitivity_heatmap.png")
        pricer_ce.sensitivity_heatmap(save_path=heatmap_path)
        
        # Animation (if requested)
        if animate and model in ['all', 'gbm']:  # Only for GBM model
            animation_path = os.path.join(output_dir, "charts", "mc_simulation_animation.gif")
            print(f"\n  Generating Monte Carlo simulation animation...")
            print(f"  (This will display the animation window - close it to continue)")
            try:
                # Show animation (this will block until window is closed)
                print(f"  Opening animation window...")
                ani = pricer_ce.animate_simulation(n_paths=20, save_path=None, show=True, dark_theme=True)
                print(f"  Animation window closed.")
                
            except Exception as e:
                print(f"  ✗ Error displaying animation: {e}")
                import traceback
                traceback.print_exc()
                print(f"\n  Tip: Try running 'python example_animation.py' to test animation separately")
                print(f"  Current matplotlib backend: {matplotlib.get_backend()}")
                print(f"  Try setting backend: export MPLBACKEND=TkAgg  (Linux/Mac)")
                print(f"  Or: set MPLBACKEND=TkAgg  (Windows)")
        
        # Price Put option
        print(f"\n  Pricing ATM Put | Strike: ₹{strike:,.0f} | DTE: {dte}")
        pricer_pe = OptionsPricer(
            spot=spot,
            strike=strike,
            dte=dte,
            vol=vol_surface['mean_vol'],
            option_type='PE'
        )
        bs_pe = pricer_pe.black_scholes()
        print(f"  BS Price:    ₹{bs_pe['price']:.2f}")
        
    except Exception as e:
        print(f"✗ Error in options pricing: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 4: Portfolio VaR
    print("\n[STEP 4] Computing portfolio VaR...")
    try:
        # Sample positions (can be customized)
        positions = [
            {
                'type': 'CE',
                'quantity': 10,
                'entry_price': bs_ce['price'],
                'strike': strike,
                'dte': dte
            },
            {
                'type': 'PE',
                'quantity': 10,
                'entry_price': bs_pe['price'],
                'strike': strike,
                'dte': dte
            }
        ]
        
        var_engine = VaREngine(
            returns=clean_df['log_returns'],
            vol_surface=vol_surface,
            positions=positions,
            spot_price=spot
        )
        
        # Historical VaR
        hist_var = var_engine.historical_var(confidence=0.99)
        print(f"  Historical VaR (99%): ₹{hist_var['var_1d']:,.0f}")
        
        # Parametric VaR
        param_var = var_engine.parametric_var(confidence=0.99)
        print(f"  Parametric VaR (99%): ₹{param_var['var_1d']:,.0f}")
        
        # Monte Carlo VaR
        mc_var = var_engine.monte_carlo_var(confidence=0.99, simulations=config.SIMULATIONS)
        print(f"  Monte Carlo VaR (99%): ₹{mc_var['var_1d']:,.0f}")
        print(f"  Expected Shortfall: ₹{mc_var['expected_shortfall']:,.0f}")
        
        # Stress tests
        stress_2008 = var_engine.stress_test(scenario="2008_CRISIS")
        stress_covid = var_engine.stress_test(scenario="COVID_CRASH")
        print(f"  Stress (2008): ₹{stress_2008['loss']:,.0f}")
        print(f"  Stress (COVID): ₹{stress_covid['loss']:,.0f}")
        
        # Plot VaR distribution
        var_plot_path = os.path.join(output_dir, "charts", "var_distribution.png")
        var_engine.plot_var_distribution(save_path=var_plot_path, confidence=0.99)
        
    except Exception as e:
        print(f"✗ Error in VaR calculation: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 5: Generate summary report
    print("\n[STEP 5] Generating summary report...")
    try:
        report_path = os.path.join(output_dir, f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        os.makedirs(output_dir, exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("OPTIONS RISK ENGINE - SUMMARY REPORT\n")
            f.write("="*60 + "\n")
            f.write(f"Ticker: {ticker} | Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("[VOL FORECAST]\n")
            f.write(f"Current Vol: {vol_surface['current_vol']:.2%} | ")
            f.write(f"Regime: {vol_surface['regime']} | ")
            f.write(f"Percentile: {vol_surface['vol_percentile']}th\n")
            f.write(f"Mean Forecasted Vol: {vol_surface['mean_vol']:.2%}\n\n")
            
            f.write("[OPTIONS PRICING] ATM CE | Strike: ₹{:.0f} | DTE: {}\n".format(strike, dte))
            f.write(f"BS Price:    ₹{bs_ce['price']:.2f}\n")
            if model in ['all', 'gbm']:
                f.write(f"MC (GBM):    ₹{mc_gbm_ce['price']:.2f}  (±{mc_gbm_ce['standard_error']:.2f})\n")
            if model in ['all', 'jump']:
                f.write(f"MC (Jump):   ₹{mc_jump_ce['price']:.2f}  (±{mc_jump_ce['standard_error']:.2f})\n")
            f.write(f"Delta: {greeks_ce['delta']:.2f} | Gamma: {greeks_ce['gamma']:.4f} | ")
            f.write(f"Theta: {greeks_ce['theta']:.1f} | Vega: {greeks_ce['vega']:.1f}\n\n")
            
            f.write("[PORTFOLIO VAR]\n")
            f.write(f"1-Day VaR (99%): ₹{mc_var['var_1d']:,.0f}\n")
            f.write(f"Expected Shortfall: ₹{mc_var['expected_shortfall']:,.0f}\n")
            f.write(f"Stress (2008): ₹{stress_2008['loss']:,.0f}\n")
            f.write(f"Stress (COVID): ₹{stress_covid['loss']:,.0f}\n")
        
        print(f"✓ Report saved to {report_path}")
        
    except Exception as e:
        print(f"✗ Error generating report: {e}")
    
    # Final summary
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"\nTicker: {ticker} | Date: {datetime.now().strftime('%Y-%m-%d')}")
    print(f"\n[VOL FORECAST]")
    print(f"Current Vol: {vol_surface['current_vol']:.2%} | Regime: {vol_surface['regime']} | "
          f"Percentile: {vol_surface['vol_percentile']}th")
    print(f"\n[OPTIONS PRICING] ATM CE | Strike: ₹{strike:,.0f} | DTE: {dte}")
    print(f"BS Price:    ₹{bs_ce['price']:.2f}")
    if model in ['all', 'gbm']:
        print(f"MC (GBM):    ₹{mc_gbm_ce['price']:.2f}  (±{mc_gbm_ce['standard_error']:.2f})")
    if model in ['all', 'jump']:
        print(f"MC (Jump):   ₹{mc_jump_ce['price']:.2f}  (±{mc_jump_ce['standard_error']:.2f})")
    print(f"Delta: {greeks_ce['delta']:.2f} | Gamma: {greeks_ce['gamma']:.4f} | "
          f"Theta: {greeks_ce['theta']:.1f} | Vega: {greeks_ce['vega']:.1f}")
    print(f"\n[PORTFOLIO VAR]")
    print(f"1-Day VaR (99%): ₹{mc_var['var_1d']:,.0f}")
    print(f"Expected Shortfall: ₹{mc_var['expected_shortfall']:,.0f}")
    print(f"Stress (COVID): ₹{stress_covid['loss']:,.0f}")
    print("\n" + "="*60 + "\n")


def main():
    """Main entry point with CLI argument parsing"""
    parser = argparse.ArgumentParser(
        description='Options Risk Engine - Unified Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--ticker',
        type=str,
        default=None,
        help=f'Ticker symbol (default: {config.TICKER})'
    )
    
    parser.add_argument(
        '--strike',
        type=float,
        default=None,
        help='Strike price (default: ATM)'
    )
    
    parser.add_argument(
        '--dte',
        type=int,
        default=None,
        help=f'Days to expiration (default: {config.DEFAULT_DTE[0]})'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        choices=['all', 'bs', 'gbm', 'jump'],
        default='all',
        help='Pricing model to use (default: all)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='outputs',
        help='Output directory (default: outputs)'
    )
    
    parser.add_argument(
        '--animate',
        action='store_true',
        help='Generate Monte Carlo simulation animation (requires pillow)'
    )
    
    args = parser.parse_args()
    
    try:
        run_pipeline(
            ticker=args.ticker,
            strike=args.strike,
            dte=args.dte,
            model=args.model,
            output_dir=args.output,
            animate=args.animate  # This was missing!
        )
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
