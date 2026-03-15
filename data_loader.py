"""
Data loader module for fetching OHLCV data and computing returns/volatility
Handles data fetching from yfinance and computes necessary statistics
"""

import pandas as pd
import numpy as np
import yfinance as yf
import warnings
from typing import Optional

warnings.filterwarnings('ignore')


class DataLoader:
    """
    Handles data fetching and preprocessing for options risk engine
    """
    
    def __init__(self, ticker: str, lookback_days: int = 252):
        """
        Initialize data loader
        
        Args:
            ticker: Stock/index ticker symbol (e.g., "^NSEI")
            lookback_days: Number of days to look back for historical data
        """
        self.ticker = ticker
        self.lookback_days = lookback_days
        self.data = None
        self.returns = None
        self.vol_30d = None
        self.vol_252d = None
    
    def fetch_data(self, period: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch OHLCV data using yfinance
        Matches the approach from Portfolio-Risk-Monte-Carlo-VaR-Engine/data.py
        
        Args:
            period: Period string (e.g., "1y", "2y"). If None, uses lookback_days
        
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Use yf.download - yfinance always returns MultiIndex for single ticker too
            # Structure when single ticker as string: (Price, Ticker) - Price is level 0
            # Structure when list with group_by: (Ticker, Price) - Ticker is level 0
            if isinstance(self.ticker, str):
                raw = yf.download(self.ticker, start='2000-01-01', progress=False)
            else:
                raw = yf.download(self.ticker, start='2000-01-01', progress=False, group_by='ticker')
            
            if raw.empty:
                raise ValueError(f"No data returned for ticker {self.ticker}")
            
            # yfinance always returns MultiIndex, so handle it
            if isinstance(raw.columns, pd.MultiIndex):
                level_names = [str(name) for name in raw.columns.names]
                
                # Determine which level has 'Price' and which has 'Ticker'
                # Case 1: (Price, Ticker) - when single ticker as string
                # Case 2: (Ticker, Price) - when list with group_by='ticker'
                
                price_level = None
                ticker_level = None
                
                for i, name in enumerate(level_names):
                    if 'Price' in name or name == 'Price':
                        price_level = i
                    if 'Ticker' in name or name == 'Ticker':
                        ticker_level = i
                
                # Extract all OHLCV columns for single ticker
                if isinstance(self.ticker, str) or (isinstance(self.ticker, list) and len(self.ticker) == 1):
                    price_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
                    data_dict = {}
                    
                    for col in price_cols:
                        try:
                            if price_level is not None:
                                # Extract by Price level
                                col_data = raw.xs(col, axis=1, level=price_level, drop_level=False)
                                if isinstance(col_data, pd.Series):
                                    data_dict[col] = col_data
                                elif len(col_data.columns) > 0:
                                    data_dict[col] = col_data.iloc[:, 0]
                            else:
                                # Fallback: search in both levels
                                if col in raw.columns.get_level_values(0):
                                    col_data = raw.xs(col, axis=1, level=0, drop_level=False)
                                elif col in raw.columns.get_level_values(1):
                                    col_data = raw.xs(col, axis=1, level=1, drop_level=False)
                                else:
                                    continue
                                
                                if isinstance(col_data, pd.Series):
                                    data_dict[col] = col_data
                                elif len(col_data.columns) > 0:
                                    data_dict[col] = col_data.iloc[:, 0]
                        except (KeyError, IndexError):
                            continue
                    
                    if 'Close' in data_dict and len(data_dict) > 0:
                        data = pd.DataFrame(data_dict, index=raw.index)
                    else:
                        # Fallback: just extract Close
                        try:
                            if price_level is not None:
                                close_data = raw.xs('Close', axis=1, level=price_level, drop_level=False)
                            else:
                                # Try both levels
                                if 'Close' in raw.columns.get_level_values(0):
                                    close_data = raw.xs('Close', axis=1, level=0, drop_level=False)
                                else:
                                    close_data = raw.xs('Close', axis=1, level=1, drop_level=False)
                            
                            if isinstance(close_data, pd.Series):
                                data = close_data.to_frame(name='Close')
                            elif len(close_data.columns) > 0:
                                data = close_data.iloc[:, [0]].rename(columns={close_data.columns[0]: 'Close'})
                            else:
                                raise ValueError("Could not extract Close column")
                        except Exception as e:
                            raise RuntimeError(f"Failed to extract Close: {e}")
                else:
                    # Multiple tickers - extract Close for first ticker
                    try:
                        if price_level is not None:
                            close_data = raw.xs('Close', axis=1, level=price_level, drop_level=False)
                        else:
                            close_data = raw.xs('Close', axis=1, level=1, drop_level=False)
                        
                        if isinstance(close_data, pd.Series):
                            data = close_data.to_frame(name='Close')
                        elif len(close_data.columns) > 0:
                            data = close_data.iloc[:, [0]].rename(columns={close_data.columns[0]: 'Close'})
                        else:
                            raise ValueError("Could not extract Close column")
                    except Exception as e:
                        raise RuntimeError(f"Failed to extract Close for multiple tickers: {e}")
            else:
                # Non-MultiIndex (shouldn't happen with yfinance, but handle it)
                if 'Close' in raw.columns:
                    data = raw.copy()
                else:
                    data = raw.iloc[:, [0]].rename(columns={raw.columns[0]: 'Close'})
            
            # Final validation - ensure Close column exists
            if 'Close' not in data.columns:
                raise ValueError(
                    f"'Close' column not found after extraction. "
                    f"Available columns: {list(data.columns)}"
                )
            
            # Handle missing data and weekends - only drop rows where Close is NaN
            if 'Close' in data.columns:
                data = data.dropna(subset=['Close'])
            else:
                data = data.dropna()
            
            if data.empty:
                raise ValueError(f"No valid data after cleaning for ticker {self.ticker}")
            
            # Ensure we have enough data
            if len(data) < self.lookback_days:
                warnings.warn(
                    f"Only {len(data)} days of data available, "
                    f"requested {self.lookback_days} days"
                )
            
            self.data = data
            return data
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch data for {self.ticker}. "
                f"Error: {str(e)}. "
                f"Please check ticker symbol and internet connection."
            ) from e
    
    def compute_log_returns(self) -> pd.Series:
        """
        Compute daily log returns
        
        Returns:
            Series of daily log returns
        """
        if self.data is None or len(self.data) == 0:
            raise ValueError("Data not loaded or empty. Call fetch_data() first.")
        
        if 'Close' not in self.data.columns:
            raise ValueError("'Close' column not found in data")
        
        # Compute log returns: log(S_t / S_{t-1}) - matching original repo approach
        # Use the same method as original: (data / data.shift(1)).apply(lambda x: np.log(x))
        close_prices = self.data['Close']
        self.returns = (close_prices / close_prices.shift(1)).apply(lambda x: np.log(x))
        self.returns = self.returns.dropna()
        
        if len(self.returns) == 0:
            raise ValueError("No valid returns computed. Check data quality.")
        
        return self.returns
    
    def compute_rolling_volatility(self, window_30d: int = 30, window_252d: int = 252) -> pd.DataFrame:
        """
        Compute rolling historical volatility
        
        Args:
            window_30d: Window size for 30-day volatility
            window_252d: Window size for 252-day volatility
        
        Returns:
            DataFrame with rolling volatilities
        """
        if self.returns is None:
            self.compute_log_returns()
        
        # Annualize volatility: std * sqrt(252)
        self.vol_30d = self.returns.rolling(window=window_30d).std() * np.sqrt(252)
        self.vol_252d = self.returns.rolling(window=window_252d).std() * np.sqrt(252)
        
        vol_df = pd.DataFrame({
            'vol_30d': self.vol_30d,
            'vol_252d': self.vol_252d
        })
        
        return vol_df
    
    def get_clean_dataframe(self) -> pd.DataFrame:
        """
        Returns a clean DataFrame with price data, returns, and volatilities
        
        Returns:
            Clean DataFrame ready for analysis
        """
        if self.data is None:
            self.fetch_data()
        
        if self.returns is None:
            self.compute_log_returns()
        
        if self.vol_30d is None or self.vol_252d is None:
            self.compute_rolling_volatility()
        
        # Ensure we have valid data
        if self.data is None or len(self.data) == 0:
            raise ValueError("No data available. Cannot create clean dataframe.")
        
        # Align returns and volatilities with data index
        # Returns will have one less row (due to shift), so align properly
        aligned_returns = self.returns.reindex(self.data.index, fill_value=np.nan)
        aligned_vol_30d = self.vol_30d.reindex(self.data.index, fill_value=np.nan)
        aligned_vol_252d = self.vol_252d.reindex(self.data.index, fill_value=np.nan)
        
        # Combine all data - handle case where some columns might not exist
        clean_df = pd.DataFrame(index=self.data.index)
        
        # Add price columns
        if 'Close' in self.data.columns:
            clean_df['Close'] = self.data['Close']
        if 'Open' in self.data.columns:
            clean_df['Open'] = self.data['Open']
        if 'High' in self.data.columns:
            clean_df['High'] = self.data['High']
        if 'Low' in self.data.columns:
            clean_df['Low'] = self.data['Low']
        if 'Volume' in self.data.columns:
            clean_df['Volume'] = self.data['Volume']
        
        # Add computed columns
        clean_df['log_returns'] = aligned_returns
        clean_df['vol_30d'] = aligned_vol_30d
        clean_df['vol_252d'] = aligned_vol_252d
        
        # Drop rows with NaN (from rolling calculations and returns shift)
        clean_df = clean_df.dropna()
        
        if len(clean_df) == 0:
            raise ValueError("No valid data after cleaning. Check data source.")
        
        return clean_df
    
    def get_current_volatility(self) -> float:
        """
        Get the most recent 252-day historical volatility
        
        Returns:
            Current annualized volatility
        """
        if self.vol_252d is None:
            self.compute_rolling_volatility()
        
        # Get the last valid (non-NaN) value
        vol_252d_valid = self.vol_252d.dropna()
        if len(vol_252d_valid) > 0:
            current_vol = vol_252d_valid.iloc[-1]
        else:
            # Fallback to 30-day if 252-day is not available
            vol_30d_valid = self.vol_30d.dropna()
            if len(vol_30d_valid) > 0:
                current_vol = vol_30d_valid.iloc[-1]
            else:
                # Final fallback: compute from returns directly
                if self.returns is not None and len(self.returns) > 0:
                    current_vol = self.returns.std() * np.sqrt(252)
                else:
                    current_vol = 0.20  # Default 20%
        
        return float(current_vol) if not pd.isna(current_vol) else 0.20  # Default 20%


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader(ticker="^NSEI", lookback_days=252)
    data = loader.fetch_data()
    clean_df = loader.get_clean_dataframe()
    print(f"Data shape: {clean_df.shape}")
    print(f"Current volatility: {loader.get_current_volatility():.4f}")
    print(clean_df.tail())
