import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
PRICE_FILE = DATA_DIR / "aapl_daily.csv"

def generate_ma_signals(price_data: pd.DataFrame, short_window: int = 50, long_window: int = 100):

    if 'Close' not in price_data.columns:
        raise ValueError("DataFrame must contain a 'Close' column.")
        
    data = price_data.copy()
    
    data['short_ma'] = data['Close'].rolling(window=short_window).mean()
    data['long_ma'] = data['Close'].rolling(window=long_window).mean()
    
    data['position'] = 0
    data['position'] = np.where(data['short_ma'] > data['long_ma'], 1, 0)
    
    data['signal'] = data['position'].diff().fillna(0).astype(int)
    
    return data

def generate_hybrid_signals(price_data: pd.DataFrame, short_window: int = 50, long_window: int = 100, sentiment_threshold: float = 0.5):
    """
    Generates signals for a HYBRID Moving Average + Sentiment strategy.
    
    Args:
        price_data: DataFrame with 'Close' and 'Date'.
        short_window: Lookback for short MA.
        long_window: Lookback for long MA.
        sentiment_threshold: The sentiment score needed to confirm a trade.
        
    Returns:
        A DataFrame with new columns for MAs, position, and signal.
    """
    # 1. Get the basic MA Crossover signals
    data = generate_ma_signals(price_data, short_window, long_window)
    
    # 2. Load and merge sentiment data
    DATA_DIR = Path("data")
    SENTIMENT_FILE = DATA_DIR / "aapl_daily_sentiment.csv"
    if not SENTIMENT_FILE.exists():
        print("ERROR: Sentiment file not found. Run sentiment_analyzer.py")
        return None
        
    sentiment_df = pd.read_csv(SENTIMENT_FILE, parse_dates=['Date'])
    
    data = pd.merge(data, sentiment_df, on='Date', how='left')
    
    data['daily_sentiment_score'] = data['daily_sentiment_score'].ffill().fillna(0)
    
    ma_position = data['position'].copy()
    
    data['position'] = 0
    data['position'] = np.where(
        (ma_position == 1) & (data['daily_sentiment_score'] > sentiment_threshold),
        1, # Buy/Hold
        0  # Sell/Flat
    )
    
    data['signal'] = data['position'].diff().fillna(0).astype(int)
    
    return data

if __name__ == "__main__":
    
    if not PRICE_FILE.exists():
        print(f"Error: Price file not found at {PRICE_FILE}")
        print("Please run get_price_data.py first.")
    else:
        print(f"Loading data from {PRICE_FILE} to test strategy...")
        
        aapl_data = pd.read_csv(PRICE_FILE, parse_dates=['Date'], skiprows=[1])
        
        aapl_with_signals = generate_ma_signals(aapl_data, short_window=50, long_window=100)
        
        print("\n--- Strategy Data (Tail) ---")
        print(aapl_with_signals.tail(10))
        print("----------------------------")
        
        trade_signals = aapl_with_signals[aapl_with_signals['signal'] != 0]
        
        print("\n--- Recent Trade Signals ---")
        print(trade_signals.tail(10))
        print("----------------------------")