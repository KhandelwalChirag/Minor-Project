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
def generate_bollinger_signals(price_data: pd.DataFrame, window: int = 20, num_std: float = 2.0):
    """
    Generates signals for a Bollinger Bands mean-reversion strategy.
    
    Buy when price crosses below the lower band.
    Sell when price crosses above the middle band (the SMA).
    """
    data = price_data.copy()
    
    # 1. Calculate Middle Band (SMA)
    data['middle_band'] = data['Close'].rolling(window=window).mean()
    
    # 2. Calculate Standard Deviation
    data['std_dev'] = data['Close'].rolling(window=window).std()
    
    # 3. Calculate Upper and Lower Bands
    data['upper_band'] = data['middle_band'] + (data['std_dev'] * num_std)
    data['lower_band'] = data['middle_band'] - (data['std_dev'] * num_std)
    
    # 4. Create the 'position' (the state we want to be in)
    #    We use np.nan to keep the previous position
    data['position'] = np.nan
    
    #    Go LONG (1) if the price is below the lower band
    data.loc[data['Close'] < data['lower_band'], 'position'] = 1
    
    #    Go FLAT (0) if the price is above the middle band
    data.loc[data['Close'] > data['middle_band'], 'position'] = 0
    
    # 5. Fill gaps
    #    We forward-fill the position. This means we hold our position
    #    until a new signal (cross above middle or below lower) occurs.
    data['position'] = data['position'].ffill().fillna(0) # Start flat
    
    # 6. Create the 'signal' (the event that causes a trade)
    data['signal'] = data['position'].diff().fillna(0).astype(int)
    
    return data

def generate_rsi_signals(price_data: pd.DataFrame, window: int = 14, rsi_threshold: int = 50):
    """
    Generates signals from the RSI, used as a momentum indicator.
    
    Buy when RSI crosses above 50.
    Sell when RSI crosses below 50.
    """
    data = price_data.copy()
    
    # 1. Calculate price changes
    delta = data['Close'].diff()
    
    # 2. Separate gains and losses
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # 3. Calculate average gains and losses (using EWMA, as is standard)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    
    # 4. Calculate RSI
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    data['rsi'] = rsi
    
    # 5. Create the 'position'
    data['position'] = 0
    data['position'] = np.where(data['rsi'] > rsi_threshold, 1, 0)
    
    # 6. Create the 'signal'
    data['signal'] = data['position'].diff().fillna(0).astype(int)
    
    return data

def generate_momentum_signals(price_data: pd.DataFrame, window: int = 60):
    """
    Generates signals based on a simple N-day price momentum (Rate of Change).
    
    Buy if price is higher than N days ago.
    Sell if price is lower than N days ago.
    
    Args:
        window (int): The lookback period (e.g., 60-90 days).
    """
    data = price_data.copy()
    
    # 1. Calculate the N-day momentum (as a percentage)
    data['momentum'] = data['Close'].pct_change(periods=window)
    
    # 2. Create the 'position'
    data['position'] = 0
    #    Go LONG (1) if momentum is positive
    data['position'] = np.where(data['momentum'] > 0, 1, 0)
    
    # 3. Create the 'signal'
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