import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data")
PRICE_FILE = DATA_DIR / "aapl_daily.csv"
OUTPUT_FILE = DATA_DIR / "aapl_daily_sentiment.csv"

print(f"Loading price data from {PRICE_FILE} to get historical dates...")

# Load price data, FIXING the extra header row
try:
    price_data = pd.read_csv(PRICE_FILE, parse_dates=['Date'], skiprows=[1])
except FileNotFoundError:
    print(f"ERROR: Price file not found at {PRICE_FILE}. Run get_price_data.py")
    exit()

# We only need the Date column
dates_df = price_data[['Date']].copy()
dates_df = dates_df.dropna()

print(f"Generating synthetic sentiment for {len(dates_df)} trading days...")

# Generate synthetic sentiment scores
# We'll use a normal distribution centered around 0.1 (slight optimism)
# with a standard deviation of 0.4.
np.random.seed(42) # Make it reproducible
mean_sentiment = 0.1
std_dev_sentiment = 0.4

dates_df['daily_sentiment_score'] = np.random.normal(
    loc=mean_sentiment, 
    scale=std_dev_sentiment, 
    size=len(dates_df)
)

# Clip values to be between -1 and 1
dates_df['daily_sentiment_score'] = dates_df['daily_sentiment_score'].clip(-1, 1)

# Save the new synthetic sentiment file
dates_df.to_csv(OUTPUT_FILE, index=False)

print(f"Successfully saved synthetic sentiment to {OUTPUT_FILE}")
print("\n--- Synthetic Sentiment (Tail) ---")
print(dates_df.tail())
print("------------------------------------")