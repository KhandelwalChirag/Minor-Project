import yfinance as yf
import pandas as pd
from pathlib import Path

# --- Configuration ---
TICKERS = ['AAPL', 'QQQ']
START_DATE = "2015-01-01"
END_DATE = "2025-10-31" # Using a recent date for better data availability
DATA_DIR = Path("data")
# ---------------------

def download_price_data():

    print("Starting price data download...")
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    for ticker in TICKERS:
        print(f"Downloading {ticker} data from {START_DATE} to {END_DATE}...")
        try:
            
            data = yf.download(ticker, start=START_DATE, end=END_DATE, interval="1d")
            
            if data.empty:
                print(f"No data found for {ticker}.")
                continue
                
            data.reset_index(inplace=True)
            data['Date'] = pd.to_datetime(data['Date'])
            
            # Saved data to CSV
            file_path = DATA_DIR / f"{ticker.lower()}_daily.csv"
            data.to_csv(file_path, index=False)
            
            print(f"Successfully saved {ticker} data to {file_path}")
            
        except Exception as e:
            print(f"Error downloading {ticker} data: {e}")

if __name__ == "__main__":
    download_price_data()