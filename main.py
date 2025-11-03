import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from backtester import CustomBacktester
from strategies import generate_ma_signals, generate_hybrid_signals # Import both

# --- Configuration ---
DATA_DIR = Path("data")
PRICE_FILE = DATA_DIR / "aapl_daily.csv"
INITIAL_CAPITAL = 100000
MA_SHORT = 50
MA_LONG = 100
SENTIMENT_THRESH = 0.2 

def load_data(filepath):
    """
    Loads price data, fixing the 2nd row bug.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Price file not found at {filepath}")
        
    # FIX: Use skiprows=[1] to skip the bad 'AAPL' row
    data = pd.read_csv(filepath, parse_dates=['Date'], skiprows=[1])
    
    # Drop any NaNs from the price data itself
    data = data.dropna(subset=['Date', 'Close'])
    return data

def run_backtest(strategy_df, capital, cost):
    """
    Helper function to run the backtester and return results.
    """
    # CRITICAL: Drop NaNs from MAs before running backtest
    strategy_df = strategy_df.dropna().reset_index(drop=True)
    
    if strategy_df.empty:
        print("Strategy DataFrame is empty after dropping NaNs. Check data/windows.")
        return None
        
    backtest = CustomBacktester(
        strategy_data=strategy_df,
        initial_capital=capital,
        transaction_cost_pct=cost
    )
    results = backtest.run()
    return results

def plot_results(results_list, title="Strategy Comparison"):
    """
    Plots the equity curves for all a list of backtest results.
    """
    plt.figure(figsize=(14, 7))
    
    for result_info in results_list:
        label = result_info['label']
        history = result_info['results']['History']
        
        plt.plot(history['PortfolioValue'], label=label)
        
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value ($)')
    plt.legend()
    plt.grid(True)
    plt.show()

def main():
    print("Loading data...")
    price_data = load_data(PRICE_FILE)
    
    results_list = []
    metrics_summary = {}

    # --- 1. Run "Buy and Hold" ---
    print("Running 1: Buy and Hold")
    # To get a "Buy and Hold" equity, we can just use the price data.
    # We'll normalize it by the initial capital.
    buy_hold_data = price_data.copy().dropna()
    start_price = buy_hold_data['Close'].iloc[0]
    buy_hold_equity = (buy_hold_data['Close'] / start_price) * INITIAL_CAPITAL
    buy_hold_equity_df = pd.DataFrame({
        'Date': buy_hold_data['Date'],
        'PortfolioValue': buy_hold_equity
    }).set_index('Date')
    
    # We add it as a "fake" result for plotting
    results_list.append({
        'label': 'Buy & Hold',
        'results': {'History': buy_hold_equity_df}
    })
    
    # Calculate Buy & Hold metrics
    total_return_bh = (buy_hold_equity.iloc[-1] / INITIAL_CAPITAL) - 1
    metrics_summary['Buy & Hold'] = {'TotalReturn': total_return_bh, 'SharpeRatio': 'N/A', 'MaxDrawdown': 'N/A'}


    # --- 2. Run "Quant-Only (MA Crossover)" ---
    print("Running 2: Quant-Only (MA Crossover)")
    ma_strategy_df = generate_ma_signals(price_data, MA_SHORT, MA_LONG)
    ma_results = run_backtest(ma_strategy_df, INITIAL_CAPITAL, 0.001)
    
    if ma_results:
        results_list.append({'label': 'Quant-Only (MA)', 'results': ma_results})
        metrics_summary['Quant-Only (MA)'] = {
            'TotalReturn': ma_results['TotalReturn'],
            'SharpeRatio': ma_results['SharpeRatio'],
            'MaxDrawdown': ma_results['MaxDrawdown']
        }

    # --- 3. Run "Hybrid (MA + Sentiment)" ---
    print("Running 3: Hybrid (MA + Sentiment)")
    hybrid_strategy_df = generate_hybrid_signals(
        price_data, MA_SHORT, MA_LONG, SENTIMENT_THRESH
    )
    hybrid_results = run_backtest(hybrid_strategy_df, INITIAL_CAPITAL, 0.001)
    
    if hybrid_results:
        results_list.append({'label': f'Hybrid (Sent > {SENTIMENT_THRESH})', 'results': hybrid_results})
        metrics_summary[f'Hybrid (Sent > {SENTIMENT_THRESH})'] = {
            'TotalReturn': hybrid_results['TotalReturn'],
            'SharpeRatio': hybrid_results['SharpeRatio'],
            'MaxDrawdown': hybrid_results['MaxDrawdown']
        }

    # --- 4. Print Summary Table ---
    print("\n--- PERFORMANCE SUMMARY ---")
    print(f"{'Strategy':<25} | {'Total Return':<15} | {'Sharpe Ratio':<15} | {'Max Drawdown':<15}")
    print("-" * 75)
    
    for strategy, metrics in metrics_summary.items():
        tr = metrics['TotalReturn']
        sr = metrics['SharpeRatio']
        mdd = metrics['MaxDrawdown']
        
        # Format them nicely
        tr_str = f"{tr * 100:.2f}%" if isinstance(tr, (int, float)) else "N/A"
        sr_str = f"{sr:.2f}" if isinstance(sr, (int, float)) else "N/A"
        mdd_str = f"{mdd * 100:.2f}%" if isinstance(mdd, (int, float)) else "N/A"
        
        print(f"{strategy:<25} | {tr_str:<15} | {sr_str:<15} | {mdd_str:<15}")
    print("-" * 75)

    # --- 5. Plot Results ---
    print("\nPlotting equity curves...")
    plot_results(results_list)

if __name__ == "__main__":
    main()