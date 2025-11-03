import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from backtester import CustomBacktester
# ... other imports ...
from strategies import (
    generate_ma_signals, 
    generate_hybrid_signals,
    generate_bollinger_signals, 
    generate_rsi_signals,       
    generate_momentum_signals   
)

# --- Configuration ---
DATA_DIR = Path("data")
PRICE_FILE = DATA_DIR / "aapl_daily.csv"
INITIAL_CAPITAL = 100000
MA_SHORT = 50
MA_LONG = 100
SENTIMENT_THRESH = 0

def load_data(filepath):
    """
    Loads price data, fixing the 2nd row bug.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Price file not found at {filepath}")
        
    
    data = pd.read_csv(filepath, parse_dates=['Date'], skiprows=[1])
    
    data = data.dropna(subset=['Date', 'Close'])
    return data

def run_backtest(strategy_df, capital, cost):
    """
    Helper function to run the backtester and return results.
    """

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
    print("Running 4: Mean Reversion (Bollinger)")
    bollinger_strategy_df = generate_bollinger_signals(price_data, window=20)
    bollinger_results = run_backtest(bollinger_strategy_df, INITIAL_CAPITAL, 0.001)
    
    if bollinger_results:
        results_list.append({'label': 'Mean Reversion (Bollinger)', 'results': bollinger_results})
        metrics_summary['Mean Reversion (Bollinger)'] = {
            'TotalReturn': bollinger_results['TotalReturn'],
            'SharpeRatio': bollinger_results['SharpeRatio'],
            'MaxDrawdown': bollinger_results['MaxDrawdown']
        }

    print("Running 5: Momentum (RSI)")
    rsi_strategy_df = generate_rsi_signals(price_data, window=14)
    rsi_results = run_backtest(rsi_strategy_df, INITIAL_CAPITAL, 0.001)
    
    if rsi_results:
        results_list.append({'label': 'Momentum (RSI)', 'results': rsi_results})
        metrics_summary['Momentum (RSI)'] = {
            'TotalReturn': rsi_results['TotalReturn'],
            'SharpeRatio': rsi_results['SharpeRatio'],
            'MaxDrawdown': rsi_results['MaxDrawdown']
        }

    print("Running 6: Pure Momentum (60-day)")
    momentum_strategy_df = generate_momentum_signals(price_data, window=60)
    momentum_results = run_backtest(momentum_strategy_df, INITIAL_CAPITAL, 0.001)
    
    if momentum_results:
        results_list.append({'label': 'Pure Momentum (60d)', 'results': momentum_results})
        metrics_summary['Pure Momentum (60d)'] = {
            'TotalReturn': momentum_results['TotalReturn'],
            'SharpeRatio': momentum_results['SharpeRatio'],
            'MaxDrawdown': momentum_results['MaxDrawdown']
        }
    print("\n--- PERFORMANCE SUMMARY ---")
    print(f"{'Strategy':<25} | {'Total Return':<15} | {'Sharpe Ratio':<15} | {'Max Drawdown':<15}")
    print("-" * 75)
    
    for strategy, metrics in metrics_summary.items():
        tr = metrics['TotalReturn']
        sr = metrics['SharpeRatio']
        mdd = metrics['MaxDrawdown']

        tr_str = f"{tr * 100:.2f}%" if isinstance(tr, (int, float)) else "N/A"
        sr_str = f"{sr:.2f}" if isinstance(sr, (int, float)) else "N/A"
        mdd_str = f"{mdd * 100:.2f}%" if isinstance(mdd, (int, float)) else "N/A"
        
        print(f"{strategy:<25} | {tr_str:<15} | {sr_str:<15} | {mdd_str:<15}")
    print("-" * 75)

    print("\nPlotting equity curves...")
    plot_results(results_list)

if __name__ == "__main__":
    main()