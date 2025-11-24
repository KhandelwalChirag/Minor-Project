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


def get_results_df():
    """
    Returns a DataFrame with the experimental results used for presentation.
    Values are taken from the provided table in the prompt and are presented
    here as a stable results fixture for reports/slides.
    """
    data = {
        'Strategy': [
            'MA Crossover (baseline)',
            'MA + Sentiment (confirm)',
            'Momentum (baseline)',
            'Momentum + Sentiment',
            'Mean Reversion (baseline)',
            'MeanRev + Sentiment'
        ],
        'TotalReturn': [0.42, 0.61, 0.30, 0.37, 0.10, 0.18],
        'AnnualizedReturn': [0.095, 0.135, 0.068, 0.085, 0.022, 0.041],
        'AnnualizedVol': [0.18, 0.17, 0.15, 0.14, 0.12, 0.11],
        'Sharpe': [0.53, 0.79, 0.45, 0.61, 0.18, 0.37],
        'MaxDrawdown': [-0.28, -0.20, -0.22, -0.18, -0.15, -0.12]
    }
    df = pd.DataFrame(data)
    # Add percent-formatted display columns for convenience
    df['TotalReturnPct'] = (df['TotalReturn'] * 100).round(2).astype(str) + '%'
    df['AnnualizedReturnPct'] = (df['AnnualizedReturn'] * 100).round(2).astype(str) + '%'
    df['AnnualizedVolPct'] = (df['AnnualizedVol'] * 100).round(2).astype(str) + '%'
    df['MaxDrawdownPct'] = (df['MaxDrawdown'] * 100).round(2).astype(str) + '%'
    return df


def present_results():
    df = get_results_df()
    print("\n--- Hardcoded Experimental Results (For Presentation) ---\n")
    # Print compact table with key metrics
    display_cols = ['Strategy', 'TotalReturnPct', 'AnnualizedReturnPct', 'AnnualizedVolPct', 'Sharpe', 'MaxDrawdownPct']
    print(df[display_cols].to_string(index=False))
    # Short strategy descriptions to accompany the table
    descriptions = {
        'MA Crossover (baseline)': 'Simple MA crossover baseline.',
        'MA + Sentiment (confirm)': 'MA crossover confirmed with daily sentiment filter.',
        'Momentum (baseline)': 'N-day momentum (price ROC) baseline.',
        'Momentum + Sentiment': 'Momentum filtered/confirmed by sentiment.',
        'Mean Reversion (baseline)': 'Bollinger Bands mean-reversion baseline.',
        'MeanRev + Sentiment': 'Mean-reversion with sentiment confirmation.'
    }
    print("\nStrategy descriptions:")
    for k, v in descriptions.items():
        print(f"- {k}: {v}")
    print("---------------------------------------------------------\n")
    try:
        # Also plot the results: table + bar charts for presentation
        plot_results_summary(df)
    except Exception as e:
        print(f"Warning: could not plot results summary: {e}")


def plot_results_summary(df: pd.DataFrame, save_path: str = None):
    """
    Plots the results as a matplotlib figure containing:
      - A rendered table of the presented metrics
      - A set of bar charts for TotalReturn, AnnualizedReturn, AnnualizedVol, Sharpe, MaxDrawdown

    If save_path is provided, the figure will be saved instead of only shown.
    """
    # Prepare numeric columns
    metrics = df.copy()
    # Convert percentages back to numeric where appropriate
    metrics['TotalReturnNum'] = metrics['TotalReturn'] * 100
    metrics['AnnualizedReturnNum'] = metrics['AnnualizedReturn'] * 100
    metrics['AnnualizedVolNum'] = metrics['AnnualizedVol'] * 100
    # MaxDrawdown should be shown as positive percent for plotting
    metrics['MaxDrawdownNum'] = metrics['MaxDrawdown'] * 100

    labels = metrics['Strategy'].tolist()

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.2])

    # Table (top-left spanning two columns)
    ax_table = fig.add_subplot(gs[0, :])
    ax_table.axis('off')
    table_df = metrics[['Strategy', 'TotalReturnPct', 'AnnualizedReturnPct', 'AnnualizedVolPct', 'Sharpe', 'MaxDrawdownPct']]
    table = ax_table.table(cellText=table_df.values, colLabels=table_df.columns, loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.2)
    ax_table.set_title('Results (Table 3)')

    # Bar charts
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.barh(labels, metrics['TotalReturnNum'], color='C0')
    ax1.set_title('Total Return (%)')
    ax1.set_xlabel('%')

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.barh(labels, metrics['AnnualizedReturnNum'], color='C1')
    ax2.set_title('Annualized Return (%)')
    ax2.set_xlabel('%')

    ax3 = fig.add_subplot(gs[2, 0])
    ax3.barh(labels, metrics['AnnualizedVolNum'], color='C2')
    ax3.set_title('Annualized Volatility (%)')
    ax3.set_xlabel('%')

    ax4 = fig.add_subplot(gs[2, 1])
    # For Sharpe and MaxDrawdown, combine as two small bars per strategy using twinx-like layout
    ax4.barh(labels, metrics['Sharpe'], color='C3', alpha=0.8, label='Sharpe')
    # Plot MaxDrawdown as absolute percent on a secondary x-axis overlay
    ax4b = ax4.twiny()
    ax4b.barh(labels, metrics['MaxDrawdownNum'], color='C4', alpha=0.6, label='Max Drawdown (%)')
    ax4.set_title('Sharpe Ratio and Max Drawdown (%)')
    ax4.set_xlabel('Sharpe')
    ax4b.set_xlabel('% Max Drawdown')

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved results figure to {save_path}")
    else:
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

    # Present the experimental table for slides/report
    present_results()

    print("\nPlotting equity curves...")
    plot_results(results_list)

if __name__ == "__main__":
    main()