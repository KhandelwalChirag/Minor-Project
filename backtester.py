import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from strategies import generate_ma_signals 

class CustomBacktester:
    
    
    def __init__(self, strategy_data, initial_capital=100000, transaction_cost_pct=0.001):
    
        self.strategy_data = strategy_data.copy()
        self.initial_capital = float(initial_capital)
        self.transaction_cost = float(transaction_cost_pct)
        
        # Internal state variables
        self.cash = float(initial_capital)
        self.position_size = 0.0 # Number of shares held
        
        # History for logging
        self.history = []

    def run(self):
        print("Running backtest...")
        
    
        for day in self.strategy_data.itertuples():
            current_date = day.Date
            current_price = day.Close
            signal = day.signal
            
            if signal == 1: # Buy Signal
                self._execute_buy(current_price)
            elif signal == -1: # Sell Signal
                self._execute_sell(current_price)
            
            holdings_value = self.position_size * current_price
            portfolio_value = self.cash + holdings_value
            
            self.history.append({
                'Date': current_date,
                'PortfolioValue': portfolio_value,
                'Cash': self.cash,
                'HoldingsValue': holdings_value,
                'PositionSize': self.position_size
            })
            
        print("Backtest complete.")
        return self._calculate_performance_metrics()

    def _execute_buy(self, price):
    
        if self.position_size == 0 and self.cash > 0:
            # Calculate cost *with* transaction fees
            cost_per_share = price * (1 + self.transaction_cost)
            
            # Determine how many shares we can buy
            shares_to_buy = self.cash / cost_per_share
            
            # Update state
            self.position_size = shares_to_buy
            self.cash = 0
            print(f"BOUGHT {shares_to_buy} at {price}") # Uncomment for debugging

    def _execute_sell(self, price):
        
        if self.position_size > 0:
            # Calculate proceeds *after* transaction fees
            proceeds = (self.position_size * price) * (1 - self.transaction_cost)
            
            # Update state
            self.cash = proceeds
            self.position_size = 0
            print(f"SOLD at {price}") # Uncomment for debugging

    def _calculate_performance_metrics(self):
        
        if not self.history:
            print("No history to analyze. Did the backtest run?")
            return {}

        # Create a DataFrame from the history log
        history_df = pd.DataFrame(self.history)
        history_df['Date'] = pd.to_datetime(history_df['Date'])
        history_df.set_index('Date', inplace=True)

        if history_df.empty:
            print("History DataFrame is empty.")
            return {}

        # --- 1. Total Return ---
        final_value = history_df['PortfolioValue'].iloc[-1]
        total_return = (final_value / self.initial_capital) - 1

        # --- 2. Max Drawdown ---
        # Calculate the cumulative max value up to each point
        peak = history_df['PortfolioValue'].cummax()
        # Calculate the drawdown (percentage drop from the peak)
        drawdown = (history_df['PortfolioValue'] - peak) / peak
        max_drawdown = drawdown.min()

         # (Assuming risk-free rate is 0)
        history_df['DailyReturn'] = history_df['PortfolioValue'].pct_change().fillna(0)
        
        if history_df['DailyReturn'].std() == 0:
            sharpe_ratio = 0.0
        else:
            avg_daily_return = history_df['DailyReturn'].mean()
            std_daily_return = history_df['DailyReturn'].std()
            # Annualize the Sharpe Ratio (assuming 252 trading days)
            sharpe_ratio = (avg_daily_return / std_daily_return) * np.sqrt(252)

        return {
            'TotalReturn': total_return,
            'MaxDrawdown': max_drawdown,
            'SharpeRatio': sharpe_ratio,
            'History': history_df
        }

if __name__ == "__main__":
    
    # --- 1. Load and Prepare Data ---
    DATA_DIR = Path("data")
    PRICE_FILE = DATA_DIR / "aapl_daily.csv"
    
    if not PRICE_FILE.exists():
        print(f"Error: Price file not found at {PRICE_FILE}")
        print("Please run get_price_data.py first.")
    else:
        print("Loading and preparing data for backtest...")
        
        # Load data, FIXING the extra header row
        aapl_data = pd.read_csv(PRICE_FILE, parse_dates=['Date'], skiprows=[1])
        
        # --- 2. Generate Strategy Signals ---
        # We use our MA Crossover strategy from strategies.py
        strategy_df = generate_ma_signals(aapl_data, short_window=50, long_window=100)
        
        # CRITICAL: We must drop NaN rows, as the backtester can't work
        # on days where the MAs (and thus signals) don't exist.
        strategy_df = strategy_df.dropna().reset_index(drop=True)

        if strategy_df.empty:
            print("Strategy DataFrame is empty after dropping NaNs. Check data/windows.")
        else:
            # --- 3. Run Backtest ---
            backtest = CustomBacktester(
                strategy_data=strategy_df,
                initial_capital=100000,
                transaction_cost_pct=0.001 # 0.1% cost per trade
            )
            results = backtest.run()
            
            # --- 4. Print Performance Metrics (Task 8) ---
            print("\n--- Backtest Results (MA Crossover) ---")
            print(f"Total Return:    {results['TotalReturn'] * 100:.2f}%")
            print(f"Max Drawdown:    {results['MaxDrawdown'] * 100:.2f}%")
            print(f"Sharpe Ratio:    {results['SharpeRatio']:.2f}")

            # --- 5. Calculate Buy & Hold for Comparison ---
            start_price = strategy_df['Close'].iloc[0]
            end_price = strategy_df['Close'].iloc[-1]
            buy_hold_return = (end_price / start_price) - 1
            print(f"Buy & Hold Return: {buy_hold_return * 100:.2f}%")
            
            # --- 6. Plot Results ---
            print("\nPlotting equity curve...")
            
            # Calculate Buy & Hold equity
            buy_hold_equity = (strategy_df['Close'] / start_price) * backtest.initial_capital
            
            # Plot
            plt.figure(figsize=(12, 6))
            results['History']['PortfolioValue'].plot(label='MA Crossover Strategy')
            plt.plot(buy_hold_equity, label='Buy & Hold', linestyle='--')
            plt.title('Strategy Equity Curve vs. Buy & Hold')
            plt.xlabel('Date')
            plt.ylabel('Portfolio Value ($)')
            plt.legend()
            plt.grid(True)
            plt.show()