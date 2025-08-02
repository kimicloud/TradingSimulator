import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set up professional plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class TradingStrategySimulator:
    """
    Professional Trading Strategy Simulator with Multiple Technical Indicators
    Designed for financial markets analysis and backtesting
    """
    
    def __init__(self, symbol, start_date, end_date, initial_capital=100000):
        """Initialize the trading simulator"""
        self.symbol = symbol.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.data = None
        self.trades = []
        
        print(f"🏗️  Initialized Trading Simulator for {self.symbol}")
        print(f"📅 Period: {start_date} to {end_date}")
        print(f"💰 Initial Capital: ${initial_capital:,}")
        
    def fetch_data(self):
        """Fetch historical stock data from Yahoo Finance"""
        try:
            print(f"\n📊 Fetching data for {self.symbol}...")
            self.data = yf.download(self.symbol, start=self.start_date, end=self.end_date, progress=False)
            
            # Fix multi-level columns issue that sometimes occurs
            if isinstance(self.data.columns, pd.MultiIndex):
                self.data.columns = self.data.columns.droplevel(1)
            
            if self.data.empty:
                raise ValueError(f"No data found for {self.symbol}")
                
            print(f"✅ Successfully fetched {len(self.data)} trading days of data")
            print(f"📈 Price range: ${self.data['Close'].min():.2f} - ${self.data['Close'].max():.2f}")
            return True
            
        except Exception as e:
            print(f"❌ Error fetching data: {e}")
            return False
    
    def calculate_technical_indicators(self, short_window=20, long_window=50, rsi_period=14):
        """Calculate comprehensive technical indicators"""
        if self.data is None:
            print("❌ No data available. Please fetch data first.")
            return False
        
        print(f"\n🔧 Calculating technical indicators...")
        
        try:
            # Ensure we're working with Series, not DataFrames
            close_prices = self.data['Close']
            if isinstance(close_prices, pd.DataFrame):
                close_prices = close_prices.iloc[:, 0]  # Take first column if DataFrame
            
            # Moving Averages
            self.data['MA_Short'] = close_prices.rolling(window=short_window).mean()
            self.data['MA_Long'] = close_prices.rolling(window=long_window).mean()
            
            # Exponential Moving Averages (more responsive)
            self.data['EMA_Short'] = close_prices.ewm(span=short_window).mean()
            self.data['EMA_Long'] = close_prices.ewm(span=long_window).mean()
            
            # RSI (Relative Strength Index)
            delta = close_prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period).mean()
            rs = gain / loss
            self.data['RSI'] = 100 - (100 / (1 + rs))
            
            # MACD (Moving Average Convergence Divergence)
            exp1 = close_prices.ewm(span=12).mean()
            exp2 = close_prices.ewm(span=26).mean()
            self.data['MACD'] = exp1 - exp2
            self.data['MACD_Signal'] = self.data['MACD'].ewm(span=9).mean()
            self.data['MACD_Histogram'] = self.data['MACD'] - self.data['MACD_Signal']
            
            # Bollinger Bands
            bb_middle = close_prices.rolling(window=20).mean()
            bb_std = close_prices.rolling(window=20).std()
            self.data['BB_Middle'] = bb_middle
            self.data['BB_Upper'] = bb_middle + (bb_std * 2)
            self.data['BB_Lower'] = bb_middle - (bb_std * 2)
            
            # Volatility (annualized)
            self.data['Volatility'] = close_prices.pct_change().rolling(window=20).std() * np.sqrt(252)
            
            # Volume indicators
            if 'Volume' in self.data.columns:
                volume_data = self.data['Volume']
                if isinstance(volume_data, pd.DataFrame):
                    volume_data = volume_data.iloc[:, 0]
                self.data['Volume_MA'] = volume_data.rolling(window=20).mean()
                self.data['Volume_Ratio'] = volume_data / self.data['Volume_MA']
            
            print("✅ Technical indicators calculated successfully")
            print(f"📊 Indicators: MA, EMA, RSI, MACD, Bollinger Bands, Volatility")
            return True
            
        except Exception as e:
            print(f"❌ Error calculating indicators: {e}")
            return False
    
    def generate_trading_signals(self, strategy='hybrid'):
        """Generate trading signals using various strategies"""
        if self.data is None:
            print("❌ No data available.")
            return False
        
        print(f"\n🎯 Generating {strategy.replace('_', ' ').title()} signals...")
        
        self.data['Signal'] = 0
        self.data['Position'] = 0
        
        if strategy == 'moving_average':
            # Simple Moving Average Crossover
            self.data['Signal'] = np.where(self.data['MA_Short'] > self.data['MA_Long'], 1, 0)
            
        elif strategy == 'ema_crossover':
            # EMA Crossover Strategy (more responsive)
            self.data['Signal'] = np.where(self.data['EMA_Short'] > self.data['EMA_Long'], 1, 0)
            
        elif strategy == 'rsi_mean_reversion':
            # RSI Mean Reversion Strategy
            self.data['Signal'] = np.where(
                (self.data['RSI'] < 30) |  # Oversold - buy signal
                ((self.data['RSI'] > 70) & (self.data['RSI'].shift(1) <= 70)), 1, 0)  # Exit overbought
            
        elif strategy == 'hybrid':
            # Advanced Multi-Factor Strategy
            conditions_buy = (
                (self.data['EMA_Short'] > self.data['EMA_Long']) &        # Uptrend
                (self.data['RSI'] > 30) & (self.data['RSI'] < 70) &      # Not extreme
                (self.data['MACD'] > self.data['MACD_Signal']) &         # MACD bullish
                (self.data['Close'] > self.data['BB_Lower']) &           # Above lower BB
                (self.data['Volatility'] < self.data['Volatility'].quantile(0.8))  # Not too volatile
            )
            
            conditions_sell = (
                (self.data['EMA_Short'] < self.data['EMA_Long']) |       # Downtrend
                (self.data['RSI'] > 80) |                                # Overbought
                (self.data['Close'] < self.data['BB_Lower']) |           # Below lower BB
                (self.data['MACD'] < self.data['MACD_Signal'])           # MACD bearish
            )
            
            self.data['Signal'] = np.where(conditions_buy, 1, 
                                 np.where(conditions_sell, -1, 0))
        
        # Generate positions (forward-fill signals)
        self.data['Position'] = self.data['Signal'].replace(to_replace=0, method='ffill').fillna(0)
        
        # Identify signal changes for trade tracking
        self.data['Signal_Change'] = self.data['Position'].diff()
        
        # Count signals
        buy_signals = len(self.data[self.data['Signal_Change'] == 1])
        sell_signals = len(self.data[self.data['Signal_Change'] == -1])
        
        print(f"✅ Generated {buy_signals} buy signals and {sell_signals} sell signals")
        return True
    
    def backtest_strategy(self, transaction_cost=0.001, slippage=0.0005):
        """Backtest the trading strategy with realistic costs"""
        if self.data is None or 'Position' not in self.data.columns:
            print("❌ No signals available for backtesting.")
            return False
        
        print(f"\n⚡ Running backtest with {transaction_cost:.1%} transaction costs...")
        
        # Calculate returns
        self.data['Returns'] = self.data['Close'].pct_change()
        self.data['Strategy_Returns'] = self.data['Position'].shift(1) * self.data['Returns']
        
        # Apply transaction costs and slippage
        trades_mask = (self.data['Signal_Change'] != 0) & (self.data['Signal_Change'].notna())
        total_costs = trades_mask * (transaction_cost + slippage)
        self.data['Strategy_Returns'] = self.data['Strategy_Returns'] - total_costs
        
        # Calculate cumulative returns
        self.data['Cumulative_Market_Returns'] = (1 + self.data['Returns']).cumprod()
        self.data['Cumulative_Strategy_Returns'] = (1 + self.data['Strategy_Returns']).cumprod()
        
        # Portfolio value over time
        self.data['Portfolio_Value'] = self.initial_capital * self.data['Cumulative_Strategy_Returns']
        
        # Track individual trades
        self._track_individual_trades()
        
        final_value = self.data['Portfolio_Value'].iloc[-1]
        total_return = (final_value / self.initial_capital - 1) * 100
        
        print(f"✅ Backtest completed")
        print(f"💰 Final Portfolio Value: ${final_value:,.2f}")
        print(f"📈 Total Return: {total_return:.2f}%")
        return True
    
    def _track_individual_trades(self):
        """Track individual trades for detailed analysis"""
        self.trades = []
        position = 0
        entry_price = 0
        entry_date = None
        
        for date, row in self.data.iterrows():
            if row['Signal_Change'] == 1 and position == 0:  # Buy signal
                position = 1
                entry_price = row['Close']
                entry_date = date
            elif row['Signal_Change'] == -1 and position == 1:  # Sell signal
                exit_price = row['Close']
                profit_loss = (exit_price - entry_price) / entry_price
                duration = (date - entry_date).days
                
                self.trades.append({
                    'Entry_Date': entry_date,
                    'Exit_Date': date,
                    'Entry_Price': entry_price,
                    'Exit_Price': exit_price,
                    'Profit_Loss': profit_loss,
                    'Duration': duration,
                    'Profit_Dollar': (exit_price - entry_price) * (self.initial_capital / entry_price)
                })
                position = 0
        
        print(f"📊 Tracked {len(self.trades)} completed trades")
    
    def calculate_performance_metrics(self):
        """Calculate comprehensive performance metrics"""
        if self.data is None:
            return {}
        
        print(f"\n📊 Calculating performance metrics...")
        
        strategy_returns = self.data['Strategy_Returns'].dropna()
        market_returns = self.data['Returns'].dropna()
        
        metrics = {}
        
        # Basic Returns
        metrics['Total_Strategy_Return'] = self.data['Cumulative_Strategy_Returns'].iloc[-1] - 1
        metrics['Total_Market_Return'] = self.data['Cumulative_Market_Returns'].iloc[-1] - 1
        metrics['Excess_Return'] = metrics['Total_Strategy_Return'] - metrics['Total_Market_Return']
        
        # Annualized metrics
        trading_days = len(strategy_returns)
        years = trading_days / 252
        
        metrics['Annualized_Strategy_Return'] = (1 + metrics['Total_Strategy_Return']) ** (1/years) - 1
        metrics['Annualized_Market_Return'] = (1 + metrics['Total_Market_Return']) ** (1/years) - 1
        
        # Risk metrics
        metrics['Strategy_Volatility'] = strategy_returns.std() * np.sqrt(252)
        metrics['Market_Volatility'] = market_returns.std() * np.sqrt(252)
        
        # Sharpe Ratio (assuming 2% risk-free rate)
        risk_free_rate = 0.02
        if metrics['Strategy_Volatility'] > 0:
            metrics['Sharpe_Ratio'] = (metrics['Annualized_Strategy_Return'] - risk_free_rate) / metrics['Strategy_Volatility']
        else:
            metrics['Sharpe_Ratio'] = 0
        
        # Maximum Drawdown
        cumulative = self.data['Cumulative_Strategy_Returns']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        metrics['Max_Drawdown'] = drawdown.min()
        
        # Calmar Ratio (Return/Max Drawdown)
        if metrics['Max_Drawdown'] != 0:
            metrics['Calmar_Ratio'] = metrics['Annualized_Strategy_Return'] / abs(metrics['Max_Drawdown'])
        else:
            metrics['Calmar_Ratio'] = 0
        
        # Trade-based metrics
        if self.trades:
            profitable_trades = [t for t in self.trades if t['Profit_Loss'] > 0]
            metrics['Total_Trades'] = len(self.trades)
            metrics['Win_Rate'] = len(profitable_trades) / len(self.trades)
            metrics['Avg_Trade_Return'] = np.mean([t['Profit_Loss'] for t in self.trades])
            metrics['Best_Trade'] = max([t['Profit_Loss'] for t in self.trades])
            metrics['Worst_Trade'] = min([t['Profit_Loss'] for t in self.trades])
            metrics['Avg_Trade_Duration'] = np.mean([t['Duration'] for t in self.trades])
            
            if len(profitable_trades) > 0:
                metrics['Avg_Win'] = np.mean([t['Profit_Loss'] for t in profitable_trades])
            else:
                metrics['Avg_Win'] = 0
                
            losing_trades = [t for t in self.trades if t['Profit_Loss'] < 0]
            if len(losing_trades) > 0:
                metrics['Avg_Loss'] = np.mean([t['Profit_Loss'] for t in losing_trades])
                metrics['Win_Loss_Ratio'] = abs(metrics['Avg_Win'] / metrics['Avg_Loss'])
            else:
                metrics['Avg_Loss'] = 0
                metrics['Win_Loss_Ratio'] = float('inf')
        else:
            metrics.update({
                'Total_Trades': 0, 'Win_Rate': 0, 'Avg_Trade_Return': 0,
                'Best_Trade': 0, 'Worst_Trade': 0, 'Avg_Trade_Duration': 0,
                'Avg_Win': 0, 'Avg_Loss': 0, 'Win_Loss_Ratio': 0
            })
        
        # Information Ratio
        if len(strategy_returns) == len(market_returns):
            excess_returns = strategy_returns - market_returns
            if excess_returns.std() > 0:
                metrics['Information_Ratio'] = excess_returns.mean() / excess_returns.std() * np.sqrt(252)
            else:
                metrics['Information_Ratio'] = 0
        else:
            metrics['Information_Ratio'] = 0
        
        return metrics
    
    def create_professional_charts(self):
        """Create comprehensive visualization suite"""
        if self.data is None:
            print("❌ No data available for plotting.")
            return
        
        print(f"\n📈 Creating professional visualizations...")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 2, height_ratios=[3, 2, 2, 2], hspace=0.3, wspace=0.2)
        
        # 1. Price Chart with Signals and Moving Averages
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2, color='black')
        ax1.plot(self.data.index, self.data['EMA_Short'], label=f'EMA Short', alpha=0.7, color='blue')
        ax1.plot(self.data.index, self.data['EMA_Long'], label=f'EMA Long', alpha=0.7, color='red')
        
        # Bollinger Bands
        ax1.fill_between(self.data.index, self.data['BB_Upper'], self.data['BB_Lower'], 
                        alpha=0.1, color='gray', label='Bollinger Bands')
        ax1.plot(self.data.index, self.data['BB_Upper'], '--', alpha=0.5, color='gray')
        ax1.plot(self.data.index, self.data['BB_Lower'], '--', alpha=0.5, color='gray')
        
        # Trading signals
        buy_signals = self.data[self.data['Signal_Change'] == 1]
        sell_signals = self.data[self.data['Signal_Change'] == -1]
        
        if not buy_signals.empty:
            ax1.scatter(buy_signals.index, buy_signals['Close'], color='green', marker='^', 
                       s=100, label='Buy Signal', zorder=5)
        if not sell_signals.empty:
            ax1.scatter(sell_signals.index, sell_signals['Close'], color='red', marker='v', 
                       s=100, label='Sell Signal', zorder=5)
        
        ax1.set_title(f'{self.symbol} - Price Action & Trading Signals', fontsize=16, fontweight='bold')
        ax1.set_ylabel('Price ($)', fontsize=12)
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # 2. Returns Comparison
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(self.data.index, (self.data['Cumulative_Strategy_Returns'] - 1) * 100, 
                label='Strategy', linewidth=2, color='blue')
        ax2.plot(self.data.index, (self.data['Cumulative_Market_Returns'] - 1) * 100, 
                label='Buy & Hold', linewidth=2, color='orange')
        ax2.set_title('Cumulative Returns Comparison', fontweight='bold')
        ax2.set_ylabel('Returns (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Portfolio Value
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(self.data.index, self.data['Portfolio_Value'], color='green', linewidth=2)
        ax3.set_title('Portfolio Value Over Time', fontweight='bold')
        ax3.set_ylabel('Portfolio Value ($)')
        ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        ax3.grid(True, alpha=0.3)
        
        # 4. RSI
        ax4 = fig.add_subplot(gs[2, 0])
        ax4.plot(self.data.index, self.data['RSI'], color='purple', linewidth=1)
        ax4.axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
        ax4.axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
        ax4.fill_between(self.data.index, 30, 70, alpha=0.1, color='gray')
        ax4.set_title('RSI Indicator', fontweight='bold')
        ax4.set_ylabel('RSI')
        ax4.set_ylim(0, 100)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. MACD
        ax5 = fig.add_subplot(gs[2, 1])
        ax5.plot(self.data.index, self.data['MACD'], label='MACD', color='blue')
        ax5.plot(self.data.index, self.data['MACD_Signal'], label='Signal', color='red')
        ax5.bar(self.data.index, self.data['MACD_Histogram'], label='Histogram', 
               color='gray', alpha=0.3)
        ax5.set_title('MACD Indicator', fontweight='bold')
        ax5.set_ylabel('MACD')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Drawdown
        ax6 = fig.add_subplot(gs[3, 0])
        cumulative = self.data['Cumulative_Strategy_Returns']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max * 100
        ax6.fill_between(self.data.index, drawdown, 0, color='red', alpha=0.3)
        ax6.plot(self.data.index, drawdown, color='red', linewidth=1)
        ax6.set_title('Strategy Drawdown', fontweight='bold')
        ax6.set_ylabel('Drawdown (%)')
        ax6.grid(True, alpha=0.3)
        
        # 7. Volume (if available)
        if 'Volume' in self.data.columns:
            ax7 = fig.add_subplot(gs[3, 1])
            ax7.bar(self.data.index, self.data['Volume'], alpha=0.6, color='lightblue')
            ax7.plot(self.data.index, self.data['Volume_MA'], color='darkblue', linewidth=2, label='Volume MA')
            ax7.set_title('Trading Volume', fontweight='bold')
            ax7.set_ylabel('Volume')
            ax7.legend()
            ax7.grid(True, alpha=0.3)
        
        plt.suptitle(f'Comprehensive Trading Analysis - {self.symbol}', fontsize=20, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        print("✅ Professional charts created successfully")
    
    def print_detailed_report(self):
        """Generate comprehensive performance report"""
        metrics = self.calculate_performance_metrics()
        
        print("\n" + "="*80)
        print(f"{'🚀 ADVANCED TRADING STRATEGY PERFORMANCE REPORT':^80}")
        print("="*80)
        print(f"Symbol: {self.symbol} | Period: {self.start_date} to {self.end_date}")
        print(f"Initial Capital: ${self.initial_capital:,}")
        print("="*80)
        
        print(f"\n📈 RETURN ANALYSIS:")
        print(f"{'Strategy Total Return:':<30} {metrics['Total_Strategy_Return']:>12.2%}")
        print(f"{'Market Total Return:':<30} {metrics['Total_Market_Return']:>12.2%}")
        print(f"{'Excess Return:':<30} {metrics['Excess_Return']:>12.2%}")
        print(f"{'Annualized Strategy Return:':<30} {metrics['Annualized_Strategy_Return']:>12.2%}")
        print(f"{'Annualized Market Return:':<30} {metrics['Annualized_Market_Return']:>12.2%}")
        
        print(f"\n⚖️ RISK ANALYSIS:")
        print(f"{'Strategy Volatility:':<30} {metrics['Strategy_Volatility']:>12.2%}")
        print(f"{'Market Volatility:':<30} {metrics['Market_Volatility']:>12.2%}")
        print(f"{'Sharpe Ratio:':<30} {metrics['Sharpe_Ratio']:>12.3f}")
        print(f"{'Information Ratio:':<30} {metrics['Information_Ratio']:>12.3f}")
        print(f"{'Maximum Drawdown:':<30} {metrics['Max_Drawdown']:>12.2%}")
        print(f"{'Calmar Ratio:':<30} {metrics['Calmar_Ratio']:>12.3f}")
        
        print(f"\n🔄 TRADING ANALYSIS:")
        print(f"{'Total Trades:':<30} {metrics['Total_Trades']:>12}")
        print(f"{'Win Rate:':<30} {metrics['Win_Rate']:>12.2%}")
        print(f"{'Average Trade Return:':<30} {metrics['Avg_Trade_Return']:>12.2%}")
        print(f"{'Best Trade:':<30} {metrics['Best_Trade']:>12.2%}")
        print(f"{'Worst Trade:':<30} {metrics['Worst_Trade']:>12.2%}")
        print(f"{'Average Win:':<30} {metrics['Avg_Win']:>12.2%}")
        print(f"{'Average Loss:':<30} {metrics['Avg_Loss']:>12.2%}")
        print(f"{'Win/Loss Ratio:':<30} {metrics['Win_Loss_Ratio']:>12.2f}")
        print(f"{'Avg Trade Duration:':<30} {metrics['Avg_Trade_Duration']:>9.1f} days")
        
        # Performance Rating System
        score = 0
        if metrics['Sharpe_Ratio'] > 1.0: score += 1
        if metrics['Total_Strategy_Return'] > metrics['Total_Market_Return']: score += 1
        if metrics['Max_Drawdown'] > -0.20: score += 1
        if metrics['Win_Rate'] > 0.50: score += 1
        if metrics['Information_Ratio'] > 0.5: score += 1
        
        ratings = ["Poor 🔴", "Below Average 🟡", "Average 🟡", "Good 🟢", "Very Good 🟢", "Excellent 🟢"]
        rating = ratings[min(score, 5)]
        
        print(f"\n⭐ PERFORMANCE RATING: {rating} ({score}/5)")
        
        # Final Portfolio Value
        final_value = self.initial_capital * (1 + metrics['Total_Strategy_Return'])
        profit_loss = final_value - self.initial_capital
        
        print(f"\n💰 FINAL RESULTS:")
        print(f"{'Final Portfolio Value:':<30} ${final_value:>12,.2f}")
        print(f"{'Total Profit/Loss:':<30} ${profit_loss:>12,.2f}")
        
        print("="*80)
        
        # Trade Summary
        if self.trades:
            print(f"\n📊 RECENT TRADES SUMMARY:")
            print("-"*80)
            recent_trades = self.trades[-5:] if len(self.trades) >= 5 else self.trades
            print(f"{'Entry Date':<12} {'Exit Date':<12} {'Entry':<10} {'Exit':<10} {'P&L %':<10} {'Days':<6}")
            print("-"*80)
            for trade in recent_trades:
                print(f"{trade['Entry_Date'].strftime('%Y-%m-%d'):<12} "
                      f"{trade['Exit_Date'].strftime('%Y-%m-%d'):<12} "
                      f"${trade['Entry_Price']:<9.2f} "
                      f"${trade['Exit_Price']:<9.2f} "
                      f"{trade['Profit_Loss']:<9.2%} "
                      f"{trade['Duration']:<6}")
            print("-"*80)
        
        return metrics

def compare_strategies(symbol='AAPL', start_date='2021-01-01', end_date='2024-01-01'):
    """Compare multiple trading strategies"""
    print(f"\n🔄 STRATEGY COMPARISON FOR {symbol}")
    print("="*60)
    
    strategies = {
        'hybrid': '🔄 Hybrid Multi-Factor',
        'moving_average': '📈 Moving Average Crossover', 
        'ema_crossover': '⚡ EMA Crossover',
        'rsi_mean_reversion': '🎯 RSI Mean Reversion'
    }
    
    results = {}
    
    for strategy_key, strategy_name in strategies.items():
        print(f"\n🧪 Testing {strategy_name}...")
        
        sim = TradingStrategySimulator(symbol, start_date, end_date)
        
        if not sim.fetch_data():
            continue
            
        sim.calculate_technical_indicators()
        sim.generate_trading_signals(strategy=strategy_key)
        sim.backtest_strategy()
        
        metrics = sim.calculate_performance_metrics()
        results[strategy_name] = {
            'Total Return': metrics['Total_Strategy_Return'],
            'Sharpe Ratio': metrics['Sharpe_Ratio'],
            'Max Drawdown': metrics['Max_Drawdown'],
            'Win Rate': metrics['Win_Rate'],
            'Total Trades': metrics['Total_Trades']
        }
    
    # Display comparison table
    print(f"\n📊 STRATEGY COMPARISON RESULTS:")
    print("="*90)
    print(f"{'Strategy':<25} {'Return':<10} {'Sharpe':<8} {'Max DD':<10} {'Win Rate':<10} {'Trades':<8}")
    print("="*90)
    
    for strategy, metrics in results.items():
        print(f"{strategy:<25} {metrics['Total Return']:<9.2%} "
              f"{metrics['Sharpe Ratio']:<7.3f} {metrics['Max Drawdown']:<9.2%} "
              f"{metrics['Win Rate']:<9.2%} {metrics['Total Trades']:<8}")
    
    print("="*90)
    
    # Find best strategy
    best_strategy = max(results.items(), key=lambda x: x[1]['Sharpe Ratio'])
    print(f"\n🏆 BEST PERFORMING STRATEGY: {best_strategy[0]}")
    print(f"   Sharpe Ratio: {best_strategy[1]['Sharpe Ratio']:.3f}")
    
    return results

def main():
    """Main execution function - Perfect for interviews!"""
    print("🚀 ADVANCED TRADING STRATEGY SIMULATOR")
    print("=" * 50)
    print("Designed for Financial Markets Analysis")
    print("Author: [Your Name] | Future First Interview Project")
    print("=" * 50)
    
    # Configuration
    SYMBOL = 'AAPL'  # Change this to test different stocks
    START_DATE = '2020-01-01'
    END_DATE = '2024-01-01'
    INITIAL_CAPITAL = 100000
    STRATEGY = 'hybrid'  # Options: hybrid, moving_average, ema_crossover, rsi_mean_reversion
    
    print(f"\n📋 SIMULATION PARAMETERS:")
    print(f"   Stock Symbol: {SYMBOL}")
    print(f"   Period: {START_DATE} to {END_DATE}")
    print(f"   Initial Capital: ${INITIAL_CAPITAL:,}")
    print(f"   Strategy: {STRATEGY.replace('_', ' ').title()}")
    
    # Initialize and run simulation
    simulator = TradingStrategySimulator(SYMBOL, START_DATE, END_DATE, INITIAL_CAPITAL)
    
    # Step-by-step execution
    if not simulator.fetch_data():
        print("❌ Failed to fetch data. Please check symbol and dates.")
        return
    
    simulator.calculate_technical_indicators()
    simulator.generate_trading_signals(strategy=STRATEGY)
    simulator.backtest_strategy()
    
    # Generate comprehensive report
    metrics = simulator.print_detailed_report()
    
    # Create professional visualizations
    simulator.create_professional_charts()
    
    # Strategy comparison
    print(f"\n🔄 Would you like to compare different strategies? (y/n): ", end="")
    response = input().lower().strip()
    
    if response == 'y':
        compare_strategies(SYMBOL, START_DATE, END_DATE)
    
    print(f"\n✅ Analysis completed successfully!")
    print(f"💡 Pro tip: Try different symbols (TSLA, MSFT, GOOGL) or time periods!")
    
    return simulator

if __name__ == "__main__":
    # Run the main simulation
    simulator = main()
    
    # Keep the plots open (for VS Code)
    input("\nPress Enter to close all plots and exit...")
    plt.close('all')