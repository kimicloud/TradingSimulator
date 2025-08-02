import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objs as go
import plotly.express as px
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Enhanced Trading Strategy Simulator for Web Dashboard
class WebTradingSimulator:
    def __init__(self, symbol, start_date, end_date, initial_capital=100000):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.data = None
        self.trades = []
        
    def fetch_data(self):
        try:
            self.data = yf.download(self.symbol, start=self.start_date, end=self.end_date)
            
            # Fix multi-level columns issue
            if isinstance(self.data.columns, pd.MultiIndex):
                self.data.columns = self.data.columns.droplevel(1)
            
            # Ensure we have the required columns
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in self.data.columns for col in required_columns):
                return False
                
            return not self.data.empty
        except Exception as e:
            print(f"Error fetching data: {e}")
            return False
    
    def calculate_indicators(self, short_window=20, long_window=50):
        if self.data is None:
            return False
        
        try:
            # Ensure we're working with Series, not DataFrames
            close_prices = self.data['Close']
            if isinstance(close_prices, pd.DataFrame):
                close_prices = close_prices.iloc[:, 0]  # Take first column if DataFrame
            
            # Technical Indicators
            self.data['MA_Short'] = close_prices.rolling(window=short_window).mean()
            self.data['MA_Long'] = close_prices.rolling(window=long_window).mean()
            self.data['EMA_Short'] = close_prices.ewm(span=short_window).mean()
            self.data['EMA_Long'] = close_prices.ewm(span=long_window).mean()
            
            # RSI
            delta = close_prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            self.data['RSI'] = 100 - (100 / (1 + rs))
            
            # MACD
            exp1 = close_prices.ewm(span=12).mean()
            exp2 = close_prices.ewm(span=26).mean()
            self.data['MACD'] = exp1 - exp2
            self.data['MACD_Signal'] = self.data['MACD'].ewm(span=9).mean()
            
            # Bollinger Bands
            bb_middle = close_prices.rolling(window=20).mean()
            bb_std = close_prices.rolling(window=20).std()
            self.data['BB_Middle'] = bb_middle
            self.data['BB_Upper'] = bb_middle + (bb_std * 2)
            self.data['BB_Lower'] = bb_middle - (bb_std * 2)
            
            return True
        except Exception as e:
            print(f"Error calculating indicators: {e}")
            return False
    
    def generate_signals(self, strategy='hybrid'):
        if self.data is None:
            return False
        
        self.data['Signal'] = 0
        self.data['Position'] = 0
        
        if strategy == 'moving_average':
            self.data['Signal'] = np.where(self.data['MA_Short'] > self.data['MA_Long'], 1, 0)
        elif strategy == 'ema_crossover':
            self.data['Signal'] = np.where(self.data['EMA_Short'] > self.data['EMA_Long'], 1, 0)
        elif strategy == 'rsi_mean_reversion':
            self.data['Signal'] = np.where(
                (self.data['RSI'] < 30) | 
                ((self.data['RSI'] > 70) & (self.data['RSI'].shift(1) <= 70)), 1, 0)
        elif strategy == 'hybrid':
            conditions_buy = (
                (self.data['EMA_Short'] > self.data['EMA_Long']) &
                (self.data['RSI'] > 30) & (self.data['RSI'] < 70) &
                (self.data['MACD'] > self.data['MACD_Signal']) &
                (self.data['Close'] > self.data['BB_Lower'])
            )
            conditions_sell = (
                (self.data['EMA_Short'] < self.data['EMA_Long']) |
                (self.data['RSI'] > 80) |
                (self.data['Close'] < self.data['BB_Lower'])
            )
            self.data['Signal'] = np.where(conditions_buy, 1, np.where(conditions_sell, -1, 0))
        
        self.data['Position'] = self.data['Signal'].replace(to_replace=0, method='ffill').fillna(0)
        self.data['Signal_Change'] = self.data['Position'].diff()
        return True
    
    def backtest(self, transaction_cost=0.001):
        if self.data is None:
            return False
        
        self.data['Returns'] = self.data['Close'].pct_change()
        self.data['Strategy_Returns'] = self.data['Position'].shift(1) * self.data['Returns']
        
        # Apply transaction costs
        trades_mask = (self.data['Signal_Change'] != 0) & (self.data['Signal_Change'].notna())
        transaction_costs = trades_mask * transaction_cost
        self.data['Strategy_Returns'] = self.data['Strategy_Returns'] - transaction_costs
        
        # Cumulative returns
        self.data['Cumulative_Market_Returns'] = (1 + self.data['Returns']).cumprod()
        self.data['Cumulative_Strategy_Returns'] = (1 + self.data['Strategy_Returns']).cumprod()
        
        return True
    
    def calculate_metrics(self):
        if self.data is None:
            return {}
        
        strategy_returns = self.data['Strategy_Returns'].dropna()
        market_returns = self.data['Returns'].dropna()
        
        metrics = {}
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
        
        # Sharpe Ratio
        risk_free_rate = 0.02
        metrics['Sharpe_Ratio'] = (metrics['Annualized_Strategy_Return'] - risk_free_rate) / metrics['Strategy_Volatility']
        
        # Maximum Drawdown
        cumulative = self.data['Cumulative_Strategy_Returns']
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        metrics['Max_Drawdown'] = drawdown.min()
        
        # Win rate
        profitable_trades = len([1 for _, row in self.data.iterrows() if row['Strategy_Returns'] > 0])
        total_trades = len([1 for _, row in self.data.iterrows() if row['Strategy_Returns'] != 0])
        metrics['Win_Rate'] = profitable_trades / total_trades if total_trades > 0 else 0
        
        return metrics

# Initialize Dash app
app = dash.Dash(__name__)
app.title = "🚀 Advanced Trading Strategy Simulator"

# Custom CSS styling
app.layout = html.Div([
    html.Div([
        html.H1("🚀 Advanced Trading Strategy Simulator", 
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': '30px',
                       'fontFamily': 'Arial, sans-serif', 'fontSize': '2.5em'}),
        
        html.Div([
            html.H3("📊 Strategy Configuration", style={'color': '#34495e', 'marginBottom': '20px'}),
            
            html.Div([
                html.Div([
                    html.Label("Stock Symbol:", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                    dcc.Input(id='symbol-input', value='AAPL', type='text', 
                             style={'width': '100%', 'padding': '8px', 'borderRadius': '5px', 'border': '1px solid #bdc3c7'})
                ], style={'width': '23%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.Label("Start Date:", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                    dcc.DatePickerSingle(id='start-date', date='2020-01-01',
                                       style={'width': '100%'})
                ], style={'width': '23%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.Label("End Date:", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                    dcc.DatePickerSingle(id='end-date', date='2024-01-01',
                                       style={'width': '100%'})
                ], style={'width': '23%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.Label("Strategy:", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                    dcc.Dropdown(id='strategy-dropdown',
                               options=[
                                   {'label': '🔄 Hybrid Strategy', 'value': 'hybrid'},
                                   {'label': '📈 Moving Average', 'value': 'moving_average'},
                                   {'label': '⚡ EMA Crossover', 'value': 'ema_crossover'},
                                   {'label': '🎯 RSI Mean Reversion', 'value': 'rsi_mean_reversion'}
                               ],
                               value='hybrid',
                               style={'borderRadius': '5px'})
                ], style={'width': '23%', 'display': 'inline-block'})
            ], style={'marginBottom': '20px'}),
            
            html.Div([
                html.Button('🚀 Run Backtest', id='run-button', n_clicks=0,
                           style={'backgroundColor': '#3498db', 'color': 'white', 'padding': '12px 30px',
                                 'border': 'none', 'borderRadius': '5px', 'fontSize': '16px',
                                 'cursor': 'pointer', 'marginRight': '10px'}),
                
                html.Button('📊 Compare Strategies', id='compare-button', n_clicks=0,
                           style={'backgroundColor': '#e74c3c', 'color': 'white', 'padding': '12px 30px',
                                 'border': 'none', 'borderRadius': '5px', 'fontSize': '16px',
                                 'cursor': 'pointer'})
            ], style={'textAlign': 'center', 'marginBottom': '30px'})
        ], style={'backgroundColor': '#ecf0f1', 'padding': '20px', 'borderRadius': '10px', 'marginBottom': '30px'}),
        
        # Loading indicator
        dcc.Loading(
            id="loading",
            children=[html.Div(id="loading-output")],
            type="default",
        ),
        
        # Results section
        html.Div(id='results-section', children=[])
        
    ], style={'maxWidth': '1200px', 'margin': '0 auto', 'padding': '20px'})
])

@app.callback(
    Output('results-section', 'children'),
    [Input('run-button', 'n_clicks')],
    [dash.dependencies.State('symbol-input', 'value'),
     dash.dependencies.State('start-date', 'date'),
     dash.dependencies.State('end-date', 'date'),
     dash.dependencies.State('strategy-dropdown', 'value')]
)
def run_backtest(n_clicks, symbol, start_date, end_date, strategy):
    if n_clicks == 0:
        return html.Div()
    
    # Run simulation
    simulator = WebTradingSimulator(symbol, start_date, end_date)
    
    if not simulator.fetch_data():
        return html.Div([
            html.H3("❌ Error", style={'color': '#e74c3c'}),
            html.P(f"Could not fetch data for {symbol}. Please check the symbol and try again.")
        ])
    
    simulator.calculate_indicators()
    simulator.generate_signals(strategy)
    simulator.backtest()
    metrics = simulator.calculate_metrics()
    
    # Create charts
    data = simulator.data.reset_index()
    
    # Price chart with signals
    price_fig = go.Figure()
    price_fig.add_trace(go.Scatter(x=data['Date'], y=data['Close'], name='Close Price', line=dict(color='#2c3e50')))
    price_fig.add_trace(go.Scatter(x=data['Date'], y=data['MA_Short'], name='MA Short', line=dict(color='#3498db', width=1)))
    price_fig.add_trace(go.Scatter(x=data['Date'], y=data['MA_Long'], name='MA Long', line=dict(color='#e74c3c', width=1)))
    
    # Add buy/sell signals
    buy_signals = data[data['Signal_Change'] == 1]
    sell_signals = data[data['Signal_Change'] == -1]
    
    if not buy_signals.empty:
        price_fig.add_trace(go.Scatter(x=buy_signals['Date'], y=buy_signals['Close'], 
                                     mode='markers', name='Buy Signal', 
                                     marker=dict(symbol='triangle-up', size=12, color='green')))
    
    if not sell_signals.empty:
        price_fig.add_trace(go.Scatter(x=sell_signals['Date'], y=sell_signals['Close'], 
                                     mode='markers', name='Sell Signal', 
                                     marker=dict(symbol='triangle-down', size=12, color='red')))
    
    price_fig.update_layout(title=f'{symbol} - Price Action with Trading Signals', 
                           xaxis_title='Date', yaxis_title='Price ($)',
                           template='plotly_white', height=500)
    
    # Returns comparison chart
    returns_fig = go.Figure()
    returns_fig.add_trace(go.Scatter(x=data['Date'], y=(data['Cumulative_Strategy_Returns'] - 1) * 100,
                                   name='Strategy', line=dict(color='#3498db', width=3)))
    returns_fig.add_trace(go.Scatter(x=data['Date'], y=(data['Cumulative_Market_Returns'] - 1) * 100,
                                   name='Buy & Hold', line=dict(color='#e74c3c', width=3)))
    
    returns_fig.update_layout(title='Cumulative Returns Comparison (%)', 
                            xaxis_title='Date', yaxis_title='Returns (%)',
                            template='plotly_white', height=400)
    
    # RSI chart
    rsi_fig = go.Figure()
    rsi_fig.add_trace(go.Scatter(x=data['Date'], y=data['RSI'], name='RSI', line=dict(color='purple')))
    rsi_fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)")
    rsi_fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")
    rsi_fig.update_layout(title='RSI Indicator', xaxis_title='Date', yaxis_title='RSI',
                         template='plotly_white', height=300)
    
    # Performance metrics table
    metrics_data = [
        {'Metric': 'Total Strategy Return', 'Value': f"{metrics['Total_Strategy_Return']:.2%}"},
        {'Metric': 'Total Market Return', 'Value': f"{metrics['Total_Market_Return']:.2%}"},
        {'Metric': 'Excess Return', 'Value': f"{metrics['Excess_Return']:.2%}"},
        {'Metric': 'Annualized Strategy Return', 'Value': f"{metrics['Annualized_Strategy_Return']:.2%}"},
        {'Metric': 'Strategy Volatility', 'Value': f"{metrics['Strategy_Volatility']:.2%}"},
        {'Metric': 'Sharpe Ratio', 'Value': f"{metrics['Sharpe_Ratio']:.3f}"},
        {'Metric': 'Maximum Drawdown', 'Value': f"{metrics['Max_Drawdown']:.2%}"},
        {'Metric': 'Win Rate', 'Value': f"{metrics['Win_Rate']:.2%}"}
    ]
    
    # Performance rating
    score = 0
    if metrics['Sharpe_Ratio'] > 1.0: score += 1
    if metrics['Total_Strategy_Return'] > metrics['Total_Market_Return']: score += 1
    if metrics['Max_Drawdown'] > -0.20: score += 1
    if metrics['Win_Rate'] > 0.50: score += 1
    
    rating = ["🔴 Poor", "🟡 Fair", "🟢 Good", "🟢 Excellent"][score]
    
    return html.Div([
        html.H2(f"📊 Backtest Results - {symbol} ({strategy.replace('_', ' ').title()})", 
                style={'color': '#2c3e50', 'marginBottom': '20px'}),
        
        # Performance rating
        html.Div([
            html.H3(f"⭐ Overall Performance Rating: {rating} ({score}/4)", 
                   style={'textAlign': 'center', 'color': '#34495e', 'backgroundColor': '#ecf0f1', 
                         'padding': '15px', 'borderRadius': '10px', 'marginBottom': '20px'})
        ]),
        
        # Charts
        html.Div([
            dcc.Graph(figure=price_fig),
            html.Div([
                html.Div([dcc.Graph(figure=returns_fig)], style={'width': '60%', 'display': 'inline-block'}),
                html.Div([dcc.Graph(figure=rsi_fig)], style={'width': '40%', 'display': 'inline-block'})
            ])
        ]),
        
        # Metrics table
        html.Div([
            html.H3("📈 Performance Metrics", style={'color': '#34495e', 'marginBottom': '15px'}),
            dash_table.DataTable(
                data=metrics_data,
                columns=[{"name": "Metric", "id": "Metric"}, {"name": "Value", "id": "Value"}],
                style_cell={'textAlign': 'left', 'padding': '10px', 'fontFamily': 'Arial'},
                style_header={'backgroundColor': '#3498db', 'color': 'white', 'fontWeight': 'bold'},
                style_data_conditional=[
                    {
                        'if': {'row_index': 'odd'},
                        'backgroundColor': '#f8f9fa'
                    }
                ]
            )
        ], style={'marginTop': '20px'})
    ])

if __name__ == '__main__':
    print("🚀 Starting Trading Strategy Simulator Web Dashboard...")
    print("📊 Open your browser and go to: http://127.0.0.1:8050")
    print("✨ Features:")
    print("   - Interactive stock analysis")
    print("   - Multiple tradgit initing strategies")
    print("   - Real-time performance metrics")
    print("   - Professional visualizations")
    
    app.run(debug=True, host='127.0.0.1', port=8050)
