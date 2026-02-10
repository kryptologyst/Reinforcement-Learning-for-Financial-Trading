"""Streamlit demo for RL Financial Trading."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import yaml
from typing import Dict, Any, Optional
import os

from src.envs.financial_trading_env import FinancialTradingEnv
from src.algorithms.agents import DQNAgent, DoubleDQNAgent, PPOAgent, SACAgent
from src.utils.utils import set_seed, get_device, create_evaluation_report


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_sample_data(n_periods: int = 500) -> pd.DataFrame:
    """Generate sample financial data."""
    np.random.seed(42)
    
    # Generate price data with trend and volatility
    returns = np.random.normal(0.0005, 0.02, n_periods)
    prices = 100 * np.exp(np.cumsum(returns))
    
    # Generate OHLCV data
    data = []
    for i, price in enumerate(prices):
        volatility = np.random.uniform(0.01, 0.03)
        high = price * (1 + volatility)
        low = price * (1 - volatility)
        open_price = prices[i-1] if i > 0 else price
        volume = np.random.uniform(1000000, 5000000)
        
        data.append({
            'open': open_price,
            'high': high,
            'low': low,
            'close': price,
            'volume': volume
        })
    
    return pd.DataFrame(data)


def create_price_chart(price_data: pd.DataFrame) -> go.Figure:
    """Create candlestick chart for price data."""
    fig = go.Figure(data=go.Candlestick(
        x=list(range(len(price_data))),
        open=price_data['open'],
        high=price_data['high'],
        low=price_data['low'],
        close=price_data['close'],
        name="Price"
    ))
    
    fig.update_layout(
        title="Price Chart",
        xaxis_title="Time",
        yaxis_title="Price",
        height=400
    )
    
    return fig


def create_portfolio_chart(portfolio_history: list, initial_balance: float) -> go.Figure:
    """Create portfolio value chart."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=list(range(len(portfolio_history))),
        y=portfolio_history,
        mode='lines',
        name='Portfolio Value',
        line=dict(color='blue')
    ))
    
    # Add initial balance line
    fig.add_hline(
        y=initial_balance,
        line_dash="dash",
        line_color="red",
        annotation_text="Initial Balance"
    )
    
    fig.update_layout(
        title="Portfolio Value Over Time",
        xaxis_title="Time",
        yaxis_title="Portfolio Value ($)",
        height=400
    )
    
    return fig


def create_trades_chart(trades: list, price_data: pd.DataFrame) -> go.Figure:
    """Create chart showing trades on price data."""
    fig = go.Figure()
    
    # Add price line
    fig.add_trace(go.Scatter(
        x=list(range(len(price_data))),
        y=price_data['close'],
        mode='lines',
        name='Price',
        line=dict(color='blue')
    ))
    
    # Add buy signals
    buy_trades = [t for t in trades if t['action'] == 'buy']
    if buy_trades:
        buy_steps = [t['step'] for t in buy_trades]
        buy_prices = [t['price'] for t in buy_trades]
        
        fig.add_trace(go.Scatter(
            x=buy_steps,
            y=buy_prices,
            mode='markers',
            name='Buy',
            marker=dict(color='green', size=10, symbol='triangle-up')
        ))
    
    # Add sell signals
    sell_trades = [t for t in trades if t['action'] == 'sell']
    if sell_trades:
        sell_steps = [t['step'] for t in sell_trades]
        sell_prices = [t['price'] for t in sell_trades]
        
        fig.add_trace(go.Scatter(
            x=sell_steps,
            y=sell_prices,
            mode='markers',
            name='Sell',
            marker=dict(color='red', size=10, symbol='triangle-down')
        ))
    
    fig.update_layout(
        title="Trading Signals on Price Chart",
        xaxis_title="Time",
        yaxis_title="Price",
        height=400
    )
    
    return fig


def run_simulation(agent_name: str, price_data: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, Any]:
    """Run trading simulation with specified agent."""
    # Create environment
    env = FinancialTradingEnv(
        price_data=price_data,
        initial_balance=config['env']['initial_balance'],
        transaction_cost=config['env']['transaction_cost'],
        max_position=config['env']['max_position'],
        lookback_window=config['env']['lookback_window'],
        seed=42
    )
    
    # Get state size
    state_size = env.observation_space.shape[-1]
    
    # Create agent
    if agent_name == 'dqn':
        agent = DQNAgent(
            state_size=state_size,
            action_size=3,
            **config['agents']['dqn']
        )
    elif agent_name == 'double_dqn':
        agent = DoubleDQNAgent(
            state_size=state_size,
            action_size=3,
            **config['agents']['double_dqn']
        )
    elif agent_name == 'ppo':
        agent = PPOAgent(
            state_size=state_size,
            action_size=1,
            **config['agents']['ppo']
        )
    elif agent_name == 'sac':
        agent = SACAgent(
            state_size=state_size,
            action_size=1,
            **config['agents']['sac']
        )
    
    # Run simulation
    state, _ = env.reset()
    done = False
    step_count = 0
    
    while not done and step_count < 1000:  # Limit steps for demo
        # Select action
        if isinstance(agent, (DQNAgent, DoubleDQNAgent)):
            action = agent.act(state, training=False)
            action_continuous = np.array([action - 1])
        else:
            action = agent.act(state, training=False)
            action_continuous = np.array([action])
        
        # Take step
        next_state, reward, terminated, truncated, info = env.step(action_continuous)
        done = terminated or truncated
        
        state = next_state
        step_count += 1
    
    # Create evaluation report
    returns_array = np.array([info['portfolio_return']])
    portfolio_values_array = np.array(env.portfolio_history)
    
    report = create_evaluation_report(
        returns_array,
        portfolio_values_array,
        env.trades,
        env.initial_balance
    )
    
    return {
        'portfolio_history': env.portfolio_history,
        'trades': env.trades,
        'final_info': info,
        'evaluation_report': report
    }


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="RL Financial Trading Demo",
        page_icon="📈",
        layout="wide"
    )
    
    st.title("📈 Reinforcement Learning for Financial Trading")
    
    # Safety disclaimer
    st.warning("""
    **⚠️ IMPORTANT DISCLAIMER:**
    
    This is a research and educational demonstration. The algorithms and results shown here are:
    - NOT intended for production trading
    - NOT financial advice
    - NOT guaranteed to be profitable
    - Subject to significant risks and limitations
    
    Real financial markets are much more complex than this simulation. Always consult with qualified financial professionals before making any investment decisions.
    """)
    
    # Load configuration
    try:
        config = load_config('configs/training_config.yaml')
    except FileNotFoundError:
        st.error("Configuration file not found. Please ensure configs/training_config.yaml exists.")
        return
    
    # Sidebar controls
    st.sidebar.header("🎛️ Controls")
    
    # Agent selection
    agent_name = st.sidebar.selectbox(
        "Select RL Agent",
        ["dqn", "double_dqn", "ppo", "sac"],
        format_func=lambda x: x.upper().replace("_", " ")
    )
    
    # Data parameters
    st.sidebar.subheader("📊 Data Parameters")
    n_periods = st.sidebar.slider("Number of Periods", 100, 1000, 500)
    volatility = st.sidebar.slider("Market Volatility", 0.01, 0.05, 0.02)
    
    # Environment parameters
    st.sidebar.subheader("🏦 Environment Parameters")
    initial_balance = st.sidebar.number_input("Initial Balance ($)", 10000, 1000000, 100000)
    transaction_cost = st.sidebar.slider("Transaction Cost (%)", 0.0, 0.01, 0.001)
    max_position = st.sidebar.slider("Max Position (%)", 0.1, 1.0, 1.0)
    
    # Update config with sidebar values
    config['env']['initial_balance'] = initial_balance
    config['env']['transaction_cost'] = transaction_cost
    config['env']['max_position'] = max_position
    
    # Generate data
    with st.spinner("Generating market data..."):
        price_data = generate_sample_data(n_periods)
    
    # Display price chart
    st.subheader("📈 Market Data")
    price_chart = create_price_chart(price_data)
    st.plotly_chart(price_chart, use_container_width=True)
    
    # Run simulation button
    if st.button("🚀 Run Trading Simulation", type="primary"):
        with st.spinner(f"Running {agent_name.upper()} simulation..."):
            results = run_simulation(agent_name, price_data, config)
        
        # Display results
        st.subheader("📊 Simulation Results")
        
        # Create tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Portfolio Performance", "🎯 Trading Signals", "📋 Metrics", "📊 Analysis"])
        
        with tab1:
            # Portfolio value chart
            portfolio_chart = create_portfolio_chart(
                results['portfolio_history'], 
                config['env']['initial_balance']
            )
            st.plotly_chart(portfolio_chart, use_container_width=True)
            
            # Portfolio metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric(
                    "Final Portfolio Value",
                    f"${results['final_info']['portfolio_value']:,.2f}"
                )
            with col2:
                st.metric(
                    "Total Return",
                    f"{results['final_info']['portfolio_return']:.2%}"
                )
            with col3:
                st.metric(
                    "Total Trades",
                    results['final_info']['total_trades']
                )
            with col4:
                st.metric(
                    "Current Price",
                    f"${results['final_info']['current_price']:.2f}"
                )
        
        with tab2:
            # Trading signals chart
            trades_chart = create_trades_chart(results['trades'], price_data)
            st.plotly_chart(trades_chart, use_container_width=True)
            
            # Trade details
            if results['trades']:
                st.subheader("📋 Trade Details")
                trades_df = pd.DataFrame(results['trades'])
                st.dataframe(trades_df, use_container_width=True)
            else:
                st.info("No trades were executed during this simulation.")
        
        with tab3:
            # Evaluation metrics
            st.subheader("📊 Performance Metrics")
            
            report = results['evaluation_report']
            
            # Create metrics in columns
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Total Return", f"{report['total_return']:.2%}")
                st.metric("Annualized Return", f"{report['annualized_return']:.2%}")
                st.metric("Volatility", f"{report['volatility']:.2%}")
                st.metric("Sharpe Ratio", f"{report['sharpe_ratio']:.3f}")
                st.metric("Sortino Ratio", f"{report['sortino_ratio']:.3f}")
            
            with col2:
                st.metric("Calmar Ratio", f"{report['calmar_ratio']:.3f}")
                st.metric("Max Drawdown", f"{report['max_drawdown']:.2%}")
                st.metric("VaR (95%)", f"{report['var_95']:.2%}")
                st.metric("CVaR (95%)", f"{report['cvar_95']:.2%}")
                st.metric("Win Rate", f"{report['win_rate']:.2%}")
        
        with tab4:
            # Risk analysis
            st.subheader("🔍 Risk Analysis")
            
            # Drawdown analysis
            portfolio_values = np.array(results['portfolio_history'])
            running_max = np.maximum.accumulate(portfolio_values)
            drawdown = (running_max - portfolio_values) / running_max
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(drawdown))),
                y=drawdown,
                mode='lines',
                name='Drawdown',
                line=dict(color='red')
            ))
            
            fig.update_layout(
                title="Portfolio Drawdown",
                xaxis_title="Time",
                yaxis_title="Drawdown",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Returns distribution
            if len(results['portfolio_history']) > 1:
                returns = np.diff(results['portfolio_history']) / results['portfolio_history'][:-1]
                
                fig = px.histogram(
                    x=returns,
                    title="Returns Distribution",
                    labels={'x': 'Returns', 'y': 'Frequency'},
                    nbins=30
                )
                
                st.plotly_chart(fig, use_container_width=True)
    
    # Information section
    st.subheader("ℹ️ About This Demo")
    
    st.markdown("""
    This demo showcases different reinforcement learning algorithms applied to financial trading:
    
    - **DQN (Deep Q-Network)**: Uses deep neural networks to approximate Q-values for discrete actions
    - **Double DQN**: Reduces overestimation bias by using separate networks for action selection and evaluation
    - **PPO (Proximal Policy Optimization)**: Policy gradient method with clipped objective for continuous actions
    - **SAC (Soft Actor-Critic)**: Off-policy actor-critic method with entropy regularization
    
    The environment simulates realistic trading conditions including:
    - Transaction costs
    - Position limits
    - Risk constraints
    - Technical indicators
    
    **Note**: This is a simplified simulation for educational purposes. Real financial markets are much more complex and unpredictable.
    """)


if __name__ == "__main__":
    main()
