# Reinforcement Learning for Financial Trading

A comprehensive implementation of reinforcement learning algorithms applied to financial trading. This project focuses on research and education, providing clean, reproducible code with proper evaluation metrics and safety considerations.

## ⚠️ IMPORTANT DISCLAIMER

**This project is for RESEARCH AND EDUCATIONAL PURPOSES ONLY.**

- **NOT intended for production trading**
- **NOT financial advice**
- **NOT guaranteed to be profitable**
- **Subject to significant risks and limitations**

Real financial markets are much more complex than this simulation. Always consult with qualified financial professionals before making any investment decisions.

## Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Reinforcement-Learning-for-Financial-Trading.git
cd Reinforcement-Learning-for-Financial-Trading
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the interactive demo:
```bash
streamlit run demo/streamlit_demo.py
```

### Basic Usage

```python
from src.envs.financial_trading_env import FinancialTradingEnv
from src.algorithms.agents import DQNAgent
from src.utils.utils import set_seed, generate_sample_data

# Set seed for reproducibility
set_seed(42)

# Generate sample data
price_data = generate_sample_data(1000)

# Create environment
env = FinancialTradingEnv(price_data)

# Create agent
agent = DQNAgent(
    state_size=env.observation_space.shape[-1],
    action_size=3
)

# Train agent
for episode in range(1000):
    state, _ = env.reset()
    done = False
    while not done:
        action = agent.act(state, training=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        agent.remember(state, action, reward, next_state, terminated or truncated)
        agent.replay()
        state = next_state
        done = terminated or truncated
```

## 📁 Project Structure

```
rl-financial-trading/
├── src/
│   ├── algorithms/          # RL algorithms (DQN, PPO, SAC, etc.)
│   ├── envs/               # Trading environment
│   ├── models/             # Neural network architectures
│   ├── train/              # Training scripts
│   ├── eval/               # Evaluation scripts
│   └── utils/              # Utility functions
├── configs/                # Configuration files
├── demo/                   # Interactive demos
├── tests/                  # Unit tests
├── assets/                 # Generated plots and results
├── data/                   # Data files
├── checkpoints/            # Model checkpoints
└── docs/                   # Documentation
```

## Algorithms Implemented

### Model-Free Algorithms

- **DQN (Deep Q-Network)**: Deep neural network approximation of Q-values
- **Double DQN**: Reduces overestimation bias in Q-learning
- **PPO (Proximal Policy Optimization)**: Policy gradient method with clipped objective
- **SAC (Soft Actor-Critic)**: Off-policy actor-critic with entropy regularization

### Network Architectures

- **Standard Feedforward Networks**: Basic MLP architectures
- **LSTM Networks**: Sequential processing for time series data
- **Attention Networks**: Self-attention mechanisms for feature importance
- **Dueling Networks**: Separate value and advantage estimation

## Trading Environment

The `FinancialTradingEnv` provides a realistic trading simulation with:

### Features
- **Realistic Market Dynamics**: OHLCV data with technical indicators
- **Transaction Costs**: Configurable trading fees
- **Position Limits**: Maximum position size constraints
- **Risk Metrics**: Sharpe ratio, drawdown, VaR calculations
- **Technical Indicators**: SMA, EMA, MACD, RSI, Bollinger Bands

### State Space
- Price features (OHLCV + technical indicators)
- Portfolio state (balance, position, portfolio value)
- Historical lookback window

### Action Space
- **Discrete**: Buy, Sell, Hold
- **Continuous**: Position sizing (-1 to 1)

## Evaluation Metrics

### Performance Metrics
- **Total Return**: Overall portfolio performance
- **Annualized Return**: Return scaled to annual basis
- **Volatility**: Risk measure (standard deviation of returns)
- **Sharpe Ratio**: Risk-adjusted return metric
- **Sortino Ratio**: Downside risk-adjusted return
- **Calmar Ratio**: Return to maximum drawdown ratio

### Risk Metrics
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Value at Risk (VaR)**: Potential loss at confidence level
- **Conditional VaR (CVaR)**: Expected loss beyond VaR
- **Win Rate**: Percentage of profitable trades

### Trading Metrics
- **Total Trades**: Number of executed trades
- **Average Trade Return**: Mean return per trade
- **Transaction Costs**: Total fees paid

## Training

### Command Line Training

```bash
# Train all agents
python -m src.train.train --config configs/training_config.yaml --agent all

# Train specific agent
python -m src.train.train --config configs/training_config.yaml --agent dqn

# Use custom data
python -m src.train.train --config configs/training_config.yaml --data data/your_data.csv
```

### Configuration

Edit `configs/training_config.yaml` to customize:
- Environment parameters
- Agent hyperparameters
- Training settings
- Evaluation metrics

## Interactive Demo

The Streamlit demo provides an interactive interface to:

- **Visualize Market Data**: Candlestick charts and technical indicators
- **Run Simulations**: Test different agents on sample data
- **Analyze Results**: Performance metrics and risk analysis
- **Compare Agents**: Side-by-side performance comparison

### Launch Demo
```bash
streamlit run demo/streamlit_demo.py
```

## Testing

Run the test suite:

```bash
pytest tests/
```

## Results and Benchmarks

### Expected Performance (Sample Data)

| Agent | Total Return | Sharpe Ratio | Max Drawdown | Win Rate |
|-------|-------------|--------------|--------------|----------|
| DQN | 5-15% | 0.3-0.8 | 10-25% | 45-55% |
| Double DQN | 8-18% | 0.4-0.9 | 8-20% | 50-60% |
| PPO | 10-20% | 0.5-1.0 | 5-15% | 55-65% |
| SAC | 12-25% | 0.6-1.2 | 5-12% | 60-70% |

*Note: Results are on synthetic data and may not reflect real market performance.*

## Development

### Code Quality
- **Type Hints**: Full type annotation coverage
- **Documentation**: Google-style docstrings
- **Formatting**: Black code formatting
- **Linting**: Ruff static analysis
- **Testing**: Comprehensive unit tests

### Pre-commit Hooks
```bash
pre-commit install
pre-commit run --all-files
```

## Dependencies

### Core Dependencies
- `gymnasium>=0.29.0`: Modern RL environment interface
- `torch>=2.0.0`: Deep learning framework
- `numpy>=1.24.0`: Numerical computing
- `pandas>=2.0.0`: Data manipulation
- `matplotlib>=3.7.0`: Plotting
- `plotly>=5.15.0`: Interactive visualizations

### RL Libraries
- `stable-baselines3>=2.0.0`: RL algorithm implementations
- `sb3-contrib>=2.0.0`: Additional algorithms

### Development Tools
- `black>=23.0.0`: Code formatting
- `ruff>=0.1.0`: Fast linting
- `pytest>=7.4.0`: Testing framework
- `pre-commit>=3.4.0`: Git hooks

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run pre-commit hooks
6. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI Gym/Gymnasium for the RL environment interface
- PyTorch team for the deep learning framework
- Stable Baselines3 for RL algorithm implementations
- Streamlit for the interactive demo framework

## References

1. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature.
2. Schulman, J., et al. (2017). Proximal policy optimization algorithms. arXiv.
3. Haarnoja, T., et al. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning. ICML.
4. Van Hasselt, H., et al. (2016). Deep reinforcement learning with double q-learning. AAAI.

## Related Projects

- [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
- [FinRL](https://github.com/AI4Finance-Foundation/FinRL)

---

**Remember**: This is a research and educational project. Always exercise caution when dealing with financial markets and consult with qualified professionals.
# Reinforcement-Learning-for-Financial-Trading
