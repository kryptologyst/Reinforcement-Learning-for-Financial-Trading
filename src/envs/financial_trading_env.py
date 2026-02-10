"""Financial Trading Environment for Reinforcement Learning.

This module implements a realistic financial trading environment with proper
market dynamics, transaction costs, and risk constraints.
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from gymnasium import spaces
import warnings


class FinancialTradingEnv(gym.Env):
    """Financial trading environment with realistic market dynamics.
    
    This environment simulates trading in financial markets with proper
    transaction costs, position limits, and risk constraints.
    
    Args:
        price_data: Historical price data as pandas DataFrame with columns
            ['open', 'high', 'low', 'close', 'volume']
        initial_balance: Starting cash balance
        transaction_cost: Transaction cost as percentage of trade value
        max_position: Maximum position size as percentage of portfolio
        lookback_window: Number of historical periods to include in state
        seed: Random seed for reproducibility
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        price_data: pd.DataFrame,
        initial_balance: float = 100000.0,
        transaction_cost: float = 0.001,  # 0.1% transaction cost
        max_position: float = 1.0,  # 100% of portfolio
        lookback_window: int = 20,
        seed: Optional[int] = None,
    ):
        super().__init__()
        
        self.price_data = price_data.copy()
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        self.lookback_window = lookback_window
        
        # Validate price data
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in self.price_data.columns for col in required_columns):
            raise ValueError(f"Price data must contain columns: {required_columns}")
        
        # Calculate technical indicators
        self._add_technical_indicators()
        
        # Define action and observation spaces
        # Actions: [hold, buy, sell] with continuous position sizing
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        
        # Observation space: price features + portfolio state
        n_features = len(self.price_data.columns)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(lookback_window, n_features + 3),  # +3 for portfolio state
            dtype=np.float32
        )
        
        # Initialize state
        self.reset(seed=seed)
    
    def _add_technical_indicators(self) -> None:
        """Add technical indicators to price data."""
        df = self.price_data
        
        # Simple Moving Averages
        df['sma_5'] = df['close'].rolling(window=5).mean()
        df['sma_20'] = df['close'].rolling(window=20).mean()
        
        # Exponential Moving Averages
        df['ema_12'] = df['close'].ewm(span=12).mean()
        df['ema_26'] = df['close'].ewm(span=26).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        
        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Price change indicators
        df['price_change'] = df['close'].pct_change()
        df['volatility'] = df['price_change'].rolling(window=20).std()
        
        # Fill NaN values
        df.bfill(inplace=True)
        df.ffill(inplace=True)
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.current_step = self.lookback_window
        self.balance = self.initial_balance
        self.position = 0.0  # Number of shares
        self.portfolio_value = self.initial_balance
        
        # Track performance metrics
        self.trades = []
        self.portfolio_history = []
        self.returns_history = []
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        if self.current_step >= len(self.price_data) - 1:
            return self._get_observation(), 0.0, True, False, self._get_info()
        
        # Get current market data
        current_price = self.price_data.iloc[self.current_step]['close']
        next_price = self.price_data.iloc[self.current_step + 1]['close']
        
        # Execute action (continuous position sizing)
        action_value = float(action[0])
        self._execute_trade(action_value, current_price)
        
        # Update portfolio value
        self.portfolio_value = self.balance + self.position * next_price
        
        # Calculate reward
        reward = self._calculate_reward(current_price, next_price)
        
        # Update step
        self.current_step += 1
        
        # Check if episode is done
        terminated = self.current_step >= len(self.price_data) - 1
        truncated = False
        
        # Update history
        self.portfolio_history.append(self.portfolio_value)
        if len(self.portfolio_history) > 1:
            ret = (self.portfolio_value - self.portfolio_history[-2]) / self.portfolio_history[-2]
            self.returns_history.append(ret)
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _execute_trade(self, action_value: float, current_price: float) -> None:
        """Execute trade based on action value."""
        if abs(action_value) < 0.01:  # Hold if action is too small
            return
        
        # Calculate target position as percentage of portfolio
        target_position_pct = action_value * self.max_position
        current_portfolio_value = self.balance + self.position * current_price
        target_position_value = target_position_pct * current_portfolio_value
        
        # Calculate required trade
        current_position_value = self.position * current_price
        trade_value = target_position_value - current_position_value
        
        if abs(trade_value) < current_portfolio_value * 0.001:  # Minimum trade size
            return
        
        # Execute trade with transaction costs
        if trade_value > 0:  # Buy
            shares_to_buy = trade_value / current_price
            cost = trade_value * (1 + self.transaction_cost)
            
            if cost <= self.balance:
                self.balance -= cost
                self.position += shares_to_buy
                self.trades.append({
                    'step': self.current_step,
                    'action': 'buy',
                    'shares': shares_to_buy,
                    'price': current_price,
                    'cost': cost
                })
        
        elif trade_value < 0:  # Sell
            shares_to_sell = abs(trade_value) / current_price
            
            if shares_to_sell <= self.position:
                proceeds = trade_value * (1 - self.transaction_cost)
                self.balance += abs(proceeds)
                self.position -= shares_to_sell
                self.trades.append({
                    'step': self.current_step,
                    'action': 'sell',
                    'shares': shares_to_sell,
                    'price': current_price,
                    'proceeds': abs(proceeds)
                })
    
    def _calculate_reward(self, current_price: float, next_price: float) -> float:
        """Calculate reward based on portfolio performance."""
        # Portfolio return
        portfolio_return = (self.portfolio_value - self.initial_balance) / self.initial_balance
        
        # Risk-adjusted reward (Sharpe-like)
        if len(self.returns_history) > 1:
            returns_std = np.std(self.returns_history[-20:])  # Rolling 20-period std
            if returns_std > 0:
                risk_adjusted_return = portfolio_return / returns_std
            else:
                risk_adjusted_return = portfolio_return
        else:
            risk_adjusted_return = portfolio_return
        
        # Penalty for excessive trading
        trading_penalty = len(self.trades) * 0.001
        
        # Combined reward
        reward = risk_adjusted_return - trading_penalty
        
        return float(reward)
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        if self.current_step < self.lookback_window:
            # Pad with initial values if not enough history
            start_idx = 0
            pad_length = self.lookback_window - self.current_step
        else:
            start_idx = self.current_step - self.lookback_window
            pad_length = 0
        
        # Get price features
        price_features = self.price_data.iloc[start_idx:self.current_step + 1].values
        
        # Add portfolio state features
        portfolio_features = np.array([
            self.balance / self.initial_balance,  # Normalized balance
            self.position * self.price_data.iloc[self.current_step]['close'] / self.initial_balance,  # Normalized position value
            self.portfolio_value / self.initial_balance  # Normalized portfolio value
        ])
        
        # Combine features
        if pad_length > 0:
            # Pad price features
            padded_price_features = np.zeros((self.lookback_window, price_features.shape[1]))
            padded_price_features[pad_length:] = price_features
            price_features = padded_price_features
        
        # Ensure price_features has the correct shape
        if price_features.shape[0] != self.lookback_window:
            # This shouldn't happen, but let's handle it gracefully
            if price_features.shape[0] < self.lookback_window:
                # Pad with zeros
                padded_features = np.zeros((self.lookback_window, price_features.shape[1]))
                padded_features[-price_features.shape[0]:] = price_features
                price_features = padded_features
            else:
                # Truncate
                price_features = price_features[-self.lookback_window:]
        
        # Repeat portfolio features for each timestep
        portfolio_features_repeated = np.tile(portfolio_features, (self.lookback_window, 1))
        
        # Combine all features
        observation = np.concatenate([price_features, portfolio_features_repeated], axis=1)
        
        return observation.astype(np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about the environment state."""
        current_price = self.price_data.iloc[self.current_step]['close']
        
        info = {
            'balance': self.balance,
            'position': self.position,
            'portfolio_value': self.portfolio_value,
            'current_price': current_price,
            'total_trades': len(self.trades),
            'portfolio_return': (self.portfolio_value - self.initial_balance) / self.initial_balance,
        }
        
        if len(self.returns_history) > 1:
            info.update({
                'volatility': np.std(self.returns_history[-20:]),
                'sharpe_ratio': np.mean(self.returns_history[-20:]) / np.std(self.returns_history[-20:]) if np.std(self.returns_history[-20:]) > 0 else 0,
                'max_drawdown': self._calculate_max_drawdown(),
            })
        
        return info
    
    def _calculate_max_drawdown(self) -> float:
        """Calculate maximum drawdown."""
        if len(self.portfolio_history) < 2:
            return 0.0
        
        peak = self.portfolio_history[0]
        max_dd = 0.0
        
        for value in self.portfolio_history:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak
            max_dd = max(max_dd, drawdown)
        
        return max_dd
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the environment."""
        if mode == "human":
            print(f"Step: {self.current_step}")
            print(f"Balance: ${self.balance:.2f}")
            print(f"Position: {self.position:.2f} shares")
            print(f"Portfolio Value: ${self.portfolio_value:.2f}")
            print(f"Total Trades: {len(self.trades)}")
            print("-" * 40)
        
        elif mode == "rgb_array":
            # Return a simple visualization as numpy array
            # This is a placeholder - in practice, you'd create a proper plot
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        return None
    
    def close(self) -> None:
        """Clean up resources."""
        pass
