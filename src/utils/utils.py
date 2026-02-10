"""Utility functions for the RL Financial Trading project."""

import random
import numpy as np
import torch
import gymnasium as gym
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA, MPS, or CPU).
    
    Returns:
        torch.device: The best available device
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """Calculate Sharpe ratio from returns.
    
    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate (default: 0.0)
        
    Returns:
        float: Sharpe ratio
    """
    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    return np.mean(excess_returns) / np.std(returns)


def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
    """Calculate maximum drawdown from portfolio values.
    
    Args:
        portfolio_values: Array of portfolio values over time
        
    Returns:
        float: Maximum drawdown as a percentage
    """
    if len(portfolio_values) < 2:
        return 0.0
    
    peak = portfolio_values[0]
    max_dd = 0.0
    
    for value in portfolio_values:
        if value > peak:
            peak = value
        drawdown = (peak - value) / peak
        max_dd = max(max_dd, drawdown)
    
    return max_dd


def calculate_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.0) -> float:
    """Calculate Sortino ratio from returns.
    
    Args:
        returns: Array of returns
        risk_free_rate: Risk-free rate (default: 0.0)
        
    Returns:
        float: Sortino ratio
    """
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    downside_returns = returns[returns < 0]
    
    if len(downside_returns) == 0:
        return np.mean(excess_returns) if np.mean(excess_returns) > 0 else 0.0
    
    downside_deviation = np.std(downside_returns)
    if downside_deviation == 0:
        return np.mean(excess_returns) if np.mean(excess_returns) > 0 else 0.0
    
    return np.mean(excess_returns) / downside_deviation


def calculate_calmar_ratio(returns: np.ndarray, portfolio_values: np.ndarray) -> float:
    """Calculate Calmar ratio from returns and portfolio values.
    
    Args:
        returns: Array of returns
        portfolio_values: Array of portfolio values over time
        
    Returns:
        float: Calmar ratio
    """
    if len(returns) == 0:
        return 0.0
    
    annual_return = np.mean(returns) * 252  # Assuming daily returns
    max_dd = calculate_max_drawdown(portfolio_values)
    
    if max_dd == 0:
        return annual_return if annual_return > 0 else 0.0
    
    return annual_return / max_dd


def calculate_var(returns: np.ndarray, confidence_level: float = 0.05) -> float:
    """Calculate Value at Risk (VaR).
    
    Args:
        returns: Array of returns
        confidence_level: Confidence level (default: 0.05 for 95% VaR)
        
    Returns:
        float: Value at Risk
    """
    if len(returns) == 0:
        return 0.0
    
    return np.percentile(returns, confidence_level * 100)


def calculate_cvar(returns: np.ndarray, confidence_level: float = 0.05) -> float:
    """Calculate Conditional Value at Risk (CVaR).
    
    Args:
        returns: Array of returns
        confidence_level: Confidence level (default: 0.05 for 95% CVaR)
        
    Returns:
        float: Conditional Value at Risk
    """
    if len(returns) == 0:
        return 0.0
    
    var = calculate_var(returns, confidence_level)
    return np.mean(returns[returns <= var])


def normalize_observations(observations: np.ndarray, running_stats: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Normalize observations using running statistics.
    
    Args:
        observations: Array of observations
        running_stats: Optional running statistics dictionary
        
    Returns:
        Tuple of normalized observations and updated running statistics
    """
    if running_stats is None:
        running_stats = {
            'mean': np.zeros(observations.shape[-1]),
            'var': np.ones(observations.shape[-1]),
            'count': 0
        }
    
    # Update running statistics
    batch_mean = np.mean(observations, axis=0)
    batch_var = np.var(observations, axis=0)
    batch_count = observations.shape[0]
    
    # Update running mean and variance
    delta = batch_mean - running_stats['mean']
    total_count = running_stats['count'] + batch_count
    
    running_stats['mean'] += delta * batch_count / total_count
    running_stats['var'] = (
        (running_stats['count'] * running_stats['var'] + 
         batch_count * batch_var + 
         running_stats['count'] * batch_count * delta**2 / total_count) / total_count
    )
    running_stats['count'] = total_count
    
    # Normalize observations
    normalized_obs = (observations - running_stats['mean']) / np.sqrt(running_stats['var'] + 1e-8)
    
    return normalized_obs, running_stats


def create_evaluation_report(
    returns: np.ndarray,
    portfolio_values: np.ndarray,
    trades: List[Dict[str, Any]],
    initial_balance: float
) -> Dict[str, float]:
    """Create comprehensive evaluation report.
    
    Args:
        returns: Array of returns
        portfolio_values: Array of portfolio values over time
        trades: List of trade dictionaries
        initial_balance: Initial balance
        
    Returns:
        Dictionary containing evaluation metrics
    """
    if len(returns) == 0:
        return {
            'total_return': 0.0,
            'annualized_return': 0.0,
            'volatility': 0.0,
            'sharpe_ratio': 0.0,
            'sortino_ratio': 0.0,
            'calmar_ratio': 0.0,
            'max_drawdown': 0.0,
            'var_95': 0.0,
            'cvar_95': 0.0,
            'total_trades': 0,
            'win_rate': 0.0,
            'avg_trade_return': 0.0,
        }
    
    # Basic metrics
    total_return = (portfolio_values[-1] - initial_balance) / initial_balance
    annualized_return = np.mean(returns) * 252  # Assuming daily returns
    volatility = np.std(returns) * np.sqrt(252)  # Annualized volatility
    
    # Risk metrics
    sharpe_ratio = calculate_sharpe_ratio(returns)
    sortino_ratio = calculate_sortino_ratio(returns)
    calmar_ratio = calculate_calmar_ratio(returns, portfolio_values)
    max_drawdown = calculate_max_drawdown(portfolio_values)
    var_95 = calculate_var(returns, 0.05)
    cvar_95 = calculate_cvar(returns, 0.05)
    
    # Trading metrics
    total_trades = len(trades)
    
    # Calculate win rate and average trade return
    if total_trades > 0:
        trade_returns = []
        for i, trade in enumerate(trades):
            if i < len(trades) - 1:
                next_trade = trades[i + 1]
                if trade['action'] == 'buy' and next_trade['action'] == 'sell':
                    trade_return = (next_trade['price'] - trade['price']) / trade['price']
                    trade_returns.append(trade_return)
        
        if trade_returns:
            win_rate = len([r for r in trade_returns if r > 0]) / len(trade_returns)
            avg_trade_return = np.mean(trade_returns)
        else:
            win_rate = 0.0
            avg_trade_return = 0.0
    else:
        win_rate = 0.0
        avg_trade_return = 0.0
    
    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'sortino_ratio': sortino_ratio,
        'calmar_ratio': calmar_ratio,
        'max_drawdown': max_drawdown,
        'var_95': var_95,
        'cvar_95': cvar_95,
        'total_trades': total_trades,
        'win_rate': win_rate,
        'avg_trade_return': avg_trade_return,
    }


def log_episode_metrics(
    episode: int,
    total_reward: float,
    portfolio_value: float,
    initial_balance: float,
    trades: List[Dict[str, Any]],
    logger: Optional[Any] = None
) -> None:
    """Log episode metrics.
    
    Args:
        episode: Episode number
        total_reward: Total reward for the episode
        portfolio_value: Final portfolio value
        initial_balance: Initial balance
        trades: List of trades
        logger: Optional logger object
    """
    episode_return = (portfolio_value - initial_balance) / initial_balance
    
    metrics = {
        'episode': episode,
        'total_reward': total_reward,
        'portfolio_value': portfolio_value,
        'episode_return': episode_return,
        'total_trades': len(trades),
    }
    
    if logger:
        logger.log(metrics)
    else:
        print(f"Episode {episode}: Reward={total_reward:.4f}, "
              f"Return={episode_return:.4f}, Trades={len(trades)}")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    episode: int,
    metrics: Dict[str, float],
    filepath: str
) -> None:
    """Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        episode: Current episode number
        metrics: Dictionary of metrics
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'episode': episode,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    
    torch.save(checkpoint, filepath)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    filepath: str
) -> Tuple[int, Dict[str, float]]:
    """Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        filepath: Path to checkpoint file
        
    Returns:
        Tuple of episode number and metrics dictionary
    """
    checkpoint = torch.load(filepath, map_location=get_device())
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['episode'], checkpoint['metrics']
