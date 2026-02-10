"""Training script for RL Financial Trading agents."""

import argparse
import os
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional
from tqdm import tqdm
import warnings

from src.envs.financial_trading_env import FinancialTradingEnv
from src.algorithms.agents import DQNAgent, DoubleDQNAgent, PPOAgent, SACAgent
from src.utils.utils import (
    set_seed, get_device, create_evaluation_report, 
    log_episode_metrics, save_checkpoint
)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_sample_data(n_periods: int = 1000) -> pd.DataFrame:
    """Generate sample financial data for training."""
    np.random.seed(42)
    
    # Generate price data with trend and volatility
    returns = np.random.normal(0.0005, 0.02, n_periods)  # Daily returns
    prices = 100 * np.exp(np.cumsum(returns))  # Price series
    
    # Generate OHLCV data
    data = []
    for i, price in enumerate(prices):
        # Generate realistic OHLC from close price
        volatility = np.random.uniform(0.01, 0.03)
        high = price * (1 + volatility)
        low = price * (1 - volatility)
        open_price = prices[i-1] if i > 0 else price
        
        # Generate volume
        volume = np.random.uniform(1000000, 5000000)
        
        data.append({
            'open': open_price,
            'high': high,
            'low': low,
            'close': price,
            'volume': volume
        })
    
    return pd.DataFrame(data)


def train_agent(
    agent: Any,
    env: FinancialTradingEnv,
    config: Dict[str, Any],
    agent_name: str
) -> Dict[str, Any]:
    """Train an RL agent."""
    print(f"Training {agent_name} agent...")
    
    # Training parameters
    n_episodes = config['training']['n_episodes']
    eval_freq = config['training']['eval_freq']
    save_freq = config['training']['save_freq']
    
    # Tracking
    episode_rewards = []
    episode_returns = []
    losses = []
    
    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('assets', exist_ok=True)
    
    best_reward = float('-inf')
    
    for episode in tqdm(range(n_episodes), desc=f"Training {agent_name}"):
        state, _ = env.reset()
        total_reward = 0
        episode_losses = []
        
        done = False
        while not done:
            # Select action
            if isinstance(agent, (DQNAgent, DoubleDQNAgent)):
                action = agent.act(state, training=True)
                # Convert discrete action to continuous for environment
                action_continuous = np.array([action - 1])  # -1, 0, 1 for sell, hold, buy
            else:
                action = agent.act(state, training=True)
                action_continuous = np.array([action])
            
            # Take step
            next_state, reward, terminated, truncated, info = env.step(action_continuous)
            done = terminated or truncated
            
            # Store experience and update agent
            if isinstance(agent, (DQNAgent, DoubleDQNAgent)):
                agent.remember(state, action, reward, next_state, done)
                loss = agent.replay()
                if loss > 0:
                    episode_losses.append(loss)
            elif isinstance(agent, PPOAgent):
                _, log_prob, value = agent.act(state, training=True)
                agent.store_transition(state, action, reward, value, log_prob, done)
            elif isinstance(agent, SACAgent):
                agent.remember(state, action, reward, next_state, done)
                loss_dict = agent.update()
                if loss_dict:
                    episode_losses.append(sum(loss_dict.values()))
            
            total_reward += reward
            state = next_state
        
        # Update PPO agent
        if isinstance(agent, PPOAgent):
            next_value = 0.0  # Terminal state
            loss_dict = agent.update(next_value)
            if loss_dict:
                episode_losses.append(sum(loss_dict.values()))
        
        # Track metrics
        episode_rewards.append(total_reward)
        episode_returns.append(info['portfolio_return'])
        if episode_losses:
            losses.append(np.mean(episode_losses))
        
        # Log progress
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_return = np.mean(episode_returns[-100:])
            print(f"Episode {episode}: Avg Reward = {avg_reward:.4f}, Avg Return = {avg_return:.4f}")
        
        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            save_checkpoint(
                agent.q_network if hasattr(agent, 'q_network') else agent.actor_critic,
                agent.optimizer if hasattr(agent, 'optimizer') else agent.actor_optimizer,
                episode,
                {'reward': total_reward, 'return': info['portfolio_return']},
                f'checkpoints/{agent_name}_best.pth'
            )
        
        # Save checkpoint
        if episode % save_freq == 0:
            save_checkpoint(
                agent.q_network if hasattr(agent, 'q_network') else agent.actor_critic,
                agent.optimizer if hasattr(agent, 'optimizer') else agent.actor_optimizer,
                episode,
                {'reward': total_reward, 'return': info['portfolio_return']},
                f'checkpoints/{agent_name}_episode_{episode}.pth'
            )
    
    return {
        'episode_rewards': episode_rewards,
        'episode_returns': episode_returns,
        'losses': losses,
        'best_reward': best_reward
    }


def evaluate_agent(
    agent: Any,
    env: FinancialTradingEnv,
    n_episodes: int = 10
) -> Dict[str, float]:
    """Evaluate an RL agent."""
    print(f"Evaluating agent over {n_episodes} episodes...")
    
    all_returns = []
    all_portfolio_values = []
    all_trades = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        done = False
        
        while not done:
            # Select action (no exploration)
            if isinstance(agent, (DQNAgent, DoubleDQNAgent)):
                action = agent.act(state, training=False)
                action_continuous = np.array([action - 1])
            else:
                action = agent.act(state, training=False)
                action_continuous = np.array([action])
            
            next_state, reward, terminated, truncated, info = env.step(action_continuous)
            done = terminated or truncated
            state = next_state
        
        all_returns.append(info['portfolio_return'])
        all_portfolio_values.extend(env.portfolio_history)
        all_trades.extend(env.trades)
    
    # Create evaluation report
    returns_array = np.array(all_returns)
    portfolio_values_array = np.array(all_portfolio_values)
    
    report = create_evaluation_report(
        returns_array,
        portfolio_values_array,
        all_trades,
        env.initial_balance
    )
    
    return report


def plot_training_results(results: Dict[str, Dict[str, Any]], save_path: str = 'assets/training_results.png') -> None:
    """Plot training results."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot episode rewards
    ax1 = axes[0, 0]
    for agent_name, result in results.items():
        ax1.plot(result['episode_rewards'], label=agent_name, alpha=0.7)
    ax1.set_title('Episode Rewards')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.legend()
    ax1.grid(True)
    
    # Plot episode returns
    ax2 = axes[0, 1]
    for agent_name, result in results.items():
        ax2.plot(result['episode_returns'], label=agent_name, alpha=0.7)
    ax2.set_title('Episode Returns')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Return')
    ax2.legend()
    ax2.grid(True)
    
    # Plot losses
    ax3 = axes[1, 0]
    for agent_name, result in results.items():
        if result['losses']:
            ax3.plot(result['losses'], label=agent_name, alpha=0.7)
    ax3.set_title('Training Losses')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Loss')
    ax3.legend()
    ax3.grid(True)
    
    # Plot moving averages
    ax4 = axes[1, 1]
    for agent_name, result in results.items():
        rewards = result['episode_rewards']
        moving_avg = pd.Series(rewards).rolling(window=100).mean()
        ax4.plot(moving_avg, label=f'{agent_name} (100-ep avg)', alpha=0.7)
    ax4.set_title('Moving Average Rewards')
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Reward')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train RL agents for financial trading')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--agent', type=str, default='all',
                       choices=['dqn', 'double_dqn', 'ppo', 'sac', 'all'],
                       help='Agent to train')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to financial data CSV file')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set seed
    set_seed(args.seed)
    
    # Generate or load data
    if args.data:
        price_data = pd.read_csv(args.data)
    else:
        print("No data file provided, generating sample data...")
        price_data = generate_sample_data(config['data']['n_periods'])
    
    # Create environment
    env = FinancialTradingEnv(
        price_data=price_data,
        initial_balance=config['env']['initial_balance'],
        transaction_cost=config['env']['transaction_cost'],
        max_position=config['env']['max_position'],
        lookback_window=config['env']['lookback_window'],
        seed=args.seed
    )
    
    # Get state and action sizes
    state_size = env.observation_space.shape[-1]  # Last dimension is feature size
    action_size = env.action_space.shape[0]
    
    # Train agents
    results = {}
    agents_to_train = ['dqn', 'double_dqn', 'ppo', 'sac'] if args.agent == 'all' else [args.agent]
    
    for agent_name in agents_to_train:
        print(f"\n{'='*50}")
        print(f"Training {agent_name.upper()} Agent")
        print(f"{'='*50}")
        
        # Create agent
        if agent_name == 'dqn':
            agent = DQNAgent(
                state_size=state_size,
                action_size=3,  # Discrete actions
                **config['agents']['dqn']
            )
        elif agent_name == 'double_dqn':
            agent = DoubleDQNAgent(
                state_size=state_size,
                action_size=3,  # Discrete actions
                **config['agents']['double_dqn']
            )
        elif agent_name == 'ppo':
            agent = PPOAgent(
                state_size=state_size,
                action_size=1,  # Continuous action
                **config['agents']['ppo']
            )
        elif agent_name == 'sac':
            agent = SACAgent(
                state_size=state_size,
                action_size=1,  # Continuous action
                **config['agents']['sac']
            )
        
        # Train agent
        result = train_agent(agent, env, config, agent_name)
        results[agent_name] = result
        
        # Evaluate agent
        print(f"\nEvaluating {agent_name} agent...")
        eval_report = evaluate_agent(agent, env, n_episodes=config['evaluation']['n_episodes'])
        
        print(f"\n{agent_name.upper()} Evaluation Results:")
        print("-" * 40)
        for metric, value in eval_report.items():
            print(f"{metric}: {value:.4f}")
        
        # Save evaluation results
        with open(f'assets/{agent_name}_evaluation.yaml', 'w') as f:
            yaml.dump(eval_report, f, default_flow_style=False)
    
    # Plot results
    plot_training_results(results)
    
    print("\nTraining completed!")
    print("Results saved to assets/ directory")


if __name__ == "__main__":
    main()
