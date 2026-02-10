#!/usr/bin/env python3
"""Quick demo script for RL Financial Trading project."""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.envs.financial_trading_env import FinancialTradingEnv
from src.algorithms.agents import DQNAgent, PPOAgent
from src.utils.utils import set_seed, get_device
from src.utils.data_utils import generate_sample_data


def run_quick_demo():
    """Run a quick demonstration of the RL trading system."""
    print("🚀 RL Financial Trading - Quick Demo")
    print("=" * 50)
    
    # Set seed for reproducibility
    set_seed(42)
    device = get_device()
    print(f"Using device: {device}")
    
    # Generate sample data
    print("\n📊 Generating sample market data...")
    price_data = generate_sample_data(500)
    print(f"Generated {len(price_data)} periods of market data")
    
    # Create environment
    print("\n🏦 Creating trading environment...")
    env = FinancialTradingEnv(
        price_data=price_data,
        initial_balance=100000,
        transaction_cost=0.001,
        max_position=1.0,
        lookback_window=20
    )
    
    state_size = env.observation_space.shape[-1] * env.lookback_window
    
    # Test DQN Agent
    print("\n🤖 Testing DQN Agent...")
    dqn_agent = DQNAgent(
        state_size=state_size,
        action_size=3,
        learning_rate=0.001,
        epsilon=0.1
    )
    
    # Run a few episodes
    dqn_rewards = []
    for episode in range(5):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = dqn_agent.act(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(np.array([action - 1]))
            done = terminated or truncated
            
            dqn_agent.remember(state, action, reward, next_state, done)
            if len(dqn_agent.memory) >= dqn_agent.batch_size:
                dqn_agent.replay()
            
            total_reward += reward
            state = next_state
        
        dqn_rewards.append(total_reward)
        print(f"  Episode {episode + 1}: Reward = {total_reward:.4f}, Return = {info['portfolio_return']:.4f}")
    
    # Test PPO Agent
    print("\n🎯 Testing PPO Agent...")
    ppo_agent = PPOAgent(
        state_size=state_size,
        action_size=1,
        learning_rate=0.0003
    )
    
    # Run a few episodes
    ppo_rewards = []
    for episode in range(5):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action, log_prob, value = ppo_agent.act(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(np.array([action]))
            done = terminated or truncated
            
            ppo_agent.store_transition(state, action, reward, value, log_prob, done)
            
            total_reward += reward
            state = next_state
        
        # Update PPO agent
        next_value = 0.0
        ppo_agent.update(next_value)
        
        ppo_rewards.append(total_reward)
        print(f"  Episode {episode + 1}: Reward = {total_reward:.4f}, Return = {info['portfolio_return']:.4f}")
    
    # Results summary
    print("\n📈 Results Summary:")
    print("-" * 30)
    print(f"DQN Average Reward: {np.mean(dqn_rewards):.4f}")
    print(f"PPO Average Reward: {np.mean(ppo_rewards):.4f}")
    
    # Create a simple plot
    plt.figure(figsize=(10, 6))
    plt.plot(price_data['close'], label='Price', alpha=0.7)
    plt.title('Sample Market Data')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    os.makedirs('assets', exist_ok=True)
    plt.savefig('assets/sample_data.png', dpi=150, bbox_inches='tight')
    print(f"\n📊 Plot saved to assets/sample_data.png")
    
    print("\n✅ Demo completed successfully!")
    print("\nTo run the full interactive demo:")
    print("  streamlit run demo/streamlit_demo.py")
    print("\nTo train agents:")
    print("  python -m src.train.train --config configs/training_config.yaml --agent dqn")


if __name__ == "__main__":
    run_quick_demo()
