"""Simple test script to verify the RL Financial Trading implementation."""

import numpy as np
import pandas as pd
import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.envs.financial_trading_env import FinancialTradingEnv
from src.algorithms.agents import DQNAgent
from src.utils.utils import set_seed, get_device
from src.utils.data_utils import generate_sample_data


def test_environment():
    """Test the financial trading environment."""
    print("Testing Financial Trading Environment...")
    
    # Generate sample data
    price_data = generate_sample_data(100)
    
    # Create environment
    env = FinancialTradingEnv(price_data, initial_balance=10000)
    
    # Test reset
    state, info = env.reset()
    print(f"Initial state shape: {state.shape}")
    print(f"Initial info: {info}")
    
    # Test step
    action = np.array([0.5])  # Buy signal
    next_state, reward, terminated, truncated, info = env.step(action)
    print(f"After step - Reward: {reward:.4f}, Done: {terminated or truncated}")
    print(f"Portfolio value: ${info['portfolio_value']:.2f}")
    
    print("✓ Environment test passed!\n")


def test_agent():
    """Test the DQN agent."""
    print("Testing DQN Agent...")
    
    # Generate sample data
    price_data = generate_sample_data(100)
    
    # Create environment
    env = FinancialTradingEnv(price_data, initial_balance=10000)
    state_size = env.observation_space.shape[-1]
    
    # Create agent
    agent = DQNAgent(
        state_size=state_size * env.lookback_window,  # Flattened state size
        action_size=3,
        learning_rate=0.001,
        epsilon=0.1  # Low epsilon for testing
    )
    
    # Test action selection
    state, _ = env.reset()
    action = agent.act(state, training=True)
    print(f"Selected action: {action}")
    
    # Test experience storage
    next_state, reward, terminated, truncated, info = env.step(np.array([action - 1]))
    agent.remember(state, action, reward, next_state, terminated or truncated)
    
    # Test replay (if enough experiences)
    if len(agent.memory) >= agent.batch_size:
        loss = agent.replay()
        print(f"Training loss: {loss:.4f}")
    
    print("✓ Agent test passed!\n")


def test_training_loop():
    """Test a simple training loop."""
    print("Testing Training Loop...")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Generate sample data
    price_data = generate_sample_data(200)
    
    # Create environment
    env = FinancialTradingEnv(price_data, initial_balance=10000)
    state_size = env.observation_space.shape[-1]
    
    # Create agent
    agent = DQNAgent(
        state_size=state_size * env.lookback_window,  # Flattened state size
        action_size=3,
        learning_rate=0.001,
        epsilon=0.1
    )
    
    # Simple training loop
    total_rewards = []
    for episode in range(10):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.act(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(np.array([action - 1]))
            done = terminated or truncated
            
            agent.remember(state, action, reward, next_state, done)
            if len(agent.memory) >= agent.batch_size:
                agent.replay()
            
            total_reward += reward
            state = next_state
        
        total_rewards.append(total_reward)
        print(f"Episode {episode + 1}: Reward = {total_reward:.4f}, Return = {info['portfolio_return']:.4f}")
    
    avg_reward = np.mean(total_rewards)
    print(f"Average reward over 10 episodes: {avg_reward:.4f}")
    print("✓ Training loop test passed!\n")


def test_device_detection():
    """Test device detection."""
    print("Testing Device Detection...")
    device = get_device()
    print(f"Detected device: {device}")
    print("✓ Device detection test passed!\n")


def main():
    """Run all tests."""
    print("=" * 50)
    print("RL Financial Trading - Test Suite")
    print("=" * 50)
    
    try:
        test_device_detection()
        test_environment()
        test_agent()
        test_training_loop()
        
        print("=" * 50)
        print("🎉 All tests passed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
