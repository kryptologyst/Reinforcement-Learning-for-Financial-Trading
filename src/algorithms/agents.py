"""Reinforcement Learning algorithms for financial trading."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import random

from ..models.networks import TradingQNetwork, TradingActorCritic, LSTMTradingNetwork
from ..utils.utils import get_device


class DQNAgent:
    """Deep Q-Network agent for financial trading."""
    
    def __init__(
        self,
        state_size: int,
        action_size: int = 3,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01,
        memory_size: int = 10000,
        batch_size: int = 32,
        target_update_freq: int = 100,
        device: Optional[torch.device] = None,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.memory_size = memory_size
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = device or get_device()
        
        # Networks
        self.q_network = TradingQNetwork(state_size, output_size=action_size).to(self.device)
        self.target_network = TradingQNetwork(state_size, output_size=action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Initialize target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Experience replay buffer
        self.memory = deque(maxlen=memory_size)
        
        # Training tracking
        self.step_count = 0
        
    def remember(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        # Flatten state for the network
        state_flat = state.flatten()
        state_tensor = torch.FloatTensor(state_flat).unsqueeze(0).to(self.device)
        q_values = self.q_network(state_tensor)
        return q_values.argmax().item()
    
    def replay(self) -> float:
        """Train the network on a batch of experiences."""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Flatten states for the network (remove time dimension)
        states_flat = states.view(states.size(0), -1)
        next_states_flat = next_states.view(next_states.size(0), -1)
        
        current_q_values = self.q_network(states_flat).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states_flat).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()


class DoubleDQNAgent(DQNAgent):
    """Double DQN agent for financial trading."""
    
    def replay(self) -> float:
        """Train the network using Double DQN."""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Flatten states for the network (remove time dimension)
        states_flat = states.view(states.size(0), -1)
        next_states_flat = next_states.view(next_states.size(0), -1)
        
        current_q_values = self.q_network(states_flat).gather(1, actions.unsqueeze(1))
        
        # Double DQN: use main network to select actions, target network to evaluate
        next_actions = self.q_network(next_states_flat).argmax(1)
        next_q_values = self.target_network(next_states_flat).gather(1, next_actions.unsqueeze(1)).squeeze()
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        return loss.item()


class PPOAgent:
    """Proximal Policy Optimization agent for financial trading."""
    
    def __init__(
        self,
        state_size: int,
        action_size: int = 1,  # Continuous action
        learning_rate: float = 0.0003,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        device: Optional[torch.device] = None,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device = device or get_device()
        
        # Network
        self.actor_critic = TradingActorCritic(state_size, action_dim=action_size).to(self.device)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)
        
        # Experience storage
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
        
    def act(self, state: np.ndarray, training: bool = True) -> Tuple[float, float, float]:
        """Select action using current policy."""
        # Flatten state for the network
        state_flat = state.flatten()
        state_tensor = torch.FloatTensor(state_flat).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, log_prob = self.actor_critic.get_action(state_tensor, deterministic=not training)
            _, value = self.actor_critic(state_tensor)
        
        return action.item(), log_prob.item(), value.item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: float,
        reward: float,
        value: float,
        log_prob: float,
        done: bool
    ) -> None:
        """Store transition for training."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def compute_gae(self, next_value: float) -> Tuple[List[float], List[float]]:
        """Compute Generalized Advantage Estimation."""
        advantages = []
        returns = []
        
        # Add next value to values
        values = self.values + [next_value]
        
        gae = 0
        for i in reversed(range(len(self.rewards))):
            delta = self.rewards[i] + self.gamma * values[i + 1] * (1 - self.dones[i]) - values[i]
            gae = delta + self.gamma * self.gae_lambda * (1 - self.dones[i]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[i])
        
        return advantages, returns
    
    def update(self, next_value: float) -> Dict[str, float]:
        """Update the policy using PPO."""
        if len(self.states) == 0:
            return {}
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(next_value)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.FloatTensor(self.actions).unsqueeze(1).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # Flatten states for the network
        states_flat = states.view(states.size(0), -1)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Get current policy outputs
        current_actions, current_log_probs = self.actor_critic.get_action(states_flat, deterministic=False)
        _, current_values = self.actor_critic(states_flat)
        
        # Compute ratios
        ratios = torch.exp(current_log_probs - old_log_probs)
        
        # Compute surrogate losses
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()
        
        # Value loss
        value_loss = nn.MSELoss()(current_values.squeeze(), returns)
        
        # Entropy loss
        entropy_loss = -current_log_probs.mean()
        
        # Total loss
        total_loss = actor_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
        
        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        # Clear storage
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()
        
        return {
            'actor_loss': actor_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'total_loss': total_loss.item(),
        }


class SACAgent:
    """Soft Actor-Critic agent for financial trading."""
    
    def __init__(
        self,
        state_size: int,
        action_size: int = 1,
        learning_rate: float = 0.0003,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        device: Optional[torch.device] = None,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.device = device or get_device()
        
        # Networks
        self.actor = TradingActorCritic(state_size, action_dim=action_size).to(self.device)
        self.critic1 = TradingActorCritic(state_size, action_dim=action_size).to(self.device)
        self.critic2 = TradingActorCritic(state_size, action_dim=action_size).to(self.device)
        
        # Target networks
        self.target_critic1 = TradingActorCritic(state_size, action_dim=action_size).to(self.device)
        self.target_critic2 = TradingActorCritic(state_size, action_dim=action_size).to(self.device)
        
        # Initialize target networks
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=learning_rate)
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=learning_rate)
        
        # Experience replay buffer
        self.memory = deque(maxlen=100000)
        self.batch_size = 256
        
    def remember(self, state: np.ndarray, action: float, reward: float, next_state: np.ndarray, done: bool) -> None:
        """Store experience in replay buffer."""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, training: bool = True) -> float:
        """Select action using current policy."""
        # Flatten state for the network
        state_flat = state.flatten()
        state_tensor = torch.FloatTensor(state_flat).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, _ = self.actor.get_action(state_tensor, deterministic=not training)
        
        return action.item()
    
    def update(self) -> Dict[str, float]:
        """Update the networks."""
        if len(self.memory) < self.batch_size:
            return {}
        
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.FloatTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Flatten states for the network
        states_flat = states.view(states.size(0), -1)
        next_states_flat = next_states.view(next_states.size(0), -1)
        
        # Update critics
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.get_action(next_states_flat, deterministic=False)
            target_q1 = self.target_critic1(next_states_flat)[1].squeeze()
            target_q2 = self.target_critic2(next_states_flat)[1].squeeze()
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
            target_q = rewards + self.gamma * target_q * ~dones
        
        current_q1 = self.critic1(states_flat)[1].squeeze()
        current_q2 = self.critic2(states_flat)[1].squeeze()
        
        critic1_loss = nn.MSELoss()(current_q1, target_q)
        critic2_loss = nn.MSELoss()(current_q2, target_q)
        
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Update actor
        new_actions, new_log_probs = self.actor.get_action(states_flat, deterministic=False)
        q1_new = self.critic1(states_flat)[1].squeeze()
        q2_new = self.critic2(states_flat)[1].squeeze()
        q_new = torch.min(q1_new, q2_new)
        
        actor_loss = (self.alpha * new_log_probs - q_new).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update target networks
        self._soft_update(self.target_critic1, self.critic1)
        self._soft_update(self.target_critic2, self.critic2)
        
        return {
            'critic1_loss': critic1_loss.item(),
            'critic2_loss': critic2_loss.item(),
            'actor_loss': actor_loss.item(),
        }
    
    def _soft_update(self, target: nn.Module, source: nn.Module) -> None:
        """Soft update target network."""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
