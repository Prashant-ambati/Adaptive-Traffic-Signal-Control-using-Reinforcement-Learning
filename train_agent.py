#!/usr/bin/env python3
"""
Training script for traffic signal control agents.
Supports DQN, PPO, and A2C algorithms with comparative evaluation.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Dict, List, Tuple
import argparse

from traffic_env import TrafficIntersectionEnv
from agents.dqn_agent import DQNAgent, PPOAgent, A2CAgent


class TrafficTrainer:
    """Main trainer class for traffic signal control agents."""
    
    def __init__(self, config: Dict = None):
        self.config = config or self._get_default_config()
        
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('data', exist_ok=True)
        os.makedirs('logs', exist_ok=True)
        
        # Initialize environment
        self.env = TrafficIntersectionEnv(self.config['env'])
        
        # Training metrics
        self.training_history = {
            'episodes': [],
            'rewards': [],
            'waiting_times': [],
            'vehicles_passed': [],
            'losses': []
        }
    
    def _get_default_config(self) -> Dict:
        """Get default training configuration."""
        return {
            'env': {
                'max_steps': 3600,
                'yellow_time': 3,
                'min_green': 10,
                'max_green': 60,
                'lanes_per_direction': 2,
                'max_queue_length': 50
            },
            'training': {
                'episodes': 1000,
                'max_steps_per_episode': 3600,
                'save_frequency': 100,
                'evaluation_frequency': 50,
                'evaluation_episodes': 10
            },
            'agents': {
                'dqn': {
                    'learning_rate': 0.001,
                    'gamma': 0.95,
                    'epsilon': 1.0,
                    'epsilon_min': 0.01,
                    'epsilon_decay': 0.995,
                    'batch_size': 32,
                    'memory_size': 10000,
                    'target_update_freq': 100
                },
                'ppo': {
                    'learning_rate': 0.0003,
                    'gamma': 0.99,
                    'clip_ratio': 0.2,
                    'epochs': 10,
                    'batch_size': 64
                },
                'a2c': {
                    'learning_rate': 0.001,
                    'gamma': 0.99,
                    'value_loss_coef': 0.5,
                    'entropy_coef': 0.01
                }
            }
        }
    
    def train_dqn(self) -> Dict:
        """Train DQN agent."""
        print("Training DQN Agent...")
        
        agent = DQNAgent(
            state_size=self.env.observation_space.shape[0],
            action_size=self.env.action_space.n,
            config=self.config['agents']['dqn']
        )
        
        episode_rewards = []
        episode_losses = []
        
        for episode in range(self.config['training']['episodes']):
            state = self.env.reset()
            total_reward = 0
            total_loss = 0
            loss_count = 0
            
            for step in range(self.config['training']['max_steps_per_episode']):
                # Choose action
                action = agent.act(state, training=True)
                
                # Take step
                next_state, reward, done, info = self.env.step(action)
                
                # Store experience
                agent.remember(state, action, reward, next_state, done)
                
                # Train agent
                if len(agent.memory) > agent.config['batch_size']:
                    loss = agent.replay()
                    total_loss += loss
                    loss_count += 1
                
                state = next_state
                total_reward += reward
                
                if done:
                    break
            
            episode_rewards.append(total_reward)
            avg_loss = total_loss / max(loss_count, 1)
            episode_losses.append(avg_loss)
            
            # Logging
            if episode % 50 == 0:
                avg_reward = np.mean(episode_rewards[-50:])
                print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, "
                      f"Epsilon: {agent.epsilon:.3f}, Loss: {avg_loss:.4f}")
            
            # Save model periodically
            if episode % self.config['training']['save_frequency'] == 0:
                agent.save(f"models/dqn_episode_{episode}.h5")
        
        # Save final model
        agent.save("models/dqn_final.h5")
        
        return {
            'agent_type': 'DQN',
            'rewards': episode_rewards,
            'losses': episode_losses,
            'final_epsilon': agent.epsilon
        }
    
    def train_ppo(self) -> Dict:
        """Train PPO agent."""
        print("Training PPO Agent...")
        
        agent = PPOAgent(
            state_size=self.env.observation_space.shape[0],
            action_size=self.env.action_space.n,
            config=self.config['agents']['ppo']
        )
        
        episode_rewards = []
        
        for episode in range(self.config['training']['episodes']):
            state = self.env.reset()
            total_reward = 0
            
            for step in range(self.config['training']['max_steps_per_episode']):
                # Choose action
                action, log_prob, value = agent.act(state, training=True)
                
                # Take step
                next_state, reward, done, info = self.env.step(action)
                
                # Store experience
                agent.remember(state, action, reward, log_prob, value)
                
                state = next_state
                total_reward += reward
                
                if done:
                    break
            
            # Update agent after each episode
            agent.update()
            
            episode_rewards.append(total_reward)
            
            # Logging
            if episode % 50 == 0:
                avg_reward = np.mean(episode_rewards[-50:])
                print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}")
            
            # Save model periodically
            if episode % self.config['training']['save_frequency'] == 0:
                agent.save(f"models/ppo_episode_{episode}")
        
        # Save final model
        agent.save("models/ppo_final")
        
        return {
            'agent_type': 'PPO',
            'rewards': episode_rewards,
            'losses': []
        }
    
    def train_a2c(self) -> Dict:
        """Train A2C agent."""
        print("Training A2C Agent...")
        
        agent = A2CAgent(
            state_size=self.env.observation_space.shape[0],
            action_size=self.env.action_space.n,
            config=self.config['agents']['a2c']
        )
        
        episode_rewards = []
        episode_losses = []
        
        for episode in range(self.config['training']['episodes']):
            state = self.env.reset()
            total_reward = 0
            total_loss = 0
            
            for step in range(self.config['training']['max_steps_per_episode']):
                # Choose action
                action, value = agent.act(state)
                
                # Take step
                next_state, reward, done, info = self.env.step(action)
                
                # Train agent
                loss = agent.train_step(state, action, reward, next_state, done)
                total_loss += loss
                
                state = next_state
                total_reward += reward
                
                if done:
                    break
            
            episode_rewards.append(total_reward)
            episode_losses.append(total_loss / self.config['training']['max_steps_per_episode'])
            
            # Logging
            if episode % 50 == 0:
                avg_reward = np.mean(episode_rewards[-50:])
                avg_loss = np.mean(episode_losses[-50:])
                print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, Loss: {avg_loss:.4f}")
            
            # Save model periodically
            if episode % self.config['training']['save_frequency'] == 0:
                agent.save(f"models/a2c_episode_{episode}.h5")
        
        # Save final model
        agent.save("models/a2c_final.h5")
        
        return {
            'agent_type': 'A2C',
            'rewards': episode_rewards,
            'losses': episode_losses
        }
    
    def evaluate_agent(self, agent, agent_type: str, episodes: int = 10) -> Dict:
        """Evaluate trained agent performance."""
        print(f"Evaluating {agent_type} agent...")
        
        total_rewards = []
        total_waiting_times = []
        total_vehicles_passed = []
        
        for episode in range(episodes):
            state = self.env.reset()
            episode_reward = 0
            
            for step in range(self.config['training']['max_steps_per_episode']):
                if agent_type == 'DQN':
                    action = agent.act(state, training=False)
                elif agent_type == 'PPO':
                    action, _, _ = agent.act(state, training=False)
                elif agent_type == 'A2C':
                    action, _ = agent.act(state)
                else:
                    action = self.env.action_space.sample()  # Random baseline
                
                next_state, reward, done, info = self.env.step(action)
                episode_reward += reward
                state = next_state
                
                if done:
                    total_rewards.append(episode_reward)
                    total_waiting_times.append(info['total_waiting_time'])
                    total_vehicles_passed.append(info['vehicles_passed'])
                    break
        
        return {
            'agent_type': agent_type,
            'avg_reward': np.mean(total_rewards),
            'avg_waiting_time': np.mean(total_waiting_times),
            'avg_vehicles_passed': np.mean(total_vehicles_passed),
            'std_reward': np.std(total_rewards)
        }
    
    def compare_agents(self) -> Dict:
        """Compare performance of all trained agents."""
        print("Comparing agent performances...")
        
        results = {}
        
        # Evaluate random baseline
        results['Random'] = self.evaluate_agent(None, 'Random', episodes=20)
        
        # Load and evaluate trained agents
        try:
            # DQN
            from agents.dqn_agent import DQNAgent
            dqn_agent = DQNAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n
            )
            dqn_agent.load("models/dqn_final.h5")
            results['DQN'] = self.evaluate_agent(dqn_agent, 'DQN', episodes=20)
        except:
            print("Could not load DQN model")
        
        try:
            # PPO
            from agents.dqn_agent import PPOAgent
            ppo_agent = PPOAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n
            )
            ppo_agent.load("models/ppo_final")
            results['PPO'] = self.evaluate_agent(ppo_agent, 'PPO', episodes=20)
        except:
            print("Could not load PPO model")
        
        try:
            # A2C
            from agents.dqn_agent import A2CAgent
            a2c_agent = A2CAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n
            )
            a2c_agent.load("models/a2c_final.h5")
            results['A2C'] = self.evaluate_agent(a2c_agent, 'A2C', episodes=20)
        except:
            print("Could not load A2C model")
        
        return results
    
    def plot_training_results(self, results: List[Dict]):
        """Plot training results for comparison."""
        plt.figure(figsize=(15, 10))
        
        # Plot rewards
        plt.subplot(2, 2, 1)
        for result in results:
            if result['rewards']:
                episodes = range(len(result['rewards']))
                # Smooth the curve
                window_size = 50
                smoothed_rewards = []
                for i in range(len(result['rewards'])):
                    start_idx = max(0, i - window_size + 1)
                    smoothed_rewards.append(np.mean(result['rewards'][start_idx:i+1]))
                
                plt.plot(episodes, smoothed_rewards, label=result['agent_type'])
        
        plt.title('Training Rewards (Smoothed)')
        plt.xlabel('Episode')
        plt.ylabel('Average Reward')
        plt.legend()
        plt.grid(True)
        
        # Plot losses
        plt.subplot(2, 2, 2)
        for result in results:
            if result['losses']:
                episodes = range(len(result['losses']))
                plt.plot(episodes, result['losses'], label=result['agent_type'])
        
        plt.title('Training Losses')
        plt.xlabel('Episode')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('data/training_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_results(self, results: List[Dict], comparison: Dict):
        """Save training and evaluation results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save training results
        training_data = {
            'timestamp': timestamp,
            'config': self.config,
            'training_results': results,
            'comparison_results': comparison
        }
        
        with open(f'data/training_results_{timestamp}.json', 'w') as f:
            json.dump(training_data, f, indent=2, default=str)
        
        # Save comparison summary
        print("\n" + "="*60)
        print("PERFORMANCE COMPARISON")
        print("="*60)
        
        for agent_type, metrics in comparison.items():
            print(f"\n{agent_type}:")
            print(f"  Average Reward: {metrics['avg_reward']:.2f} ± {metrics['std_reward']:.2f}")
            print(f"  Average Waiting Time: {metrics['avg_waiting_time']:.2f}")
            print(f"  Average Vehicles Passed: {metrics['avg_vehicles_passed']:.2f}")
        
        # Calculate improvement over random baseline
        if 'Random' in comparison and 'DQN' in comparison:
            random_waiting = comparison['Random']['avg_waiting_time']
            dqn_waiting = comparison['DQN']['avg_waiting_time']
            improvement = ((random_waiting - dqn_waiting) / random_waiting) * 100
            print(f"\nDQN Improvement over Random: {improvement:.1f}% reduction in waiting time")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train traffic signal control agents')
    parser.add_argument('--agent', type=str, choices=['dqn', 'ppo', 'a2c', 'all'], 
                       default='all', help='Agent type to train')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of training episodes')
    parser.add_argument('--evaluate', action='store_true', help='Only evaluate existing models')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = TrafficTrainer()
    
    if args.episodes != 1000:
        trainer.config['training']['episodes'] = args.episodes
    
    if args.evaluate:
        # Only evaluate existing models
        comparison = trainer.compare_agents()
        trainer.save_results([], comparison)
        return
    
    # Train agents
    results = []
    
    if args.agent in ['dqn', 'all']:
        dqn_results = trainer.train_dqn()
        results.append(dqn_results)
    
    if args.agent in ['ppo', 'all']:
        ppo_results = trainer.train_ppo()
        results.append(ppo_results)
    
    if args.agent in ['a2c', 'all']:
        a2c_results = trainer.train_a2c()
        results.append(a2c_results)
    
    # Evaluate and compare
    comparison = trainer.compare_agents()
    
    # Plot and save results
    if results:
        trainer.plot_training_results(results)
    
    trainer.save_results(results, comparison)
    
    print("\nTraining completed! Check the 'models' and 'data' directories for results.")


if __name__ == "__main__":
    main()