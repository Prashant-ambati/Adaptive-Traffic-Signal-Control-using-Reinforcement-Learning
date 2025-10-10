#!/usr/bin/env python3
"""
Quick demo script to showcase the traffic signal control system.
Trains a simple model and runs the dashboard for demonstration.
"""

import os
import sys
import time
import subprocess
import threading
from pathlib import Path

def print_banner():
    """Print welcome banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║        🚦 Traffic Signal Control System Demo 🚦              ║
    ║                                                              ║
    ║     Adaptive Traffic Management using Reinforcement Learning ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_dependencies():
    """Check if required dependencies are installed."""
    print("📋 Checking dependencies...")
    
    try:
        import tensorflow
        import gym
        import numpy
        import flask
        import matplotlib
        print("✅ All dependencies are installed!")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def quick_train():
    """Run a quick training session for demo purposes."""
    print("\n🎯 Starting quick training session (100 episodes)...")
    print("This will create a basic model for the demo.")
    
    try:
        # Import here to avoid issues if dependencies aren't installed
        from traffic_env import TrafficIntersectionEnv
        from agents.dqn_agent import DQNAgent
        
        # Create environment
        env = TrafficIntersectionEnv()
        
        # Create agent
        agent = DQNAgent(
            state_size=env.observation_space.shape[0],
            action_size=env.action_space.n,
            config={
                'learning_rate': 0.001,
                'epsilon_decay': 0.99,  # Faster decay for demo
                'batch_size': 16,       # Smaller batch for speed
                'memory_size': 1000     # Smaller memory for speed
            }
        )
        
        print("Training agent for 100 episodes...")
        
        for episode in range(100):
            state = env.reset()
            total_reward = 0
            
            for step in range(500):  # Shorter episodes for demo
                action = agent.act(state, training=True)
                next_state, reward, done, info = env.step(action)
                
                agent.remember(state, action, reward, next_state, done)
                
                if len(agent.memory) > agent.config['batch_size']:
                    agent.replay()
                
                state = next_state
                total_reward += reward
                
                if done:
                    break
            
            if episode % 20 == 0:
                print(f"Episode {episode}/100, Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.3f}")
        
        # Save the trained model
        os.makedirs('models', exist_ok=True)
        agent.save('models/dqn_demo.h5')
        print("✅ Quick training completed! Model saved as 'models/dqn_demo.h5'")
        
        return True
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False

def start_dashboard():
    """Start the Flask dashboard."""
    print("\n🌐 Starting dashboard...")
    print("Dashboard will be available at: http://localhost:5000")
    print("Press Ctrl+C to stop the demo")
    
    try:
        # Import and run the Flask app
        from app import app, socketio
        socketio.run(app, host='0.0.0.0', port=5000, debug=False)
    except KeyboardInterrupt:
        print("\n👋 Demo stopped by user")
    except Exception as e:
        print(f"❌ Dashboard failed to start: {e}")

def run_full_demo():
    """Run the complete demo."""
    print_banner()
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    print("\n🚀 Demo Options:")
    print("1. Quick demo (uses pre-trained model if available)")
    print("2. Full demo (train new model + dashboard)")
    print("3. Dashboard only (skip training)")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == "1":
        # Check if we have a pre-trained model
        if os.path.exists('models/dqn_demo.h5') or os.path.exists('models/dqn_final.h5'):
            print("✅ Found existing model, starting dashboard...")
        else:
            print("No existing model found, running quick training...")
            if not quick_train():
                return
        start_dashboard()
        
    elif choice == "2":
        # Train new model
        if not quick_train():
            return
        start_dashboard()
        
    elif choice == "3":
        # Dashboard only
        start_dashboard()
        
    else:
        print("Invalid choice. Running quick demo...")
        if not quick_train():
            return
        start_dashboard()

def create_sample_data():
    """Create sample training data for visualization."""
    print("📊 Creating sample data...")
    
    import json
    import numpy as np
    from datetime import datetime
    
    # Generate sample training results
    episodes = 1000
    rewards = []
    waiting_times = []
    
    # Simulate improving performance over time
    for i in range(episodes):
        # Rewards improve over time with some noise
        base_reward = -100 + (i / episodes) * 150
        noise = np.random.normal(0, 20)
        reward = base_reward + noise
        rewards.append(reward)
        
        # Waiting times decrease over time
        base_waiting = 1000 - (i / episodes) * 600
        waiting_noise = np.random.normal(0, 50)
        waiting_time = max(100, base_waiting + waiting_noise)
        waiting_times.append(waiting_time)
    
    # Create comparison results
    comparison_results = {
        'Random': {
            'avg_reward': -80.5,
            'avg_waiting_time': 850.2,
            'avg_vehicles_passed': 120.3,
            'std_reward': 25.1
        },
        'DQN': {
            'avg_reward': 45.8,
            'avg_waiting_time': 550.7,
            'avg_vehicles_passed': 185.6,
            'std_reward': 18.3
        }
    }
    
    # Save sample data
    sample_data = {
        'timestamp': datetime.now().isoformat(),
        'config': {'episodes': episodes},
        'training_results': [{
            'agent_type': 'DQN',
            'rewards': rewards,
            'losses': [max(0, 2.0 - i/500) + np.random.normal(0, 0.1) for i in range(episodes)]
        }],
        'comparison_results': comparison_results
    }
    
    os.makedirs('data', exist_ok=True)
    with open('data/sample_training_results.json', 'w') as f:
        json.dump(sample_data, f, indent=2)
    
    print("✅ Sample data created!")

if __name__ == "__main__":
    try:
        # Create sample data for visualization
        create_sample_data()
        
        # Run the demo
        run_full_demo()
        
    except KeyboardInterrupt:
        print("\n👋 Demo interrupted by user")
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()