#!/usr/bin/env python3
"""
Comprehensive test script for the traffic signal control system.
Tests all components and validates functionality.
"""

import os
import sys
import unittest
import numpy as np
from unittest.mock import patch, MagicMock

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

class TestTrafficEnvironment(unittest.TestCase):
    """Test the traffic environment."""
    
    def setUp(self):
        from traffic_env import TrafficIntersectionEnv
        self.env = TrafficIntersectionEnv()
    
    def test_environment_initialization(self):
        """Test environment initializes correctly."""
        self.assertIsNotNone(self.env)
        self.assertEqual(self.env.action_space.n, 3)
        self.assertEqual(len(self.env.observation_space.shape), 1)
    
    def test_reset_functionality(self):
        """Test environment reset."""
        obs = self.env.reset()
        self.assertIsInstance(obs, np.ndarray)
        self.assertEqual(len(obs), self.env.observation_space.shape[0])
        self.assertEqual(self.env.step_count, 0)
    
    def test_step_functionality(self):
        """Test environment step function."""
        self.env.reset()
        action = 0
        obs, reward, done, info = self.env.step(action)
        
        self.assertIsInstance(obs, np.ndarray)
        self.assertIsInstance(reward, (int, float))
        self.assertIsInstance(done, bool)
        self.assertIsInstance(info, dict)
    
    def test_action_space(self):
        """Test all actions are valid."""
        self.env.reset()
        for action in range(self.env.action_space.n):
            obs, reward, done, info = self.env.step(action)
            self.assertIsNotNone(obs)


class TestDQNAgent(unittest.TestCase):
    """Test the DQN agent."""
    
    def setUp(self):
        from agents.dqn_agent import DQNAgent
        self.agent = DQNAgent(state_size=21, action_size=3)
    
    def test_agent_initialization(self):
        """Test agent initializes correctly."""
        self.assertIsNotNone(self.agent)
        self.assertEqual(self.agent.state_size, 21)
        self.assertEqual(self.agent.action_size, 3)
    
    def test_action_selection(self):
        """Test agent can select actions."""
        state = np.random.random(21)
        action = self.agent.act(state, training=False)
        self.assertIsInstance(action, (int, np.integer))
        self.assertGreaterEqual(action, 0)
        self.assertLess(action, 3)
    
    def test_memory_storage(self):
        """Test experience replay memory."""
        state = np.random.random(21)
        next_state = np.random.random(21)
        
        self.agent.remember(state, 0, 1.0, next_state, False)
        self.assertEqual(len(self.agent.memory), 1)
    
    def test_training(self):
        """Test agent training functionality."""
        # Fill memory with some experiences
        for _ in range(50):
            state = np.random.random(21)
            next_state = np.random.random(21)
            action = np.random.randint(0, 3)
            reward = np.random.random()
            done = np.random.choice([True, False])
            
            self.agent.remember(state, action, reward, next_state, done)
        
        # Test replay
        loss = self.agent.replay()
        self.assertIsInstance(loss, (int, float))


class TestTrafficIntersection(unittest.TestCase):
    """Test the detailed intersection simulation."""
    
    def setUp(self):
        from simulation.intersection import TrafficIntersection
        self.intersection = TrafficIntersection()
    
    def test_intersection_initialization(self):
        """Test intersection initializes correctly."""
        self.assertIsNotNone(self.intersection)
        self.assertEqual(len(self.intersection.lanes), 4)  # 4 directions
    
    def test_step_functionality(self):
        """Test intersection step function."""
        result = self.intersection.step(action=0, current_time=0)
        
        self.assertIsInstance(result, dict)
        self.assertIn('reward', result)
        self.assertIn('queue_lengths', result)
        self.assertIn('current_phase', result)
    
    def test_queue_lengths(self):
        """Test queue length calculation."""
        queue_lengths = self.intersection.get_queue_lengths()
        self.assertIsInstance(queue_lengths, list)
        self.assertEqual(len(queue_lengths), 8)  # 2 lanes per direction


class TestTrafficGenerator(unittest.TestCase):
    """Test the traffic pattern generator."""
    
    def setUp(self):
        from simulation.traffic_generator import TrafficGenerator
        self.generator = TrafficGenerator()
    
    def test_generator_initialization(self):
        """Test generator initializes correctly."""
        self.assertIsNotNone(self.generator)
        self.assertIsNotNone(self.generator.scenarios)
    
    def test_scenario_setting(self):
        """Test scenario setting functionality."""
        self.generator.set_scenario('normal')
        self.assertEqual(self.generator.current_scenario.name, 'Normal Traffic')
    
    def test_flow_rate_generation(self):
        """Test flow rate generation."""
        self.generator.set_scenario('normal')
        flow_rates = self.generator.get_current_flow_rates(0)
        
        self.assertIsInstance(flow_rates, dict)
        self.assertIn('north', flow_rates)
        self.assertIn('south', flow_rates)
        self.assertIn('east', flow_rates)
        self.assertIn('west', flow_rates)


class TestFlaskApp(unittest.TestCase):
    """Test the Flask web application."""
    
    def setUp(self):
        # Mock the heavy imports to speed up testing
        with patch('app.TrafficIntersectionEnv'), \
             patch('app.DQNAgent'), \
             patch('app.socketio'):
            from app import app
            self.app = app
            self.client = self.app.test_client()
    
    def test_main_page(self):
        """Test main dashboard page loads."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
    
    def test_status_api(self):
        """Test status API endpoint."""
        response = self.client.get('/api/status')
        self.assertEqual(response.status_code, 200)
        self.assertIn('application/json', response.content_type)
    
    def test_data_api(self):
        """Test data API endpoint."""
        response = self.client.get('/api/data')
        self.assertEqual(response.status_code, 200)
        self.assertIn('application/json', response.content_type)


class TestSystemIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def test_environment_agent_integration(self):
        """Test environment and agent work together."""
        from traffic_env import TrafficIntersectionEnv
        from agents.dqn_agent import DQNAgent
        
        env = TrafficIntersectionEnv()
        agent = DQNAgent(
            state_size=env.observation_space.shape[0],
            action_size=env.action_space.n
        )
        
        # Run a short episode
        state = env.reset()
        total_reward = 0
        
        for _ in range(10):
            action = agent.act(state, training=False)
            next_state, reward, done, info = env.step(action)
            total_reward += reward
            state = next_state
            
            if done:
                break
        
        self.assertIsInstance(total_reward, (int, float))
    
    def test_training_pipeline(self):
        """Test the training pipeline works."""
        from traffic_env import TrafficIntersectionEnv
        from agents.dqn_agent import DQNAgent
        
        env = TrafficIntersectionEnv()
        agent = DQNAgent(
            state_size=env.observation_space.shape[0],
            action_size=env.action_space.n,
            config={
                'memory_size': 100, 
                'batch_size': 10,
                'learning_rate': 0.001,
                'gamma': 0.95,
                'epsilon': 1.0,
                'epsilon_min': 0.01,
                'epsilon_decay': 0.995,
                'target_update_freq': 100
            }
        )
        
        # Run a few training steps
        state = env.reset()
        
        for _ in range(20):
            action = agent.act(state, training=True)
            next_state, reward, done, info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            
            if len(agent.memory) > agent.config['batch_size']:
                loss = agent.replay()
                self.assertIsInstance(loss, (int, float))
            
            state = next_state
            if done:
                state = env.reset()


def run_performance_test():
    """Run performance benchmarks."""
    print("\n🚀 Running Performance Tests...")
    
    from traffic_env import TrafficIntersectionEnv
    from agents.dqn_agent import DQNAgent
    import time
    
    env = TrafficIntersectionEnv()
    agent = DQNAgent(
        state_size=env.observation_space.shape[0],
        action_size=env.action_space.n
    )
    
    # Test environment step performance
    start_time = time.time()
    state = env.reset()
    
    for _ in range(1000):
        action = agent.act(state, training=False)
        state, reward, done, info = env.step(action)
        if done:
            state = env.reset()
    
    end_time = time.time()
    steps_per_second = 1000 / (end_time - start_time)
    
    print(f"Environment Performance: {steps_per_second:.1f} steps/second")
    
    # Test training performance
    start_time = time.time()
    state = env.reset()
    
    for _ in range(100):
        action = agent.act(state, training=True)
        next_state, reward, done, info = env.step(action)
        agent.remember(state, action, reward, next_state, done)
        
        if len(agent.memory) > 32:
            agent.replay()
        
        state = next_state
        if done:
            state = env.reset()
    
    end_time = time.time()
    training_steps_per_second = 100 / (end_time - start_time)
    
    print(f"Training Performance: {training_steps_per_second:.1f} training steps/second")


def run_all_tests():
    """Run all tests and benchmarks."""
    print("🧪 Running Traffic Signal Control System Tests")
    print("=" * 60)
    
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add test cases
    test_classes = [
        TestTrafficEnvironment,
        TestDQNAgent,
        TestTrafficIntersection,
        TestTrafficGenerator,
        TestFlaskApp,
        TestSystemIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Run performance tests
    run_performance_test()
    
    # Summary
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✅ All tests passed!")
        print(f"Ran {result.testsRun} tests successfully")
    else:
        print("❌ Some tests failed!")
        print(f"Failures: {len(result.failures)}")
        print(f"Errors: {len(result.errors)}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)