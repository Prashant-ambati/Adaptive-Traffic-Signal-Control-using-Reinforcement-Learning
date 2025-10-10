#!/usr/bin/env python3
"""
Flask web application for traffic signal control dashboard.
Provides real-time visualization and control interface.
"""

import os
import json
import numpy as np
from datetime import datetime
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import threading
import time

from traffic_env import TrafficIntersectionEnv
from agents.dqn_agent import DQNAgent


app = Flask(__name__)
app.config['SECRET_KEY'] = 'traffic_control_secret_key'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables for simulation
simulation_running = False
simulation_thread = None
current_env = None
current_agent = None
simulation_data = {
    'steps': [],
    'rewards': [],
    'waiting_times': [],
    'queue_lengths': [],
    'phases': [],
    'vehicles_passed': []
}


class SimulationManager:
    """Manages the traffic simulation and agent interaction."""
    
    def __init__(self):
        self.env = TrafficIntersectionEnv()
        self.agent = None
        self.load_agent()
        self.reset_simulation()
    
    def load_agent(self):
        """Load trained DQN agent if available."""
        try:
            self.agent = DQNAgent(
                state_size=self.env.observation_space.shape[0],
                action_size=self.env.action_space.n
            )
            
            # Try to load the final model first, then any available model
            model_paths = [
                "models/dqn_final.h5",
                "models/dqn_episode_900.h5",
                "models/dqn_episode_800.h5",
                "models/dqn_episode_700.h5"
            ]
            
            for path in model_paths:
                if os.path.exists(path):
                    self.agent.load(path)
                    print(f"Loaded agent from {path}")
                    break
            else:
                print("No trained model found, using random agent")
                self.agent = None
                
        except Exception as e:
            print(f"Error loading agent: {e}")
            self.agent = None
    
    def reset_simulation(self):
        """Reset simulation to initial state."""
        self.state = self.env.reset()
        self.step_count = 0
        self.total_reward = 0
        
        # Clear simulation data
        global simulation_data
        simulation_data = {
            'steps': [],
            'rewards': [],
            'waiting_times': [],
            'queue_lengths': [],
            'phases': [],
            'vehicles_passed': []
        }
    
    def step_simulation(self):
        """Execute one simulation step."""
        # Choose action
        if self.agent:
            action = self.agent.act(self.state, training=False)
        else:
            action = self.env.action_space.sample()  # Random action
        
        # Take step
        next_state, reward, done, info = self.env.step(action)
        
        # Update state
        self.state = next_state
        self.step_count += 1
        self.total_reward += reward
        
        # Store data for visualization
        simulation_data['steps'].append(self.step_count)
        simulation_data['rewards'].append(reward)
        simulation_data['waiting_times'].append(info['total_waiting_time'])
        simulation_data['queue_lengths'].append(list(self.env.queue_lengths))
        simulation_data['phases'].append(self.env.current_phase)
        simulation_data['vehicles_passed'].append(info['vehicles_passed'])
        
        # Keep only last 1000 data points for performance
        max_points = 1000
        for key in simulation_data:
            if len(simulation_data[key]) > max_points:
                simulation_data[key] = simulation_data[key][-max_points:]
        
        return done, info
    
    def get_current_state(self):
        """Get current simulation state for dashboard."""
        return {
            'step': int(self.step_count),
            'total_reward': float(self.total_reward),
            'current_phase': ['NS Green', 'NS Yellow', 'EW Green', 'EW Yellow'][self.env.current_phase],
            'time_in_phase': int(self.env.time_in_phase),
            'queue_lengths': [float(x) for x in self.env.queue_lengths],
            'waiting_times': [float(x) for x in self.env.waiting_times],
            'agent_type': 'DQN' if self.agent else 'Random'
        }


# Initialize simulation manager
sim_manager = SimulationManager()


@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('dashboard.html')


@app.route('/api/status')
def get_status():
    """Get current simulation status."""
    return jsonify({
        'running': simulation_running,
        'current_state': sim_manager.get_current_state()
    })


@app.route('/api/data')
def get_data():
    """Get simulation data for charts."""
    return jsonify(simulation_data)


@app.route('/api/models')
def get_models():
    """Get available trained models."""
    models = []
    if os.path.exists('models'):
        for file in os.listdir('models'):
            if file.endswith('.h5'):
                models.append({
                    'name': file,
                    'path': f'models/{file}',
                    'size': os.path.getsize(f'models/{file}'),
                    'modified': datetime.fromtimestamp(
                        os.path.getmtime(f'models/{file}')
                    ).isoformat()
                })
    return jsonify(models)


@app.route('/api/results')
def get_results():
    """Get training results if available."""
    results = []
    if os.path.exists('data'):
        for file in os.listdir('data'):
            if file.startswith('training_results_') and file.endswith('.json'):
                try:
                    with open(f'data/{file}', 'r') as f:
                        data = json.load(f)
                        results.append({
                            'filename': file,
                            'timestamp': data.get('timestamp', 'Unknown'),
                            'agents': list(data.get('comparison_results', {}).keys())
                        })
                except:
                    continue
    return jsonify(results)


@socketio.on('start_simulation')
def start_simulation():
    """Start the simulation."""
    global simulation_running, simulation_thread
    
    if not simulation_running:
        simulation_running = True
        simulation_thread = threading.Thread(target=run_simulation)
        simulation_thread.daemon = True
        simulation_thread.start()
        emit('simulation_started')


@socketio.on('stop_simulation')
def stop_simulation():
    """Stop the simulation."""
    global simulation_running
    simulation_running = False
    emit('simulation_stopped')


@socketio.on('reset_simulation')
def reset_simulation():
    """Reset the simulation."""
    global simulation_running
    simulation_running = False
    time.sleep(0.1)  # Give time for simulation to stop
    sim_manager.reset_simulation()
    emit('simulation_reset')


@socketio.on('load_model')
def load_model(data):
    """Load a specific model."""
    model_path = data.get('model_path')
    if model_path and os.path.exists(model_path):
        try:
            sim_manager.load_agent()
            emit('model_loaded', {'success': True, 'model': model_path})
        except Exception as e:
            emit('model_loaded', {'success': False, 'error': str(e)})
    else:
        emit('model_loaded', {'success': False, 'error': 'Model not found'})


def run_simulation():
    """Main simulation loop."""
    global simulation_running
    
    while simulation_running:
        try:
            done, info = sim_manager.step_simulation()
            
            # Emit real-time data
            socketio.emit('simulation_update', {
                'current_state': sim_manager.get_current_state(),
                'latest_data': {
                    'step': simulation_data['steps'][-1] if simulation_data['steps'] else 0,
                    'reward': simulation_data['rewards'][-1] if simulation_data['rewards'] else 0,
                    'waiting_time': simulation_data['waiting_times'][-1] if simulation_data['waiting_times'] else 0,
                    'queue_lengths': simulation_data['queue_lengths'][-1] if simulation_data['queue_lengths'] else [],
                    'phase': simulation_data['phases'][-1] if simulation_data['phases'] else 0
                }
            })
            
            if done:
                sim_manager.reset_simulation()
                socketio.emit('episode_completed', {
                    'total_reward': sim_manager.total_reward,
                    'total_steps': sim_manager.step_count
                })
            
            time.sleep(0.1)  # 10 FPS simulation
            
        except Exception as e:
            print(f"Simulation error: {e}")
            simulation_running = False
            socketio.emit('simulation_error', {'error': str(e)})


if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    print("Starting Traffic Signal Control Dashboard...")
    print("Open http://localhost:5000 in your browser")
    
    # Run the Flask app
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)