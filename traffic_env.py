import gym
from gym import spaces
import numpy as np
import random
from typing import Dict, List, Tuple, Optional

class TrafficIntersectionEnv(gym.Env):
    """
    Custom OpenAI Gym environment for traffic signal control.
    Simulates a 4-way intersection with adaptive signal timing.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        super(TrafficIntersectionEnv, self).__init__()
        
        # Default configuration
        self.config = config or {
            'max_steps': 3600,  # 1 hour simulation
            'yellow_time': 3,   # Yellow light duration
            'min_green': 10,    # Minimum green light time
            'max_green': 60,    # Maximum green light time
            'lanes_per_direction': 2,
            'max_queue_length': 50
        }
        
        # Action space: 0=North-South, 1=East-West, 2=Extend current
        self.action_space = spaces.Discrete(3)
        
        # Observation space: [queue_lengths(8), current_phase(4), time_in_phase(1), waiting_times(8)]
        # Total: 21 features
        obs_size = 8 + 4 + 1 + 8  # queues + phase + time + waiting
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(obs_size,), dtype=np.float32
        )
        
        # Initialize environment state
        self.reset()
        
    def reset(self) -> np.ndarray:
        """Reset the environment to initial state."""
        self.step_count = 0
        self.current_phase = 0  # 0: NS green, 1: NS yellow, 2: EW green, 3: EW yellow
        self.time_in_phase = 0
        self.total_waiting_time = 0
        self.total_vehicles_passed = 0
        
        # Queue lengths for each lane (N, S, E, W - 2 lanes each)
        self.queue_lengths = np.zeros(8, dtype=np.float32)
        
        # Waiting times for each lane
        self.waiting_times = np.zeros(8, dtype=np.float32)
        
        # Traffic generation parameters
        self.traffic_patterns = self._generate_traffic_patterns()
        
        return self._get_observation()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute one step in the environment."""
        self.step_count += 1
        self.time_in_phase += 1
        
        # Generate new vehicles
        self._generate_vehicles()
        
        # Process current traffic light phase
        reward = self._process_traffic_phase(action)
        
        # Update waiting times
        self._update_waiting_times()
        
        # Check if episode is done
        done = self.step_count >= self.config['max_steps']
        
        # Additional info for monitoring
        info = {
            'total_waiting_time': self.total_waiting_time,
            'vehicles_passed': self.total_vehicles_passed,
            'average_queue_length': np.mean(self.queue_lengths),
            'current_phase': self.current_phase
        }
        
        return self._get_observation(), reward, done, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation."""
        # Normalize queue lengths
        normalized_queues = self.queue_lengths / self.config['max_queue_length']
        
        # One-hot encode current phase
        phase_encoding = np.zeros(4)
        phase_encoding[self.current_phase] = 1
        
        # Normalize time in phase
        max_time = max(self.config['max_green'], self.config['yellow_time'])
        normalized_time = min(self.time_in_phase / max_time, 1.0)
        
        # Normalize waiting times
        normalized_waiting = np.clip(self.waiting_times / 100.0, 0, 1)
        
        observation = np.concatenate([
            normalized_queues,
            phase_encoding,
            [normalized_time],
            normalized_waiting
        ]).astype(np.float32)
        
        return observation
    
    def _process_traffic_phase(self, action: int) -> float:
        """Process traffic light phase and calculate reward."""
        reward = 0
        
        # Current phase processing
        if self.current_phase in [0, 2]:  # Green phases
            vehicles_passed = self._process_green_phase()
            reward += vehicles_passed * 1.0  # Reward for vehicles passing
            
            # Penalty for long queues in waiting directions
            if self.current_phase == 0:  # NS green
                waiting_queues = self.queue_lengths[4:8]  # EW lanes
            else:  # EW green
                waiting_queues = self.queue_lengths[0:4]  # NS lanes
            
            reward -= np.sum(waiting_queues) * 0.1
            
        elif self.current_phase in [1, 3]:  # Yellow phases
            # Small penalty during yellow (no vehicles pass)
            reward -= 0.5
        
        # Handle phase transitions based on action
        reward += self._handle_phase_transition(action)
        
        return reward
    
    def _process_green_phase(self) -> int:
        """Process vehicles during green phase."""
        vehicles_passed = 0
        
        if self.current_phase == 0:  # North-South green
            active_lanes = [0, 1, 2, 3]  # NS lanes
        else:  # East-West green
            active_lanes = [4, 5, 6, 7]  # EW lanes
        
        for lane in active_lanes:
            if self.queue_lengths[lane] > 0:
                # Process 2-4 vehicles per second per lane
                vehicles_to_pass = min(
                    random.randint(2, 4),
                    int(self.queue_lengths[lane])
                )
                self.queue_lengths[lane] -= vehicles_to_pass
                vehicles_passed += vehicles_to_pass
                self.total_vehicles_passed += vehicles_to_pass
        
        return vehicles_passed
    
    def _handle_phase_transition(self, action: int) -> float:
        """Handle traffic light phase transitions."""
        reward = 0
        
        if self.current_phase in [0, 2]:  # Green phases
            if action == 2:  # Extend current phase
                if self.time_in_phase < self.config['max_green']:
                    return 0  # Continue current phase
                else:
                    # Force transition to yellow
                    self._transition_to_yellow()
                    reward -= 1  # Penalty for forced transition
            else:
                # Check if minimum green time is satisfied
                if self.time_in_phase >= self.config['min_green']:
                    self._transition_to_yellow()
                else:
                    reward -= 2  # Penalty for premature phase change
        
        elif self.current_phase in [1, 3]:  # Yellow phases
            if self.time_in_phase >= self.config['yellow_time']:
                self._transition_to_next_green()
        
        return reward
    
    def _transition_to_yellow(self):
        """Transition from green to yellow phase."""
        if self.current_phase == 0:  # NS green to yellow
            self.current_phase = 1
        elif self.current_phase == 2:  # EW green to yellow
            self.current_phase = 3
        self.time_in_phase = 0
    
    def _transition_to_next_green(self):
        """Transition from yellow to next green phase."""
        if self.current_phase == 1:  # NS yellow to EW green
            self.current_phase = 2
        elif self.current_phase == 3:  # EW yellow to NS green
            self.current_phase = 0
        self.time_in_phase = 0
    
    def _generate_vehicles(self):
        """Generate new vehicles based on traffic patterns."""
        current_time = self.step_count
        
        for lane in range(8):
            # Get traffic intensity for this lane at current time
            intensity = self.traffic_patterns[lane][current_time % len(self.traffic_patterns[lane])]
            
            # Generate vehicles based on Poisson process
            if random.random() < intensity:
                new_vehicles = random.randint(1, 3)
                self.queue_lengths[lane] = min(
                    self.queue_lengths[lane] + new_vehicles,
                    self.config['max_queue_length']
                )
    
    def _generate_traffic_patterns(self) -> List[List[float]]:
        """Generate realistic traffic patterns for each lane."""
        patterns = []
        
        for lane in range(8):
            pattern = []
            for hour in range(24):
                # Create realistic traffic patterns
                if 7 <= hour <= 9 or 17 <= hour <= 19:  # Rush hours
                    base_intensity = 0.8
                elif 10 <= hour <= 16:  # Daytime
                    base_intensity = 0.4
                elif 20 <= hour <= 22:  # Evening
                    base_intensity = 0.3
                else:  # Night
                    base_intensity = 0.1
                
                # Add some randomness and lane-specific variations
                lane_factor = 0.8 + (lane % 4) * 0.1  # Different lanes have different traffic
                intensity = base_intensity * lane_factor * (0.8 + random.random() * 0.4)
                
                # Extend pattern for the hour (150 steps per hour)
                pattern.extend([intensity] * 150)
            
            patterns.append(pattern)
        
        return patterns
    
    def _update_waiting_times(self):
        """Update waiting times for vehicles in queues."""
        for lane in range(8):
            if self.queue_lengths[lane] > 0:
                self.waiting_times[lane] += self.queue_lengths[lane]
                self.total_waiting_time += self.queue_lengths[lane]
    
    def render(self, mode='human'):
        """Render the environment (optional for visualization)."""
        if mode == 'human':
            print(f"Step: {self.step_count}")
            print(f"Phase: {['NS Green', 'NS Yellow', 'EW Green', 'EW Yellow'][self.current_phase]}")
            print(f"Time in phase: {self.time_in_phase}")
            print(f"Queue lengths: {self.queue_lengths}")
            print(f"Total waiting time: {self.total_waiting_time}")
            print("-" * 50)