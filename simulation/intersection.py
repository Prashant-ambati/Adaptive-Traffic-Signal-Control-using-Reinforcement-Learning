"""
Traffic intersection simulation components.
Provides detailed intersection logic and traffic flow modeling.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class Direction(Enum):
    """Traffic directions."""
    NORTH = 0
    SOUTH = 1
    EAST = 2
    WEST = 3


class Phase(Enum):
    """Traffic light phases."""
    NS_GREEN = 0
    NS_YELLOW = 1
    EW_GREEN = 2
    EW_YELLOW = 3


@dataclass
class Vehicle:
    """Individual vehicle representation."""
    id: int
    arrival_time: int
    lane: int
    direction: Direction
    waiting_time: int = 0
    priority: float = 1.0  # Emergency vehicles have higher priority


@dataclass
class LaneConfig:
    """Configuration for a traffic lane."""
    direction: Direction
    capacity: int = 50
    flow_rate: float = 0.5  # vehicles per second
    turn_probabilities: Dict[str, float] = None  # left, straight, right
    
    def __post_init__(self):
        if self.turn_probabilities is None:
            self.turn_probabilities = {'left': 0.2, 'straight': 0.6, 'right': 0.2}


class TrafficIntersection:
    """
    Detailed traffic intersection simulation.
    Models realistic traffic flow, vehicle behavior, and signal timing.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or self._get_default_config()
        
        # Initialize lanes
        self.lanes = self._initialize_lanes()
        
        # Traffic state
        self.current_phase = Phase.NS_GREEN
        self.phase_timer = 0
        self.total_vehicles_generated = 0
        self.total_vehicles_processed = 0
        
        # Performance metrics
        self.total_waiting_time = 0
        self.total_delay = 0
        self.throughput_history = []
        
        # Vehicle tracking
        self.vehicles_in_system = {}
        self.completed_vehicles = []
        
    def _get_default_config(self) -> Dict:
        """Get default intersection configuration."""
        return {
            'lanes_per_direction': 2,
            'lane_capacity': 50,
            'min_green_time': 15,
            'max_green_time': 60,
            'yellow_time': 3,
            'all_red_time': 2,
            'saturation_flow_rate': 0.5,  # vehicles per second per lane
            'arrival_rates': {  # vehicles per second per direction
                Direction.NORTH: 0.3,
                Direction.SOUTH: 0.3,
                Direction.EAST: 0.25,
                Direction.WEST: 0.25
            },
            'turn_probabilities': {
                'left': 0.2,
                'straight': 0.6,
                'right': 0.2
            }
        }
    
    def _initialize_lanes(self) -> Dict[Direction, List[LaneConfig]]:
        """Initialize lane configurations for each direction."""
        lanes = {}
        
        for direction in Direction:
            lanes[direction] = []
            for i in range(self.config['lanes_per_direction']):
                lane_config = LaneConfig(
                    direction=direction,
                    capacity=self.config['lane_capacity'],
                    flow_rate=self.config['saturation_flow_rate'],
                    turn_probabilities=self.config['turn_probabilities'].copy()
                )
                lanes[direction].append(lane_config)
        
        return lanes
    
    def step(self, action: int, current_time: int) -> Dict:
        """
        Execute one simulation step.
        
        Args:
            action: Traffic signal control action
            current_time: Current simulation time
            
        Returns:
            Dictionary with step results and metrics
        """
        # Generate new vehicles
        new_vehicles = self._generate_vehicles(current_time)
        
        # Process current traffic phase
        processed_vehicles = self._process_traffic_phase()
        
        # Handle phase transitions
        phase_changed = self._handle_phase_transition(action)
        
        # Update metrics
        self._update_metrics(processed_vehicles)
        
        # Calculate rewards and penalties
        reward = self._calculate_reward(processed_vehicles, new_vehicles)
        
        return {
            'new_vehicles': len(new_vehicles),
            'processed_vehicles': len(processed_vehicles),
            'current_phase': self.current_phase,
            'phase_timer': self.phase_timer,
            'total_waiting_time': self.total_waiting_time,
            'reward': reward,
            'phase_changed': phase_changed,
            'queue_lengths': self.get_queue_lengths(),
            'throughput': len(processed_vehicles)
        }
    
    def _generate_vehicles(self, current_time: int) -> List[Vehicle]:
        """Generate new vehicles based on arrival rates."""
        new_vehicles = []
        
        for direction in Direction:
            arrival_rate = self.config['arrival_rates'][direction]
            
            # Poisson arrival process
            if np.random.random() < arrival_rate:
                # Choose lane (simple round-robin for now)
                lane_idx = self.total_vehicles_generated % self.config['lanes_per_direction']
                
                vehicle = Vehicle(
                    id=self.total_vehicles_generated,
                    arrival_time=current_time,
                    lane=lane_idx,
                    direction=direction
                )
                
                # Add to appropriate queue if there's capacity
                lane_key = (direction, lane_idx)
                if lane_key not in self.vehicles_in_system:
                    self.vehicles_in_system[lane_key] = []
                
                if len(self.vehicles_in_system[lane_key]) < self.config['lane_capacity']:
                    self.vehicles_in_system[lane_key].append(vehicle)
                    new_vehicles.append(vehicle)
                    self.total_vehicles_generated += 1
        
        return new_vehicles
    
    def _process_traffic_phase(self) -> List[Vehicle]:
        """Process vehicles based on current traffic phase."""
        processed_vehicles = []
        
        # Determine which directions have green light
        if self.current_phase == Phase.NS_GREEN:
            active_directions = [Direction.NORTH, Direction.SOUTH]
        elif self.current_phase == Phase.EW_GREEN:
            active_directions = [Direction.EAST, Direction.WEST]
        else:
            # Yellow or all-red phases - no vehicles processed
            active_directions = []
        
        # Process vehicles in active directions
        for direction in active_directions:
            for lane_idx in range(self.config['lanes_per_direction']):
                lane_key = (direction, lane_idx)
                
                if lane_key in self.vehicles_in_system and self.vehicles_in_system[lane_key]:
                    # Calculate number of vehicles that can be processed
                    flow_rate = self.lanes[direction][lane_idx].flow_rate
                    max_vehicles = max(1, int(flow_rate))  # At least 1 vehicle per step
                    
                    # Process vehicles from front of queue
                    vehicles_to_process = min(max_vehicles, len(self.vehicles_in_system[lane_key]))
                    
                    for _ in range(vehicles_to_process):
                        if self.vehicles_in_system[lane_key]:
                            vehicle = self.vehicles_in_system[lane_key].pop(0)
                            processed_vehicles.append(vehicle)
                            self.completed_vehicles.append(vehicle)
                            self.total_vehicles_processed += 1
        
        return processed_vehicles
    
    def _handle_phase_transition(self, action: int) -> bool:
        """
        Handle traffic light phase transitions based on action.
        
        Args:
            action: 0=maintain current, 1=switch to NS, 2=switch to EW
            
        Returns:
            True if phase changed, False otherwise
        """
        self.phase_timer += 1
        phase_changed = False
        
        # Current phase logic
        if self.current_phase in [Phase.NS_GREEN, Phase.EW_GREEN]:
            # Green phase logic
            min_time_satisfied = self.phase_timer >= self.config['min_green_time']
            max_time_reached = self.phase_timer >= self.config['max_green_time']
            
            should_switch = False
            
            if action == 0:  # Maintain current phase
                should_switch = max_time_reached
            elif action == 1:  # Switch to NS
                if self.current_phase == Phase.EW_GREEN and min_time_satisfied:
                    should_switch = True
            elif action == 2:  # Switch to EW
                if self.current_phase == Phase.NS_GREEN and min_time_satisfied:
                    should_switch = True
            
            if should_switch:
                # Transition to yellow phase
                if self.current_phase == Phase.NS_GREEN:
                    self.current_phase = Phase.NS_YELLOW
                else:
                    self.current_phase = Phase.EW_YELLOW
                
                self.phase_timer = 0
                phase_changed = True
        
        elif self.current_phase in [Phase.NS_YELLOW, Phase.EW_YELLOW]:
            # Yellow phase logic
            if self.phase_timer >= self.config['yellow_time']:
                # Transition to opposite green phase
                if self.current_phase == Phase.NS_YELLOW:
                    self.current_phase = Phase.EW_GREEN
                else:
                    self.current_phase = Phase.NS_GREEN
                
                self.phase_timer = 0
                phase_changed = True
        
        return phase_changed
    
    def _update_metrics(self, processed_vehicles: List[Vehicle]):
        """Update performance metrics."""
        # Update waiting times for all vehicles in system
        for lane_key, vehicles in self.vehicles_in_system.items():
            for vehicle in vehicles:
                vehicle.waiting_time += 1
                self.total_waiting_time += 1
        
        # Calculate delay for processed vehicles
        for vehicle in processed_vehicles:
            # Delay is waiting time beyond free-flow travel time
            free_flow_time = 1  # Assume 1 time unit for free flow
            delay = max(0, vehicle.waiting_time - free_flow_time)
            self.total_delay += delay
    
    def _calculate_reward(self, processed_vehicles: List[Vehicle], new_vehicles: List[Vehicle]) -> float:
        """Calculate reward for the current step."""
        reward = 0.0
        
        # Positive reward for processing vehicles
        reward += len(processed_vehicles) * 1.0
        
        # Penalty for vehicles waiting in queues
        total_queue_length = sum(len(vehicles) for vehicles in self.vehicles_in_system.values())
        reward -= total_queue_length * 0.1
        
        # Penalty for long waiting times
        total_current_waiting = sum(
            sum(vehicle.waiting_time for vehicle in vehicles)
            for vehicles in self.vehicles_in_system.values()
        )
        reward -= total_current_waiting * 0.01
        
        # Bonus for balanced queue lengths
        queue_lengths = self.get_queue_lengths()
        if queue_lengths:
            queue_variance = np.var(queue_lengths)
            reward -= queue_variance * 0.05  # Penalty for unbalanced queues
        
        return reward
    
    def get_queue_lengths(self) -> List[int]:
        """Get current queue lengths for all lanes."""
        queue_lengths = []
        
        for direction in Direction:
            for lane_idx in range(self.config['lanes_per_direction']):
                lane_key = (direction, lane_idx)
                length = len(self.vehicles_in_system.get(lane_key, []))
                queue_lengths.append(length)
        
        return queue_lengths
    
    def get_waiting_times(self) -> List[float]:
        """Get average waiting times for all lanes."""
        waiting_times = []
        
        for direction in Direction:
            for lane_idx in range(self.config['lanes_per_direction']):
                lane_key = (direction, lane_idx)
                vehicles = self.vehicles_in_system.get(lane_key, [])
                
                if vehicles:
                    avg_waiting = sum(v.waiting_time for v in vehicles) / len(vehicles)
                else:
                    avg_waiting = 0.0
                
                waiting_times.append(avg_waiting)
        
        return waiting_times
    
    def get_performance_metrics(self) -> Dict:
        """Get comprehensive performance metrics."""
        queue_lengths = self.get_queue_lengths()
        waiting_times = self.get_waiting_times()
        
        return {
            'total_vehicles_generated': self.total_vehicles_generated,
            'total_vehicles_processed': self.total_vehicles_processed,
            'vehicles_in_system': sum(len(v) for v in self.vehicles_in_system.values()),
            'total_waiting_time': self.total_waiting_time,
            'total_delay': self.total_delay,
            'average_queue_length': np.mean(queue_lengths) if queue_lengths else 0,
            'max_queue_length': max(queue_lengths) if queue_lengths else 0,
            'average_waiting_time': np.mean(waiting_times) if waiting_times else 0,
            'throughput': self.total_vehicles_processed,
            'current_phase': self.current_phase.name,
            'phase_timer': self.phase_timer
        }
    
    def reset(self):
        """Reset intersection to initial state."""
        self.current_phase = Phase.NS_GREEN
        self.phase_timer = 0
        self.total_vehicles_generated = 0
        self.total_vehicles_processed = 0
        self.total_waiting_time = 0
        self.total_delay = 0
        self.vehicles_in_system = {}
        self.completed_vehicles = []
        self.throughput_history = []