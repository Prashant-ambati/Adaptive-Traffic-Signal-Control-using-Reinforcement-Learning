"""
Traffic pattern generation for realistic simulation scenarios.
Provides various traffic patterns including rush hour, events, and incidents.
"""

import numpy as np
import random
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import json


class TrafficPattern(Enum):
    """Different traffic pattern types."""
    NORMAL = "normal"
    RUSH_HOUR = "rush_hour"
    EVENT = "event"
    INCIDENT = "incident"
    WEEKEND = "weekend"
    NIGHT = "night"


@dataclass
class TrafficScenario:
    """Traffic scenario configuration."""
    name: str
    pattern: TrafficPattern
    duration: int  # in simulation steps
    base_flow_rates: Dict[str, float]  # vehicles per second per direction
    flow_multipliers: Dict[str, float]  # multipliers for each direction
    variability: float = 0.2  # random variation factor
    description: str = ""


class TrafficGenerator:
    """
    Generates realistic traffic patterns for intersection simulation.
    Supports multiple scenarios and dynamic traffic conditions.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or self._get_default_config()
        self.current_scenario = None
        self.scenario_timer = 0
        self.time_of_day = 0  # 0-23 hours
        
        # Traffic history for pattern learning
        self.traffic_history = []
        
        # Predefined scenarios
        self.scenarios = self._create_scenarios()
        
    def _get_default_config(self) -> Dict:
        """Get default traffic generation configuration."""
        return {
            'base_flow_rates': {
                'north': 0.3,
                'south': 0.3,
                'east': 0.25,
                'west': 0.25
            },
            'time_scale': 150,  # steps per hour
            'variability': 0.2,
            'incident_probability': 0.001,  # per step
            'event_probability': 0.0001,   # per step
            'seasonal_factor': 1.0,
            'weather_factor': 1.0
        }
    
    def _create_scenarios(self) -> Dict[str, TrafficScenario]:
        """Create predefined traffic scenarios."""
        scenarios = {}
        
        # Normal traffic
        scenarios['normal'] = TrafficScenario(
            name="Normal Traffic",
            pattern=TrafficPattern.NORMAL,
            duration=3600,  # 1 hour
            base_flow_rates=self.config['base_flow_rates'].copy(),
            flow_multipliers={'north': 1.0, 'south': 1.0, 'east': 1.0, 'west': 1.0},
            description="Regular traffic flow with normal patterns"
        )
        
        # Morning rush hour
        scenarios['morning_rush'] = TrafficScenario(
            name="Morning Rush Hour",
            pattern=TrafficPattern.RUSH_HOUR,
            duration=7200,  # 2 hours
            base_flow_rates=self.config['base_flow_rates'].copy(),
            flow_multipliers={'north': 1.8, 'south': 0.6, 'east': 1.4, 'west': 1.2},
            variability=0.3,
            description="Heavy inbound traffic during morning commute"
        )
        
        # Evening rush hour
        scenarios['evening_rush'] = TrafficScenario(
            name="Evening Rush Hour",
            pattern=TrafficPattern.RUSH_HOUR,
            duration=7200,  # 2 hours
            base_flow_rates=self.config['base_flow_rates'].copy(),
            flow_multipliers={'north': 0.6, 'south': 1.8, 'east': 1.2, 'west': 1.4},
            variability=0.3,
            description="Heavy outbound traffic during evening commute"
        )
        
        # Special event
        scenarios['event'] = TrafficScenario(
            name="Special Event",
            pattern=TrafficPattern.EVENT,
            duration=5400,  # 1.5 hours
            base_flow_rates=self.config['base_flow_rates'].copy(),
            flow_multipliers={'north': 2.5, 'south': 0.4, 'east': 2.0, 'west': 0.5},
            variability=0.4,
            description="Traffic surge due to special event"
        )
        
        # Traffic incident
        scenarios['incident'] = TrafficScenario(
            name="Traffic Incident",
            pattern=TrafficPattern.INCIDENT,
            duration=1800,  # 30 minutes
            base_flow_rates=self.config['base_flow_rates'].copy(),
            flow_multipliers={'north': 0.3, 'south': 1.0, 'east': 1.5, 'west': 1.2},
            variability=0.5,
            description="Reduced capacity due to traffic incident"
        )
        
        # Weekend traffic
        scenarios['weekend'] = TrafficScenario(
            name="Weekend Traffic",
            pattern=TrafficPattern.WEEKEND,
            duration=10800,  # 3 hours
            base_flow_rates={k: v * 0.7 for k, v in self.config['base_flow_rates'].items()},
            flow_multipliers={'north': 1.1, 'south': 1.1, 'east': 0.9, 'west': 0.9},
            variability=0.15,
            description="Lighter weekend traffic with different patterns"
        )
        
        # Night traffic
        scenarios['night'] = TrafficScenario(
            name="Night Traffic",
            pattern=TrafficPattern.NIGHT,
            duration=21600,  # 6 hours
            base_flow_rates={k: v * 0.2 for k, v in self.config['base_flow_rates'].items()},
            flow_multipliers={'north': 1.0, 'south': 1.0, 'east': 1.0, 'west': 1.0},
            variability=0.1,
            description="Very light night traffic"
        )
        
        return scenarios
    
    def set_scenario(self, scenario_name: str):
        """Set the current traffic scenario."""
        if scenario_name in self.scenarios:
            self.current_scenario = self.scenarios[scenario_name]
            self.scenario_timer = 0
            print(f"Traffic scenario set to: {self.current_scenario.name}")
        else:
            raise ValueError(f"Unknown scenario: {scenario_name}")
    
    def get_current_flow_rates(self, current_time: int) -> Dict[str, float]:
        """
        Get current traffic flow rates based on scenario and time.
        
        Args:
            current_time: Current simulation time step
            
        Returns:
            Dictionary with flow rates for each direction
        """
        if not self.current_scenario:
            self.set_scenario('normal')
        
        # Update time of day
        self.time_of_day = (current_time // self.config['time_scale']) % 24
        
        # Base flow rates from scenario
        flow_rates = {}
        for direction in ['north', 'south', 'east', 'west']:
            base_rate = self.current_scenario.base_flow_rates[direction]
            multiplier = self.current_scenario.flow_multipliers[direction]
            
            # Apply time-of-day variations
            time_factor = self._get_time_factor(self.time_of_day)
            
            # Apply scenario-specific patterns
            pattern_factor = self._get_pattern_factor(current_time)
            
            # Add random variability
            variability = self.current_scenario.variability
            random_factor = 1.0 + random.uniform(-variability, variability)
            
            # Calculate final flow rate
            final_rate = (base_rate * multiplier * time_factor * 
                         pattern_factor * random_factor *
                         self.config['seasonal_factor'] * 
                         self.config['weather_factor'])
            
            flow_rates[direction] = max(0.01, final_rate)  # Minimum flow rate
        
        # Update scenario timer
        self.scenario_timer += 1
        
        # Check if scenario should change
        if self.scenario_timer >= self.current_scenario.duration:
            self._transition_scenario()
        
        return flow_rates
    
    def _get_time_factor(self, hour: int) -> float:
        """Get traffic multiplier based on time of day."""
        # Define hourly traffic patterns (24-hour cycle)
        hourly_factors = [
            0.2,  # 0:00 - Very low
            0.15, # 1:00 - Lowest
            0.1,  # 2:00 - Minimal
            0.1,  # 3:00 - Minimal
            0.15, # 4:00 - Very low
            0.3,  # 5:00 - Early morning
            0.6,  # 6:00 - Morning buildup
            1.2,  # 7:00 - Morning rush
            1.5,  # 8:00 - Peak morning
            1.0,  # 9:00 - Post-rush
            0.8,  # 10:00 - Mid-morning
            0.9,  # 11:00 - Late morning
            1.0,  # 12:00 - Lunch time
            0.9,  # 13:00 - Early afternoon
            0.8,  # 14:00 - Mid-afternoon
            0.9,  # 15:00 - Late afternoon
            1.1,  # 16:00 - Pre-rush
            1.4,  # 17:00 - Evening rush
            1.3,  # 18:00 - Peak evening
            1.0,  # 19:00 - Post-rush
            0.8,  # 20:00 - Evening
            0.6,  # 21:00 - Late evening
            0.4,  # 22:00 - Night
            0.3   # 23:00 - Late night
        ]
        
        return hourly_factors[hour % 24]
    
    def _get_pattern_factor(self, current_time: int) -> float:
        """Get pattern-specific traffic factor."""
        if not self.current_scenario:
            return 1.0
        
        pattern = self.current_scenario.pattern
        progress = self.scenario_timer / self.current_scenario.duration
        
        if pattern == TrafficPattern.RUSH_HOUR:
            # Bell curve for rush hour
            return 0.5 + 1.5 * np.exp(-((progress - 0.5) * 4) ** 2)
        
        elif pattern == TrafficPattern.EVENT:
            # Sharp peak at beginning, gradual decline
            if progress < 0.3:
                return 1.0 + 2.0 * (progress / 0.3)
            else:
                return 3.0 * np.exp(-3 * (progress - 0.3))
        
        elif pattern == TrafficPattern.INCIDENT:
            # Sudden drop, gradual recovery
            if progress < 0.1:
                return 1.0 - 0.7 * (progress / 0.1)
            else:
                return 0.3 + 0.7 * ((progress - 0.1) / 0.9)
        
        elif pattern == TrafficPattern.WEEKEND:
            # More uniform with slight midday peak
            return 0.8 + 0.4 * np.sin(progress * np.pi)
        
        elif pattern == TrafficPattern.NIGHT:
            # Very low, mostly uniform
            return 0.8 + 0.4 * random.random()
        
        else:  # NORMAL
            return 1.0
    
    def _transition_scenario(self):
        """Transition to next appropriate scenario."""
        current_pattern = self.current_scenario.pattern
        
        # Simple state machine for scenario transitions
        if current_pattern == TrafficPattern.NORMAL:
            # Random chance of incident or event
            if random.random() < self.config['incident_probability'] * 1000:
                self.set_scenario('incident')
            elif random.random() < self.config['event_probability'] * 1000:
                self.set_scenario('event')
            elif 6 <= self.time_of_day <= 9:
                self.set_scenario('morning_rush')
            elif 16 <= self.time_of_day <= 19:
                self.set_scenario('evening_rush')
            elif self.time_of_day >= 22 or self.time_of_day <= 5:
                self.set_scenario('night')
            else:
                # Continue normal traffic
                self.scenario_timer = 0
        
        elif current_pattern in [TrafficPattern.RUSH_HOUR, TrafficPattern.EVENT, TrafficPattern.INCIDENT]:
            # Return to normal after special scenarios
            self.set_scenario('normal')
        
        elif current_pattern == TrafficPattern.NIGHT:
            if 6 <= self.time_of_day <= 9:
                self.set_scenario('morning_rush')
            else:
                self.set_scenario('normal')
        
        else:
            # Default to normal
            self.set_scenario('normal')
    
    def generate_daily_schedule(self) -> List[Tuple[str, int]]:
        """Generate a full day's traffic scenario schedule."""
        schedule = []
        current_hour = 0
        
        while current_hour < 24:
            if 6 <= current_hour <= 9:
                schedule.append(('morning_rush', 3 * self.config['time_scale']))
                current_hour += 3
            elif 16 <= current_hour <= 19:
                schedule.append(('evening_rush', 3 * self.config['time_scale']))
                current_hour += 3
            elif 22 <= current_hour or current_hour <= 5:
                night_duration = min(8, 24 - current_hour) if current_hour >= 22 else min(6, 6 - current_hour)
                schedule.append(('night', night_duration * self.config['time_scale']))
                current_hour += night_duration
            else:
                schedule.append(('normal', 1 * self.config['time_scale']))
                current_hour += 1
        
        return schedule
    
    def get_scenario_info(self) -> Dict:
        """Get information about current scenario."""
        if not self.current_scenario:
            return {}
        
        return {
            'name': self.current_scenario.name,
            'pattern': self.current_scenario.pattern.value,
            'description': self.current_scenario.description,
            'progress': self.scenario_timer / self.current_scenario.duration,
            'time_remaining': self.current_scenario.duration - self.scenario_timer,
            'time_of_day': self.time_of_day
        }
    
    def save_traffic_data(self, filepath: str):
        """Save traffic generation data for analysis."""
        data = {
            'config': self.config,
            'scenarios': {name: {
                'name': scenario.name,
                'pattern': scenario.pattern.value,
                'duration': scenario.duration,
                'base_flow_rates': scenario.base_flow_rates,
                'flow_multipliers': scenario.flow_multipliers,
                'variability': scenario.variability,
                'description': scenario.description
            } for name, scenario in self.scenarios.items()},
            'traffic_history': self.traffic_history[-1000:]  # Last 1000 entries
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_traffic_data(self, filepath: str):
        """Load traffic generation data."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.config.update(data.get('config', {}))
        self.traffic_history = data.get('traffic_history', [])
        
        # Reconstruct scenarios
        scenarios_data = data.get('scenarios', {})
        for name, scenario_data in scenarios_data.items():
            self.scenarios[name] = TrafficScenario(
                name=scenario_data['name'],
                pattern=TrafficPattern(scenario_data['pattern']),
                duration=scenario_data['duration'],
                base_flow_rates=scenario_data['base_flow_rates'],
                flow_multipliers=scenario_data['flow_multipliers'],
                variability=scenario_data['variability'],
                description=scenario_data['description']
            )


def create_test_scenarios() -> List[Dict]:
    """Create test scenarios for evaluation."""
    test_scenarios = [
        {
            'name': 'Light Traffic Test',
            'duration': 1800,  # 30 minutes
            'flow_rates': {'north': 0.1, 'south': 0.1, 'east': 0.1, 'west': 0.1}
        },
        {
            'name': 'Heavy Traffic Test',
            'duration': 1800,
            'flow_rates': {'north': 0.8, 'south': 0.8, 'east': 0.8, 'west': 0.8}
        },
        {
            'name': 'Unbalanced Traffic Test',
            'duration': 1800,
            'flow_rates': {'north': 0.9, 'south': 0.1, 'east': 0.5, 'west': 0.3}
        },
        {
            'name': 'Variable Traffic Test',
            'duration': 3600,  # 1 hour with changing patterns
            'flow_rates': {'north': 0.4, 'south': 0.4, 'east': 0.4, 'west': 0.4}
        }
    ]
    
    return test_scenarios