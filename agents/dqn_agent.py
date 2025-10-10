import tensorflow as tf
import numpy as np
import random
from collections import deque
from typing import Tuple, List

class DQNAgent:
    """
    Deep Q-Network agent for traffic signal control.
    Uses experience replay and target network for stable learning.
    """
    
    def __init__(self, state_size: int, action_size: int, config: dict = None):
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters
        self.config = config or {
            'learning_rate': 0.001,
            'gamma': 0.95,
            'epsilon': 1.0,
            'epsilon_min': 0.01,
            'epsilon_decay': 0.995,
            'batch_size': 32,
            'memory_size': 10000,
            'target_update_freq': 100
        }
        
        # Experience replay memory
        self.memory = deque(maxlen=self.config['memory_size'])
        
        # Neural networks
        self.q_network = self._build_model()
        self.target_network = self._build_model()
        self.update_target_network()
        
        # Training variables
        self.epsilon = self.config['epsilon']
        self.step_count = 0
        
    def _build_model(self) -> tf.keras.Model:
        """Build the neural network model."""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(128, activation='relu', input_shape=(self.state_size,)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(self.action_size, activation='linear')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='mse'
        )
        
        return model
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                 next_state: np.ndarray, done: bool):
        """Store experience in replay memory."""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """Choose action using epsilon-greedy policy."""
        if training and np.random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        q_values = self.q_network.predict(state.reshape(1, -1), verbose=0)
        return np.argmax(q_values[0])
    
    def replay(self) -> float:
        """Train the model on a batch of experiences."""
        if len(self.memory) < self.config['batch_size']:
            return 0.0
        
        batch = random.sample(self.memory, self.config['batch_size'])
        states = np.array([e[0] for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([e[3] for e in batch])
        dones = np.array([e[4] for e in batch])
        
        # Current Q values
        current_q_values = self.q_network.predict(states, verbose=0)
        
        # Next Q values from target network
        next_q_values = self.target_network.predict(next_states, verbose=0)
        
        # Calculate target Q values
        target_q_values = current_q_values.copy()
        
        for i in range(self.config['batch_size']):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                target_q_values[i][actions[i]] = rewards[i] + \
                    self.config['gamma'] * np.max(next_q_values[i])
        
        # Train the model
        history = self.q_network.fit(
            states, target_q_values,
            batch_size=self.config['batch_size'],
            epochs=1,
            verbose=0
        )
        
        # Decay epsilon
        if self.epsilon > self.config['epsilon_min']:
            self.epsilon *= self.config['epsilon_decay']
        
        # Update target network periodically
        self.step_count += 1
        if self.step_count % self.config['target_update_freq'] == 0:
            self.update_target_network()
        
        return history.history['loss'][0]
    
    def update_target_network(self):
        """Copy weights from main network to target network."""
        self.target_network.set_weights(self.q_network.get_weights())
    
    def save(self, filepath: str):
        """Save the trained model."""
        self.q_network.save(filepath)
    
    def load(self, filepath: str):
        """Load a trained model."""
        self.q_network = tf.keras.models.load_model(filepath)
        self.update_target_network()
        self.epsilon = self.config['epsilon_min']  # Use trained model


class PPOAgent:
    """
    Proximal Policy Optimization agent for comparison.
    Simplified implementation for traffic signal control.
    """
    
    def __init__(self, state_size: int, action_size: int, config: dict = None):
        self.state_size = state_size
        self.action_size = action_size
        
        self.config = config or {
            'learning_rate': 0.0003,
            'gamma': 0.99,
            'clip_ratio': 0.2,
            'epochs': 10,
            'batch_size': 64
        }
        
        # Build actor and critic networks
        self.actor = self._build_actor()
        self.critic = self._build_critic()
        
        # Storage for trajectory
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        
    def _build_actor(self) -> tf.keras.Model:
        """Build actor network (policy)."""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', input_shape=(self.state_size,)),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(self.action_size, activation='softmax')
        ])
        
        model.compile(optimizer=tf.keras.optimizers.Adam(
            learning_rate=self.config['learning_rate']
        ))
        
        return model
    
    def _build_critic(self) -> tf.keras.Model:
        """Build critic network (value function)."""
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', input_shape=(self.state_size,)),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(1)
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config['learning_rate']),
            loss='mse'
        )
        
        return model
    
    def act(self, state: np.ndarray, training: bool = True) -> Tuple[int, float, float]:
        """Choose action and return action, log_prob, and value."""
        state = state.reshape(1, -1)
        
        # Get action probabilities and value
        action_probs = self.actor.predict(state, verbose=0)[0]
        value = self.critic.predict(state, verbose=0)[0][0]
        
        # Sample action
        action = np.random.choice(self.action_size, p=action_probs)
        log_prob = np.log(action_probs[action] + 1e-8)
        
        return action, log_prob, value
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                 log_prob: float, value: float):
        """Store experience."""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
    
    def update(self):
        """Update policy using PPO algorithm."""
        if len(self.states) == 0:
            return
        
        # Convert to numpy arrays
        states = np.array(self.states)
        actions = np.array(self.actions)
        rewards = np.array(self.rewards)
        old_log_probs = np.array(self.log_probs)
        values = np.array(self.values)
        
        # Calculate advantages and returns
        advantages, returns = self._calculate_advantages(rewards, values)
        
        # Normalize advantages
        advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        
        # Update networks
        for _ in range(self.config['epochs']):
            self._update_actor(states, actions, advantages, old_log_probs)
            self._update_critic(states, returns)
        
        # Clear trajectory
        self.clear_memory()
    
    def _calculate_advantages(self, rewards: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate advantages using GAE."""
        advantages = np.zeros_like(rewards)
        returns = np.zeros_like(rewards)
        
        # Calculate returns
        running_return = 0
        for t in reversed(range(len(rewards))):
            running_return = rewards[t] + self.config['gamma'] * running_return
            returns[t] = running_return
        
        # Calculate advantages
        advantages = returns - values
        
        return advantages, returns
    
    def _update_actor(self, states: np.ndarray, actions: np.ndarray, 
                     advantages: np.ndarray, old_log_probs: np.ndarray):
        """Update actor network."""
        with tf.GradientTape() as tape:
            # Get current action probabilities
            action_probs = self.actor(states)
            
            # Calculate new log probabilities
            indices = tf.stack([tf.range(len(actions)), actions], axis=1)
            new_log_probs = tf.math.log(tf.gather_nd(action_probs, indices) + 1e-8)
            
            # Calculate ratio
            ratio = tf.exp(new_log_probs - old_log_probs)
            
            # Calculate clipped objective
            clipped_ratio = tf.clip_by_value(
                ratio, 1 - self.config['clip_ratio'], 1 + self.config['clip_ratio']
            )
            
            # PPO loss
            loss = -tf.reduce_mean(tf.minimum(
                ratio * advantages,
                clipped_ratio * advantages
            ))
        
        # Apply gradients
        gradients = tape.gradient(loss, self.actor.trainable_variables)
        self.actor.optimizer.apply_gradients(zip(gradients, self.actor.trainable_variables))
    
    def _update_critic(self, states: np.ndarray, returns: np.ndarray):
        """Update critic network."""
        self.critic.fit(states, returns, epochs=1, verbose=0)
    
    def clear_memory(self):
        """Clear stored trajectory."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
    
    def save(self, filepath: str):
        """Save the trained models."""
        self.actor.save(f"{filepath}_actor")
        self.critic.save(f"{filepath}_critic")
    
    def load(self, filepath: str):
        """Load trained models."""
        self.actor = tf.keras.models.load_model(f"{filepath}_actor")
        self.critic = tf.keras.models.load_model(f"{filepath}_critic")


class A2CAgent:
    """
    Advantage Actor-Critic agent for comparison.
    Simplified implementation for traffic signal control.
    """
    
    def __init__(self, state_size: int, action_size: int, config: dict = None):
        self.state_size = state_size
        self.action_size = action_size
        
        self.config = config or {
            'learning_rate': 0.001,
            'gamma': 0.99,
            'value_loss_coef': 0.5,
            'entropy_coef': 0.01
        }
        
        # Build combined actor-critic network
        self.model = self._build_model()
        
    def _build_model(self) -> tf.keras.Model:
        """Build actor-critic network."""
        inputs = tf.keras.layers.Input(shape=(self.state_size,))
        
        # Shared layers
        x = tf.keras.layers.Dense(64, activation='relu')(inputs)
        x = tf.keras.layers.Dense(64, activation='relu')(x)
        
        # Actor head (policy)
        actor_output = tf.keras.layers.Dense(self.action_size, activation='softmax', name='actor')(x)
        
        # Critic head (value)
        critic_output = tf.keras.layers.Dense(1, name='critic')(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=[actor_output, critic_output])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config['learning_rate'])
        )
        
        return model
    
    def act(self, state: np.ndarray) -> Tuple[int, float]:
        """Choose action and return action and value."""
        state = state.reshape(1, -1)
        
        action_probs, value = self.model.predict(state, verbose=0)
        action_probs = action_probs[0]
        value = value[0][0]
        
        # Sample action
        action = np.random.choice(self.action_size, p=action_probs)
        
        return action, value
    
    def train_step(self, state: np.ndarray, action: int, reward: float, 
                   next_state: np.ndarray, done: bool) -> float:
        """Perform one training step."""
        state = state.reshape(1, -1)
        next_state = next_state.reshape(1, -1)
        
        with tf.GradientTape() as tape:
            # Get current predictions
            action_probs, value = self.model(state)
            
            # Calculate target value
            if done:
                target_value = reward
            else:
                _, next_value = self.model(next_state)
                target_value = reward + self.config['gamma'] * next_value[0][0]
            
            # Calculate advantage
            advantage = target_value - value[0][0]
            
            # Actor loss (policy gradient)
            action_prob = action_probs[0][action]
            actor_loss = -tf.math.log(action_prob + 1e-8) * advantage
            
            # Critic loss (value function)
            critic_loss = tf.square(target_value - value[0][0])
            
            # Entropy loss (for exploration)
            entropy = -tf.reduce_sum(action_probs[0] * tf.math.log(action_probs[0] + 1e-8))
            
            # Total loss
            total_loss = (actor_loss + 
                         self.config['value_loss_coef'] * critic_loss - 
                         self.config['entropy_coef'] * entropy)
        
        # Apply gradients
        gradients = tape.gradient(total_loss, self.model.trainable_variables)
        self.model.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        return float(total_loss)
    
    def save(self, filepath: str):
        """Save the trained model."""
        self.model.save(filepath)
    
    def load(self, filepath: str):
        """Load a trained model."""
        self.model = tf.keras.models.load_model(filepath)