"""
Configuration parameters for Adaptive Traffic Signal RL environment and training.
"""

import os

# --- Environment Parameters ---
MAX_STEPS = 600             # Episode duration (seconds)
ARRIVAL_RATES = {           # Vehicle spawn probabilities per second
    'N': 0.35,
    'S': 0.35,
    'E': 0.50,
    'W': 0.50
}
DEPARTURE_RATE = 2          # Vehicle clearance rate per green second
YELLOW_DURATION = 2         # Yellow transition interval (seconds)
FIXED_TIMER_INTERVAL = 30   # Baseline fixed signal duration (seconds)

# --- RL Agent Hyperparameters ---
STATE_DIM = 19              # SUMO state dimension for single-intersection
ACTION_DIM = 2              # Discrete actions: 0 (Keep Phase), 1 (Switch Phase)
HIDDEN_DIM = 64             # Neural network hidden layer dimension
LEARNING_RATE = 5e-4        # Adam optimizer learning rate
GAMMA = 0.99                # Discount factor for future rewards
BATCH_SIZE = 128            # Experience replay minibatch size
REPLAY_CAPACITY = 50000     # Replay buffer maximum capacity
MIN_REPLAY_SIZE = 1000      # Minimum replay transitions before training starts

# SUMO Environment configuration
os.environ['SUMO_HOME'] = os.environ.get(
    'SUMO_HOME', 
    '/home/prateek/.local/lib/python3.10/site-packages/sumo'
)

# Exploration Parameters
EPSILON_START = 1.0         # Initial exploration rate
EPSILON_DECAY = 0.995       # Multiplicative decay rate per episode
EPSILON_MIN = 0.01          # Minimum exploration rate floor

# --- Training Parameters ---
NUM_EPISODES = 800          # Total training episodes
TARGET_UPDATE_FREQ = 5      # Target network sync frequency (episodes)
SAVE_FREQ = 50              # Checkpoint saving frequency (episodes)
CHECKPOINT_PATH = "checkpoints/latest.pth"
