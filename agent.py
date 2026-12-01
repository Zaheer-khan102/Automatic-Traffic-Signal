import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model import TrafficDQN
from replay_buffer import ReplayBuffer
import config

class DQNAgent:
    """
    Double DQN Agent for Adaptive Traffic Signal Control.
    Implements experience replay and target network decoupling to eliminate Q-value overestimation bias.
    """
    def __init__(self, state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Dual Q-Network Architecture (Double DQN)
        self.policy_net = TrafficDQN(state_dim, action_dim).to(self.device)
        self.target_net = TrafficDQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.LEARNING_RATE)
        self.criterion = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(capacity=config.REPLAY_CAPACITY)

        self.gamma = config.GAMMA
        self.batch_size = config.BATCH_SIZE
        self.min_memory_size = config.MIN_REPLAY_SIZE

        self.epsilon = config.EPSILON_START
        self.epsilon_decay = config.EPSILON_DECAY
        self.epsilon_min = config.EPSILON_MIN

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return q_values.argmax(dim=1).item()

    def learn(self):
        if len(self.memory) < self.min_memory_size:
            return

        batch = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Current Q-values from policy network
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # Double DQN Target Calculation: Action selected by Policy Net, evaluated by Target Net
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)

        target_q = rewards + (1 - dones) * self.gamma * next_q_values

        loss = self.criterion(current_q.squeeze(1), target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def update_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
