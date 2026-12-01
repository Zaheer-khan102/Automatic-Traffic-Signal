import torch
import torch.nn as nn
import config

class TrafficDQN(nn.Module):
    """
    Deep Q-Network for Traffic Signal Control.
    State Input: 11-dimensional vector (Queues, Density, Current Phase, Duration)
    Action Output: 2 Q-values [Q(Keep Phase), Q(Switch Phase)]
    """
    def __init__(self, state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM, hidden_dim=config.HIDDEN_DIM):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.network(x)

if __name__ == "__main__":
    model = TrafficDQN()
    test_input = torch.randn(1, config.STATE_DIM)
    output = model(test_input)
    print("DQN Output Shape:", output.shape)
    print("Q-values:", output)
