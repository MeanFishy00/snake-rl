import torch
from torch import nn


class SnakeMLP(nn.Module):
    def __init__(self, input_dim=20, hidden=128, n_actions=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, observations):
        return self.network(observations)
