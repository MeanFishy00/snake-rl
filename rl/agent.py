import numpy as np
import torch
from torch import nn

from .model import SnakeMLP


class ReplayBuffer:
    def __init__(self, capacity, observation_shape, seed=None):
        self.capacity = capacity
        self.states = np.zeros((capacity, *observation_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *observation_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, terminated):
        index = self.position % self.capacity
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.terminated[index] = float(terminated)
        self.position += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.terminated[indices],
        )

    def __len__(self):
        return self.size

    def save(self, path):
        np.savez(
            path,
            states=self.states[: self.size],
            next_states=self.next_states[: self.size],
            actions=self.actions[: self.size],
            rewards=self.rewards[: self.size],
            terminated=self.terminated[: self.size],
            position=np.array([self.position]),
        )

    def load(self, path):
        data = np.load(path)
        count = len(data['actions'])
        if count == 0 or count > self.capacity:
            return
        if data['states'].shape[1:] != self.states.shape[1:]:
            return
        self.states[:count] = data['states']
        self.next_states[:count] = data['next_states']
        self.actions[:count] = data['actions']
        self.rewards[:count] = data['rewards']
        self.terminated[:count] = data['terminated']
        self.size = count
        self.position = int(data['position'][0]) if 'position' in data else count


class DQNAgent:
    def __init__(
        self,
        grid_size=24,
        learning_rate=3e-4,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=256,
        target_update_every=500,
        seed=None,
        device=None,
    ):
        if device in (None, 'auto'):
            self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.learn_steps = 0
        self.rng = np.random.default_rng(seed)

        observation_shape = (20,)
        self.online_network = SnakeMLP(input_dim=20).to(self.device)
        self.target_network = SnakeMLP(input_dim=20).to(self.device)
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(self.online_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_size, observation_shape, seed=seed)

    def act(self, observation, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, 3))

        with torch.no_grad():
            state = torch.from_numpy(observation).unsqueeze(0).float().div(255.0).to(self.device)
            q_values = self.online_network(state)
            return int(q_values.argmax(dim=1).item())

    def remember(self, state, action, reward, next_state, terminated):
        self.replay_buffer.add(state, action, reward, next_state, terminated)

    def learn(self):
        if len(self.replay_buffer) < self.batch_size:
            return None

        states_np, actions_np, rewards_np, next_states_np, terminated_np = self.replay_buffer.sample(
            self.batch_size
        )

        states = torch.from_numpy(states_np).to(self.device).float().div_(255.0)
        actions = torch.from_numpy(actions_np).to(self.device)
        rewards = torch.from_numpy(rewards_np).to(self.device)
        next_states = torch.from_numpy(next_states_np).to(self.device).float().div_(255.0)
        terminated = torch.from_numpy(terminated_np).to(self.device)

        current_q_values = self.online_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.online_network(next_states).argmax(dim=1, keepdim=True)
            next_q_values = self.target_network(next_states).gather(1, next_actions).squeeze(1)
            target_q_values = rewards + (1.0 - terminated) * self.gamma * next_q_values

        loss = nn.functional.smooth_l1_loss(current_q_values, target_q_values)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_every == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())

        return float(loss.item())

    def load_model_state(self, state_dict):
        self.online_network.load_state_dict(state_dict)
        self.target_network.load_state_dict(state_dict)
