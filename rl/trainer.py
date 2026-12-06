import threading
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .agent import DQNAgent
from .snake_env import SnakeEnv


class SnakeTrainer:
    def __init__(self, grid_size=24, checkpoint_path=None, load_checkpoint=True, device=None):
        self.grid_size = grid_size
        self.env = SnakeEnv(grid_size=grid_size)
        self.agent = DQNAgent(grid_size=grid_size, target_update_every=1_000, device=device)
        self.observation = self.env.reset()
        self.lock = threading.RLock()
        self.rng = np.random.default_rng()

        self.running = False
        self.speed = 45
        self.total_steps = 0
        self.completed_episodes = 0
        self.episode_reward = 0.0
        self.recent_scores = deque(maxlen=100)
        self.recent_losses = deque(maxlen=100)
        self.best_score = 0
        self.pending_reset = False
        self.last_reason = 'ready'

        self.epsilon_start = 1.0
        self.epsilon_end = 0.01
        self.epsilon_decay_steps = 100_000
        self.warmup_steps = 1_000
        self.train_every = 4
        self.checkpoint_interval = 50

        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else Path(
            __file__).parent / 'checkpoints' / 'snake_dqn.pt'
        if load_checkpoint:
            self.load_checkpoint()

    @property
    def epsilon(self):
        progress = min(1.0, self.total_steps / self.epsilon_decay_steps)
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * (1.0 - progress)

    def set_running(self, running):
        with self.lock:
            self.running = bool(running)

    def set_speed(self, speed):
        with self.lock:
            self.speed = max(1, min(1000, int(speed)))

    def reset_episode(self):
        with self.lock:
            self.observation = self.env.reset()
            self.episode_reward = 0.0
            self.pending_reset = False
            self.last_reason = 'restarted'
            return self.snapshot(event='restarted')

    def exploration_action(self):
        if self.rng.random() < 0.1:
            return int(self.rng.integers(0, self.env.action_space_n))

        valid_actions = self.env.safe_actions()
        if not valid_actions:
            return int(self.rng.integers(0, self.env.action_space_n))

        if self.env.food is None:
            return int(self.rng.choice(valid_actions))

        head_x, head_y = self.env.snake[0]
        distance_before = abs(head_x - self.env.food[0]) + abs(head_y - self.env.food[1])
        closer_actions = []

        for action in valid_actions:
            next_x, next_y = self.env.next_head_for_action(action)
            distance_after = abs(next_x - self.env.food[0]) + abs(next_y - self.env.food[1])
            if distance_after < distance_before:
                closer_actions.append(action)

        if closer_actions and self.rng.random() < 0.6:
            return int(self.rng.choice(closer_actions))

        return int(self.rng.choice(valid_actions))

    def step(self):
        with self.lock:
            if self.pending_reset:
                self.observation = self.env.reset()
                self.episode_reward = 0.0
                self.pending_reset = False

            epsilon = self.epsilon
            if self.rng.random() < epsilon:
                action = self.exploration_action()
            else:
                action = self.agent.act(self.observation, 0.0)
            next_observation, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            self.agent.remember(
                self.observation,
                action,
                reward,
                next_observation,
                terminated,
            )

            self.total_steps += 1
            if (
                self.total_steps >= self.warmup_steps
                and self.total_steps % self.train_every == 0
            ):
                loss = self.agent.learn()
                if loss is not None:
                    self.recent_losses.append(loss)

            self.episode_reward += reward
            self.last_reason = info['reason']
            event = 'food' if info['reason'] == 'food' else None

            if done:
                score = int(info['score'])
                self.recent_scores.append(score)
                self.best_score = max(self.best_score, score)
                self.completed_episodes += 1
                self.pending_reset = True
                event = info['reason']

                if self.completed_episodes % self.checkpoint_interval == 0:
                    self.save_checkpoint()
            else:
                self.observation = next_observation

            return self.snapshot(event=event)

    def snapshot(self, event=None):
        with self.lock:
            average_score = (
                sum(self.recent_scores) / len(self.recent_scores) if self.recent_scores else 0.0
            )
            average_loss = (
                sum(self.recent_losses) / len(self.recent_losses) if self.recent_losses else 0.0
            )

            return {
                'type': 'state',
                'running': self.running,
                'grid_size': self.grid_size,
                'snake': [{'x': x, 'y': y} for x, y in self.env.snake],
                'food': (
                    {'x': self.env.food[0], 'y': self.env.food[1]}
                    if self.env.food is not None
                    else None
                ),
                'direction': self.env.direction,
                'score': self.env.score,
                'episode_reward': round(self.episode_reward, 2),
                'steps_since_food': self.env.steps_since_food,
                'completed_episodes': self.completed_episodes,
                'total_steps': self.total_steps,
                'epsilon': self.epsilon,
                'average_score': average_score,
                'best_score': self.best_score,
                'average_loss': average_loss,
                'recent_scores': list(self.recent_scores),
                'memory_size': len(self.agent.replay_buffer),
                'speed': self.speed,
                'device': str(self.agent.device),
                'event': event,
                'last_reason': self.last_reason,
            }

    def save_checkpoint(self):
        with self.lock:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                'model_state': self.agent.online_network.state_dict(),
                'total_steps': self.total_steps,
                'completed_episodes': self.completed_episodes,
                'best_score': self.best_score,
                'recent_scores': list(self.recent_scores),
                'grid_size': self.grid_size,
            }
            torch.save(checkpoint, self.checkpoint_path)
            buffer_path = self.checkpoint_path.with_suffix('.buffer.npz')
            self.agent.replay_buffer.save(buffer_path)

    def load_checkpoint(self):
        if not self.checkpoint_path.exists():
            return

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.agent.device,
                weights_only=True,
            )
            if checkpoint.get('grid_size') != self.grid_size:
                return

            self.agent.load_model_state(checkpoint['model_state'])
            self.total_steps = int(checkpoint.get('total_steps', 0))
            self.completed_episodes = int(checkpoint.get('completed_episodes', 0))
            self.best_score = int(checkpoint.get('best_score', 0))
            self.recent_scores.extend(checkpoint.get('recent_scores', [])[-100:])
            buffer_path = self.checkpoint_path.with_suffix('.buffer.npz')
            if buffer_path.exists():
                try:
                    self.agent.replay_buffer.load(buffer_path)
                except Exception as exc:
                    print(f'Could not load replay buffer: {exc}')
            self.last_reason = 'checkpoint loaded'
        except Exception as exc:
            print(f'Could not load checkpoint: {exc}')
