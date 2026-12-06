import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .agent import DQNAgent
from .snake_env import SnakeEnv


def evaluate(checkpoint_path, episodes=5, grid_size=24, device='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    agent = DQNAgent(grid_size=grid_size, device=device)
    agent.load_model_state(checkpoint['model_state'])
    agent.online_network.eval()

    env = SnakeEnv(grid_size=grid_size)
    scores = []
    reasons = Counter()
    action_counts = Counter()
    loopiness = []

    for episode in range(episodes):
        observation = env.reset()
        done = False
        positions = []
        steps = 0

        while not done and steps < 20_000:
            positions.append(env.snake[0])
            action = agent.act(observation, 0.0)
            action_counts[action] += 1
            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1

        scores.append(int(info['score']))
        reasons[info['reason']] += 1
        unique_ratio = len(set(positions)) / max(1, len(positions))
        loopiness.append(unique_ratio)
        print(
            f'episode {episode + 1}: score={info["score"]} steps={steps} '
            f'reason={info["reason"]} unique_positions={unique_ratio:.2f}'
        )

    print()
    print(f'checkpoint: {checkpoint_path}')
    print(f'trained steps: {checkpoint.get("total_steps", "?")}')
    print(f'episodes: {episodes}')
    print(f'avg score: {np.mean(scores):.2f}  max: {max(scores)}  min: {min(scores)}')
    print(f'outcomes: {dict(reasons)}')
    print(f'actions (straight/left/right): '
          f'{action_counts[0]}/{action_counts[1]}/{action_counts[2]}')
    print(f'mean unique-position ratio: {np.mean(loopiness):.2f} '
          f'(low means looping in place)')


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else str(
        Path(__file__).parent / 'checkpoints' / 'snake_dqn.pt'
    )
    evaluate(path)
