"""Render a greedy episode of the trained agent to docs/demo.gif.

Usage: python render_demo.py
Requires pillow (pip install pillow).
"""
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from rl.agent import DQNAgent
from rl.snake_env import SnakeEnv

CELL = 14
PADDING = 8
GRID = 24
SIZE = GRID * CELL + PADDING * 2

BACKGROUND = (13, 17, 23)
GRID_LINE = (30, 36, 46)
BODY = (46, 160, 67)
BODY_DARK = (35, 120, 52)
HEAD = (88, 230, 110)
FOOD = (230, 70, 70)


def draw_frame(env):
    image = Image.new('RGB', (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(image)

    for cell in range(GRID + 1):
        pos = PADDING + cell * CELL
        draw.line([(pos, PADDING), (pos, SIZE - PADDING)], fill=GRID_LINE)
        draw.line([(PADDING, pos), (SIZE - PADDING, pos)], fill=GRID_LINE)

    if env.food is not None:
        fx, fy = env.food
        x0 = PADDING + fx * CELL + 2
        y0 = PADDING + fy * CELL + 2
        draw.ellipse([x0, y0, x0 + CELL - 4, y0 + CELL - 4], fill=FOOD)

    length = len(env.snake)
    for index, (x, y) in enumerate(env.snake):
        x0 = PADDING + x * CELL + 1
        y0 = PADDING + y * CELL + 1
        if index == 0:
            color = HEAD
        else:
            blend = index / max(1, length)
            color = tuple(int(BODY[c] + (BODY_DARK[c] - BODY[c]) * blend) for c in range(3))
        draw.rectangle([x0, y0, x0 + CELL - 2, y0 + CELL - 2], fill=color)

    return image


def main():
    checkpoint_path = Path(__file__).parent / 'rl' / 'checkpoints' / 'snake_dqn.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    agent = DQNAgent(device='cpu')
    agent.load_model_state(checkpoint['model_state'])
    agent.online_network.eval()

    env = SnakeEnv()
    observation = env.reset()

    frames = []
    steps = 0
    target_score = 60
    while steps < 20_000:
        action = agent.act(observation, 0.0)
        observation, reward, terminated, truncated, info = env.step(action)
        steps += 1
        if steps % 4 == 0 or info['reason'] == 'food':
            frames.append(draw_frame(env))
        if info['score'] >= target_score or terminated or truncated:
            break

    if len(frames) > 260:
        stride = len(frames) / 260
        frames = [frames[int(i * stride)] for i in range(260)]

    out = Path(__file__).parent / 'docs' / 'demo.gif'
    out.parent.mkdir(exist_ok=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
        optimize=True,
    )
    print(f'wrote {out} with {len(frames)} frames, episode score {info["score"]}')
    print(f'file size: {out.stat().st_size / 1024 / 1024:.1f} MB')


if __name__ == '__main__':
    main()
