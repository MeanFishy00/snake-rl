# Snake RL: A Double DQN Agent That Learns to Play Snake

A reinforcement learning project where a neural network learns to play Snake
from scratch, trains in minutes on a plain CPU, and streams the whole process
live to your browser. Ships with a pretrained checkpoint that averages over
100 apples per game and reaches 150+ in good episodes.

![Trained agent playing Snake](docs/demo.gif)

## What is in here

- **A playable Snake game** (`index.html`) for humans, with keyboard and touch controls
- **A live training dashboard** (`train.html`) that streams the agent's training
  over WebSockets: the board in real time, epsilon, loss, learning curve,
  and episode statistics
- **A Double DQN trainer** in PyTorch with a replay buffer, target network,
  guided exploration, and checkpointing that survives restarts
- **A pretrained model** so you see competent play within seconds of cloning

![Training dashboard](docs/training-dashboard.png)

## Quickstart

```bash
pip install -r requirements.txt
python train_server.py --port 4173
```

Then open `http://localhost:4173/train.html` to watch the AI train, or
`http://localhost:4173/` to play Snake yourself.

The server starts paused. Press **Start training** in the dashboard. Because a
pretrained checkpoint is included, the snake plays well immediately and keeps
improving as training continues. Training runs on CPU; no GPU is needed or
used by default.

Useful commands:

```bash
python -m rl.evaluate        # pure greedy evaluation of the checkpoint, no randomness
python render_demo.py        # regenerate docs/demo.gif from the current checkpoint
python train_server.py --help
```

## How it works

### Architecture

```
Browser (train.html)  <-- WebSocket, ~20 snapshots/s -->  aiohttp server (train_server.py)
                                                                |
                                                          SnakeTrainer
                                                          /        \
                                                    SnakeEnv    DQNAgent (PyTorch)
```

Python runs the game headlessly at up to several hundred environment steps per
second. The browser is a spectator: it receives compact state snapshots and
renders them, so training speed is independent of the visualization.

### The learning algorithm

Double DQN with:

- Replay buffer of 100,000 transitions (persisted to disk with checkpoints)
- Target network synced every 1,000 learning steps
- Huber loss, Adam (lr 3e-4), batch size 256, gamma 0.99
- Epsilon-greedy exploration decaying from 100% to 1% over the first 100k steps,
  where exploratory moves are biased toward safe, food-directed actions
  (uniform random moves only 10% of the time, enough to keep the buffer
  stocked with examples of what failure looks like)

### Actions and rewards

Actions are relative to the current heading: go straight, turn left, turn right.

| Event                          | Reward |
|--------------------------------|--------|
| Eat food                       | +10    |
| Hit a wall or the snake itself | -10    |
| Every step                     | -0.05  |
| Starvation timeout             | -5 and the episode ends |
| Fill the whole board           | +50 bonus |

### State representation: the interesting part

The agent does not see the board. It sees a 20-dimensional feature vector,
computed fresh each step:

- **Immediate danger** (3): would going straight/left/right kill me right now?
- **Heading** (4): one-hot current direction
- **Food direction** (4): is the food left/right/above/below me
- **Food distance** (1): normalized Manhattan distance
- **Hunger** (1): fraction of the starvation budget already spent
- **Tail distance** (1): how far away my tail is
- **Time-aware open space** (3): for each move, how many cells are reachable
  from there, computed with a flood fill that accounts for the body *moving*.
  A body cell counts as passable if the snake would arrive after that segment
  vacates it. This is what lets the snake avoid entering pockets it cannot
  escape from
- **Tail reachability** (3): for each move, how quickly can I get back to my
  own tail through time-valid space. Chasing your tail is the classic safety
  invariant in Snake, and the network learns to prefer moves that preserve it

The network itself is tiny: 20 inputs, two hidden layers of 128, 3 outputs.

## Results

Evaluated greedily (no exploration noise) with `python -m rl.evaluate`:

| Stage                                    | Average apples | Notes                              |
|------------------------------------------|----------------|------------------------------------|
| Random play                              | ~0.15          | food is too sparse to find by luck |
| First working version (13 features)      | ~24 (plateau)  | could not avoid trapping itself    |
| Current version (20 features, time-aware)| **110+**       | best episodes above 150            |

At 110+ apples the snake fills 20 to 25 percent of the board before dying,
almost always by self-collision in the endgame. Perfect Snake requires
Hamiltonian-cycle style planning, which is beyond what reactive value-based
RL can learn, so this is close to the practical ceiling for the approach.

## Lessons learned (the part worth reading)

This project went through several failure modes that are each instructive:

**Reward shaping can teach the wrong lesson.** The first version paid the snake
for moving closer to food. It learned to circle safely instead of eating,
because safe wandering avoided the large death penalty while real progress was
risky. The fix was boring rewards (food, death, small step cost, terminal
timeout) plus a starvation limit so circling is always a losing strategy.

**Exploration quality matters more than exploration quantity.** Uniform random
play averages 0.15 apples, so early training produced almost no positive
examples. Biasing exploratory moves toward safe food-directed actions filled
the replay buffer with successful trajectories and bootstrapped learning.

**Fancier perception is not always better.** The first agent was a
convolutional network looking at the raw board, the "honest computer vision"
approach. After 50,000+ steps it still scored zero: a CNN has to learn
spatial reasoning from scratch, which takes enormous amounts of data, and on
a GPU shared with a gaming session each training update was slow. The
handcrafted feature vector reached a greedy average of 30 apples in 14 seconds
of CPU training. Feature engineering is not cheating; it is how you match the
problem to the compute you actually have.

**Metrics can lie to you.** For a long time the training dashboard showed a
snake that looked incompetent, dying at low scores in silly ways. The same
network, evaluated without exploration noise, averaged 126. The 5% random
actions were killing almost every episode during critical maneuvers, because
in Snake a single forced bad move is fatal. What you measure during training
is the behavior policy, not the learned policy, and those can be wildly
different.

**Diagnose before you fix.** When deaths shifted to self-collisions, the first
assumption was careless play. Instrumenting the episodes showed the opposite:
in 14 of 15 deaths the snake had zero safe moves available, meaning the
mistake happened several steps earlier when it entered a trap. That is a
representation problem, not a reflexes problem, and it led directly to the
time-aware flood fill features.

## Project structure

```
index.html, script.js, styles.css   human-playable Snake game
train.html, train.js                live training dashboard
train_server.py                     aiohttp server: static files, WebSocket, training loop
rl/snake_env.py                     headless Snake environment with feature extraction
rl/model.py                         the neural network (small MLP)
rl/agent.py                         Double DQN agent and replay buffer
rl/trainer.py                       training loop, exploration, checkpointing
rl/evaluate.py                      greedy evaluation harness
render_demo.py                      renders docs/demo.gif from the checkpoint
rl/checkpoints/                     pretrained weights and replay buffer
docs/                               README assets
```

## Training server options

```
--host HOST     default 127.0.0.1
--port PORT     default 4173
--device        cpu (default) or cuda; the model is small enough that CPU is faster in practice
```

The dashboard speed slider sets the target environment steps per second. High
speeds train faster but the snake appears to teleport, since the browser only
shows about 20 frames per second. Low speeds are better for watching individual
decisions.

Checkpoints save automatically every 50 episodes, including the replay buffer,
so stopping and restarting the server resumes where training left off. If you
want to retrain from scratch, delete `rl/checkpoints/snake_dqn.pt` and
`rl/checkpoints/snake_dqn.buffer.npz`.

## License

MIT, see [LICENSE](LICENSE).
