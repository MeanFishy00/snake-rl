from collections import deque

import numpy as np


class SnakeEnv:
    DIRECTIONS = (
        (0, -1),
        (1, 0),
        (0, 1),
        (-1, 0),
    )

    def __init__(self, grid_size=24, seed=None, shaping_weight=0.0):
        self.grid_size = grid_size
        self.action_space_n = 3
        self.observation_shape = (20,)
        self.shaping_weight = shaping_weight
        self.rng = np.random.default_rng(seed)
        self._neighbors_flat = self._build_neighbors(grid_size)
        self.reset()

    @staticmethod
    def _build_neighbors(grid_size):
        neighbors = []
        for y in range(grid_size):
            for x in range(grid_size):
                cell_neighbors = []
                for delta_x, delta_y in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                    next_x, next_y = x + delta_x, y + delta_y
                    if 0 <= next_x < grid_size and 0 <= next_y < grid_size:
                        cell_neighbors.append(next_y * grid_size + next_x)
                neighbors.append(tuple(cell_neighbors))
        return neighbors

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        middle = self.grid_size // 2
        self.snake = deque(
            [
                (middle, middle),
                (middle - 1, middle),
                (middle - 2, middle),
            ]
        )
        self.direction = 1
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.food = None
        self._place_food()
        return self._observation()

    def direction_after_action(self, action):
        if action == 0:
            return self.direction
        if action == 1:
            return (self.direction + 1) % 4
        if action == 2:
            return (self.direction - 1) % 4
        raise ValueError(f'Invalid action: {action}')

    def next_head_for_action(self, action):
        direction = self.direction_after_action(action)
        head_x, head_y = self.snake[0]
        delta_x, delta_y = self.DIRECTIONS[direction]
        return (head_x + delta_x, head_y + delta_y)

    def safe_actions(self):
        valid_actions = []

        for action in range(self.action_space_n):
            next_head = self.next_head_for_action(action)
            in_bounds = (
                0 <= next_head[0] < self.grid_size
                and 0 <= next_head[1] < self.grid_size
            )
            if not in_bounds:
                continue

            will_eat = next_head == self.food
            body_to_check = list(self.snake) if will_eat else list(self.snake)[:-1]
            if next_head not in body_to_check:
                valid_actions.append(action)

        return valid_actions

    def step(self, action):
        self.direction = self.direction_after_action(action)

        self.steps += 1
        self.steps_since_food += 1

        head_x, head_y = self.snake[0]
        delta_x, delta_y = self.DIRECTIONS[self.direction]
        next_head = (head_x + delta_x, head_y + delta_y)
        distance_before = None
        if self.shaping_weight and self.food is not None:
            distance_before = abs(head_x - self.food[0]) + abs(head_y - self.food[1])

        reward = -0.05
        terminated = False
        truncated = False
        reason = 'moving'

        hit_wall = not (
            0 <= next_head[0] < self.grid_size
            and 0 <= next_head[1] < self.grid_size
        )

        if hit_wall:
            return (
                self._observation(),
                -10.0,
                True,
                False,
                {'score': self.score, 'reason': 'wall', 'steps': self.steps},
            )

        will_eat = next_head == self.food
        body_to_check = list(self.snake) if will_eat else list(self.snake)[:-1]

        if next_head in body_to_check:
            return (
                self._observation(),
                -10.0,
                True,
                False,
                {'score': self.score, 'reason': 'self', 'steps': self.steps},
            )

        self.snake.appendleft(next_head)

        if distance_before is not None:
            distance_after = abs(next_head[0] - self.food[0]) + abs(next_head[1] - self.food[1])
            reward += self.shaping_weight * (distance_before - distance_after)

        if will_eat:
            reward += 10.0
            self.score += 1
            self.steps_since_food = 0

            if len(self.snake) == self.grid_size * self.grid_size:
                reward += 50.0
                terminated = True
                reason = 'win'
                self.food = None
            else:
                self._place_food()
                reason = 'food'
        else:
            self.snake.pop()

        if not terminated and self.steps_since_food >= self.starvation_limit():
            reward -= 5.0
            terminated = True
            reason = 'timeout'

        info = {
            'score': self.score,
            'reason': reason,
            'steps': self.steps,
        }
        return self._observation(), reward, terminated, truncated, info

    def _place_food(self):
        occupied = set(self.snake)
        empty_cells = [
            (x, y)
            for y in range(self.grid_size)
            for x in range(self.grid_size)
            if (x, y) not in occupied
        ]

        if not empty_cells:
            self.food = None
            return

        index = self.rng.integers(0, len(empty_cells))
        self.food = empty_cells[index]

    def starvation_limit(self):
        return min(100 * len(self.snake), self.grid_size * self.grid_size * 2)

    def _collision_at(self, cell):
        if not (0 <= cell[0] < self.grid_size and 0 <= cell[1] < self.grid_size):
            return True
        will_eat = cell == self.food
        body_to_check = list(self.snake) if will_eat else list(self.snake)[:-1]
        return cell in body_to_check

    def _space_and_tail_from(self, start, cap=160):
        """Time-aware BFS from a post-move head position.

        Body segment i vacates its cell after (len - 1 - i) steps under
        no-eat dynamics, so a cell is passable at arrival time t when its
        vacation time is earlier than t. Returns (space_count, tail_distance)
        where tail_distance is BFS steps to a cell adjacent to the tail,
        or -1 when unreachable within the search budget.
        """
        if self._collision_at(start):
            return 0, -1

        grid = self.grid_size
        snake_length = len(self.snake)
        vacation = [-1] * (grid * grid)
        for index, (x, y) in enumerate(self.snake):
            vacation[y * grid + x] = snake_length - 1 - index

        tail_x, tail_y = self.snake[-1]
        start_flat = start[1] * grid + start[0]
        visited = bytearray(grid * grid)
        visited[start_flat] = 1
        queue = [start_flat]
        count = 0
        tail_distance = -1
        head = 0
        neighbors_flat = self._neighbors_flat

        while head < len(queue) and count < cap:
            packed = queue[head]
            head += 1
            cell = packed % 4096
            depth = packed // 4096
            count += 1
            cell_x = cell % grid
            cell_y = cell // grid
            if tail_distance < 0 and abs(cell_x - tail_x) + abs(cell_y - tail_y) == 1:
                tail_distance = depth
            arrival = depth + 1
            for neighbor in neighbors_flat[cell]:
                if visited[neighbor]:
                    continue
                vacates_at = vacation[neighbor]
                if 0 <= vacates_at >= arrival:
                    continue
                visited[neighbor] = 1
                queue.append(neighbor + arrival * 4096)

        return count, tail_distance

    def _feature_observation(self):
        features = np.zeros(self.observation_shape, dtype=np.uint8)
        head_x, head_y = self.snake[0]

        for action in range(3):
            next_head = self.next_head_for_action(action)
            if self._collision_at(next_head):
                features[action] = 255
                features[13 + action] = 0
                features[17 + action] = 0
            else:
                space, tail_path = self._space_and_tail_from(next_head)
                features[13 + action] = int(round(255 * min(space, 128) / 128))
                if tail_path < 0:
                    features[17 + action] = 0
                else:
                    features[17 + action] = max(1, 255 - int(round(255 * min(tail_path, 64) / 64)))

        features[3 + self.direction] = 255

        if self.food is not None:
            food_x, food_y = self.food
            if food_x < head_x:
                features[7] = 255
            if food_x > head_x:
                features[8] = 255
            if food_y < head_y:
                features[9] = 255
            if food_y > head_y:
                features[10] = 255
            distance = abs(food_x - head_x) + abs(food_y - head_y)
            features[12] = int(round(255 * distance / (2 * self.grid_size)))

        hunger_progress = min(1.0, self.steps_since_food / self.starvation_limit())
        features[11] = int(round(255 * hunger_progress))

        tail_x, tail_y = self.snake[-1]
        tail_distance = abs(tail_x - head_x) + abs(tail_y - head_y)
        features[16] = int(round(255 * min(tail_distance, 2 * self.grid_size) / (2 * self.grid_size)))
        return features

    def _observation(self):
        return self._feature_observation()

    def render_text(self):
        grid = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]

        if self.food is not None:
            food_x, food_y = self.food
            grid[food_y][food_x] = '*'

        for x, y in list(self.snake)[1:]:
            grid[y][x] = 'o'

        head_x, head_y = self.snake[0]
        grid[head_y][head_x] = 'O'
        return '\n'.join(''.join(row) for row in grid)
