
import numpy as np

class Environment:

    def __init__(self, grid_size, start, goal, obstacles):
        if grid_size is None:
            grid_size = 5
        if start is None:
            start = (0,0)
        if goal is None:
            goal = (grid_size-1, grid_size-1)
        self.grid_size = grid_size
        self.start = start
        self.goal = goal

        if obstacles is None:
            obstacles = [
                (1, 1),
                (1, 2),
                (3, 2),
                (3, 30)
            ]
        self.obstacles = [
            (row, col)
            for row, col in obstacles
            if 0 <= row < self.grid_size
            and 0 <= col < self.grid_size
        ]
        
        self.agent_position = self.start

        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }

    def reset(self):
        self.agent_position = self.start
        return self.agent_position

    def step(self, action):

        movement = self.actions[action]

        new_position = (
            self.agent_position[0] + movement[0],
            self.agent_position[1] + movement[1]
        )

        reward = -1
        done = False

        row, col = new_position

        # Check boundaries
        if not (0 <= row < self.grid_size and
                0 <= col < self.grid_size):
            reward = -2

        # Check obstacles
        elif new_position in self.obstacles:
            reward = -2

        else:
            self.agent_position = new_position

        # Check goal
        if self.agent_position == self.goal:
            reward = 10
            done = True

        return self.agent_position, reward, done
