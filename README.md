# Maze Solving: Q-Learning Agent

A tabular reinforcement learning project built from scratch using Python and NumPy. The agent learns to navigate a customizable grid environment, avoid obstacles, and reach a goal using **Q-learning**.

## Project overview

The environment can be customized, currently it is a 10 × 10 grid. The agent starts at the top-left corner and must reach a specified goal while navigating around obstacles.

| Setting | Value |
|---|---|
| Grid size | 10 × 10 |
| Start state | `(0, 0)` |
| Goal state | `(7, 5)` |
| Training episodes | 1,000 |
| Maximum steps per episode | 100 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay rate | 0.995 |
| Evaluation episodes | 100 |

The environment configuration, including the obstacle positions, is defined in the main script. Obstacles outside the grid are filtered out by the environment so they do not become invalid grid cells.

## Environment

Each cell in the grid represents a state. The agent can choose one of four actions:

| Action | Movement |
|---|---|
| Up | `(-1, 0)` |
| Down | `(1, 0)` |
| Left | `(0, -1)` |
| Right | `(0, 1)` |

The environment returns the next state, reward, and a `done` flag after each action.

The reward design used in the environment is:

| Event | Reward |
|---|---:|
| Reach the goal | +10 |
| Valid movement | -1 |
| Move into an obstacle or outside the grid | -2 |

An invalid move leaves the agent in its current position. Reaching the goal ends the episode.

## Q-learning

The agent uses a Q-table to store an estimated value for every state-action pair. For a grid with `N × N` cells and four possible actions, the table has shape:

```text
(N × N, 4)
```

For the current 10 × 10 environment, the Q-table therefore has shape `(100, 4)`.

The Q-learning update is:

\[
Q(s,a) <--  Q(s,a) + alpha *
[r + gamma * (max_{a'} Q(s',a')) - Q(s,a)]
\]

where:

- \(s\): current state
- \(a\): action taken
- \(r\): reward received
- \(s'\): next state
- \(alpha\): learning rate
- \(gamma\): discount factor
- \(max_{a'} Q(s',a')\): estimated value of the best next action

For terminal transitions, the future-state contribution is treated as zero.

### Exploration and exploitation

Action selection uses an epsilon-greedy strategy:

- With probability \(\epsilon\), the agent selects a random action (exploration).
- Otherwise, it selects the action with the highest Q-value (exploitation).

Epsilon starts at `1.0` and decays after each episode until it reaches the minimum value of `0.05`.

## Visualizations

The project generates three visualizations from the learned Q-table and training history. Add the corresponding image files to an `images/` directory in the repository, using the filenames below, or update the paths to match your own filenames.

### 1. Learned policy / direction map

Shows the greedy action selected at each grid cell. Arrows indicate the action with the highest Q-value; the start, goal, and obstacle cells are marked separately.

![Learned policy direction map](images/policy_direction.png)

### 2. Q-value heatmaps for each action

Shows the learned Q-values across the grid as four heatmaps: Up, Down, Left, and Right. A shared colour scale makes values comparable between actions. Obstacle cells are masked.

![Q-value heatmaps for all four actions](images/q_value_heatmaps.png)

### 3. Training performance

Shows rolling averages over a 50-episode window for:

- Episode reward
- Success rate
- Steps per episode

These plots help track how the agent's performance changes during training.

![Q-learning training performance](images/training_performance.png)

## Project structure

The code is organized into separate modules:

```text
project/
│
├── environment.py       # Grid environment and transition logic
├── agent.py             # Q-learning agent and Q-table
├── train_and_eval.py    # Training and evaluation loops
├── visualising.py       # Policy, Q-value, and training plots
└── main.py              # Environment setup and experiment execution
```

The filenames above follow the imports used in the experiment script. Adjust the tree if your repository uses a different entry-point filename or additional files.

## Run the project

### Requirements

- Python 3
- NumPy
- Matplotlib
- Seaborn

Install the dependencies:

```bash
pip install numpy matplotlib seaborn
```

### Run

Place the project modules in the same directory and run the script that contains the environment setup, training, evaluation, and visualization calls:

```bash
python main.py
```

If your entry-point file has a different name, replace `main.py` with that filename.

## Customizing the environment

The grid size, start position, goal position, and obstacles can be changed when creating the environment:

```python
env = Environment(
    grid_size=10,
    start=(0, 0),
    goal=(7, 5),
    obstacles=[
        (1, 1),
        (2, 1),
        (2, 2),
        # Add more obstacle coordinates here
    ]
)
```

Obstacle coordinates use `(row, column)` indexing. Coordinates must lie within the grid; out-of-grid obstacles are ignored by the environment's filtering logic.

The current implementation notes these visualization limits:

- Maximum grid limit: 32
- Maximum heatmap limit: 18

These are project-specific limits from the current setup, not general limitations of Q-learning.
"""
