import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# from environment import Environment
# from agent import QLearningAgent
# env = Environment()
# agent = QLearningAgent()

# from train_and_eval import training, evaluating
# episode_rewards, episode_steps, success_history = training(env, agent)
# rewards, steps_history, successes = evaluating(env, agent)

def get_policy(agent, env):

    policy = np.empty(
        (env.grid_size, env.grid_size),
        dtype=object
    )

    arrows = {
        0: "↑",
        1: "↓",
        2: "←",
        3: "→"
    }

    for row in range(env.grid_size):
        for col in range(env.grid_size):

            state = (row, col)

            if state == env.start:
                policy[row, col] = "S"

            elif state == env.goal:
                policy[row, col] = "G"

            elif state in env.obstacles:
                policy[row, col] = "■"

            else:
                state_index = agent.state_to_index(state)

                best_action = np.argmax(
                    agent.q_table[state_index]
                )

                policy[row, col] = arrows[best_action]

    return policy

def plot_policy(agent, env):

    policy = get_policy(agent, env)
    n = env.grid_size

    # 0 = normal, 1 = obstacle, 2 = start, 3 = goal
    cell_types = np.zeros((n, n), dtype=int)

    for row, col in env.obstacles:
        cell_types[row, col] = 1

    cell_types[env.start] = 2
    cell_types[env.goal] = 3

    # Keep arrows and labels, but leave obstacles blank
    annotations = policy.copy()

    for row, col in env.obstacles:
        annotations[row, col] = ""

    # Custom colour palette
    cmap = ListedColormap([
        "#F1F5F9",  # Normal cells
        "#334155",  # Obstacles
        "#BFDBFE",  # Start
        "#BBF7D0"   # Goal
    ])

    sns.set_theme(style="white", font_scale=1.2)

    fig, ax = plt.subplots(figsize=(8, 8))

    sns.heatmap(
        cell_types,
        annot=annotations,
        fmt="",
        cmap=cmap,
        vmin=-0.5,
        vmax=3.5,
        cbar=False,
        square=True,
        linewidths=3,
        linecolor="white",
        annot_kws={
            "fontsize": 24,
            "fontweight": "bold"
        },
        ax=ax
    )

    ax.set_title(
        "Learned Q-Learning Policy",
        fontsize=18,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel("Column", fontsize=12)
    ax.set_ylabel("Row", fontsize=12)

    ax.set_xticklabels(range(n), rotation=0)
    ax.set_yticklabels(range(n), rotation=0)

    ax.tick_params(length=0)

    plt.tight_layout()
    plt.show()

def get_q_matrices(agent, env):

    n = env.grid_size

    q_matrices = np.zeros((4, n, n))

    for row in range(n):
        for col in range(n):

            state = (row, col)
            index = agent.state_to_index(state)

            for action in range(4):
                q_matrices[action, row, col] = (
                    agent.q_table[index, action]
                )

    return q_matrices

def plot_q_values(agent, env):

    q_matrices = get_q_matrices(agent, env)

    action_names = [
        "Up ↑",
        "Down ↓",
        "Left ←",
        "Right →"
    ]

    # Mask obstacle cells
    mask = np.zeros(
        (env.grid_size, env.grid_size),
        dtype=bool
    )

    for row, col in env.obstacles:
        mask[row, col] = True

    # Use the same colour scale across all four plots
    vmin = q_matrices.min()
    vmax = q_matrices.max()

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 11)
    )

    cmap = sns.color_palette("viridis", as_cmap=True)
    cmap.set_bad("#334155")

    for action in range(4):

        ax = axes.flat[action]

        sns.heatmap(
            q_matrices[action],
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            square=True,
            linewidths=2,
            linecolor="white",
            cbar=True,
            ax=ax,
            annot_kws={"fontsize": 10}
        )

        ax.set_title(
            action_names[action],
            fontsize=15,
            fontweight="bold",
            pad=12
        )

        ax.set_xlabel("Column")
        ax.set_ylabel("Row")

        ax.set_xticklabels(range(env.grid_size))
        ax.set_yticklabels(range(env.grid_size))

    fig.suptitle(
        "Q-Value Distribution Across the Grid",
        fontsize=19,
        fontweight="bold",
        y=1.02
    )

    plt.tight_layout()
    plt.show()

def plot_training_progress(rewards,steps,successes,window=50):

    rewards = np.array(rewards)
    steps = np.array(steps)
    successes = np.array(successes, dtype=float)

    rolling_avg = np.ones(window) / window

    avg_rewards = np.convolve(
        rewards, rolling_avg, mode="valid"
    )

    avg_steps = np.convolve(
        steps, rolling_avg, mode="valid"
    )

    success_rate = np.convolve(
        successes, rolling_avg, mode="valid"
    ) * 100

    episodes = np.arange(window, len(rewards) + 1)

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 12),
        sharex=True
    )

    # Average reward
    axes[0].plot(episodes, avg_rewards)
    axes[0].set_title("Average Reward per Episode")
    axes[0].set_ylabel("Reward")

    # Success rate
    axes[1].plot(episodes, success_rate)
    axes[1].set_title("Success Rate")
    axes[1].set_ylabel("Success (%)")
    axes[1].set_ylim(0, 105)

    # Average steps
    axes[2].plot(episodes, avg_steps)
    axes[2].set_title("Average Steps per Episode")
    axes[2].set_ylabel("Steps")
    axes[2].set_xlabel("Episode")

    fig.suptitle(
        "Q-Learning Training Performance",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.show()

# plot_policy(agent, env)
# plot_q_values(agent, env)

# plot_training_progress(
#     episode_rewards,
#     episode_steps,
#     success_history,
#     window=50
# )