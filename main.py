from environment import Environment
from agent import QLearningAgent

# custom environment setup
grid_size = 10  # max_grid_limit = 32, max_heatmap_limit = 18
env = Environment(
    grid_size, 
    start = (0,0), 
    goal = (7,5),
    obstacles = [
        (1, 1),
        (2, 1),(2, 2),
        (0, 3),(2, 3),(3, 3),
        (4, 1),(4, 3),(4, 4),(3, 4),
        (5, 1),(5, 4), (1, 5),
        (6, 1),(6, 2),(6, 3),(6, 4),(6, 5),(6, 6),(1, 6),(3, 6),(4, 6),
        (7, 4),(7, 6),(0, 7),(1, 7),(3, 7),(4,7),
        (8, 1),(8, 2),(8, 4),(8, 6),(8, 7),(8, 8),(3, 8),(6, 8),(7, 8),
        (9, 4),(0,9)
        ]
)
agent = QLearningAgent(grid_size)

# fine tuning during training
from train_and_eval import train, evaluate
episode_rewards, episode_steps, success_history = train(
    env,
    agent,
    episodes=1000,
    max_steps=100,
    epsilon = 1,
    min_epsilon = 0.05,
    decay_rate = 0.995
)
rewards, steps_history, successes = evaluate(
    env,
    agent,
    episodes = 100
)

from visualising import get_policy, plot_policy, get_q_matrices, plot_q_values, plot_training_progress
get_policy(agent, env)
plot_policy(agent, env)
get_q_matrices(agent, env)
plot_q_values(agent, env)
plot_training_progress(episode_rewards,episode_steps,success_history,window=50)