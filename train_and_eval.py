# from environment import Environment
# from agent import QLearningAgent
# env = Environment()
# agent = QLearningAgent()

# episodes = 1000
# max_steps = 100

def train(env, agent, episodes, max_steps, epsilon, min_epsilon, decay_rate):

    episode_rewards = []
    episode_steps = []
    success_history = []

    for episode in range(episodes):

        state = env.reset()
        total_reward = 0
        success = False

        steps = 0
        for step in range(max_steps):

            action = agent.choose_action(state, epsilon)
            
            next_state, reward, done = env.step(action)
    
            agent.learn(
                state, action, reward, next_state, done
            )
    
            state = next_state
            total_reward += reward
            steps += 1
    
            if done:
                success = True
                break

        # episode statistics
        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        success_history.append(success)

        # epsilon decay
        epsilon = max(min_epsilon, epsilon * decay_rate)


    return episode_rewards, episode_steps, success_history

def evaluate(env, agent, episodes):

    rewards = []
    steps_history = []
    successes = []

    for episode in range(episodes):

        state = env.reset()
        total_reward = 0
        steps = 0
        success = False

        for step in range(100):

            action = agent.choose_action(state, epsilon=0)

            next_state, reward, done = env.step(action)

            state = next_state
            total_reward += reward
            steps += 1

            if done:
                success = True
                break

        rewards.append(total_reward)
        steps_history.append(steps)
        successes.append(success)

    return rewards, steps_history, successes

# #training
# # q values
# print("Q-values at starting state:", agent.q_table[0])
# print("Greedy action:", agent.choose_action((0, 0), epsilon=0))

# # eval
# print(rewards)
# print(step_history)
# print(success)
