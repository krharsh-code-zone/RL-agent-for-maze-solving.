import numpy as np

class QLearningAgent:

    def __init__(self, grid_size):

        if grid_size is None:
            grid_size = 5

        self.state_size = grid_size * grid_size
        self.action_size = 4

        self.q_table = np.zeros(
            (self.state_size, self.action_size)
        )

        self.learning_rate = 0.1
        self.gamma = 0.99

    def state_to_index(self, state):

        row, col = state

        return row * int(np.sqrt(self.state_size)) + col


    def choose_action(self, state, epsilon):
        '''
        chosses between prefered action vs exporation based on the fraction of epsilon.
        '''

        state_index = self.state_to_index(state)

        if np.random.random() < epsilon:

            return np.random.randint(self.action_size)

        else:

            return np.argmax(self.q_table[state_index])
        
    def learn(self, state, action, reward, next_state, done):

        '''
        learn and stores in q_table
        '''

        current_index = self.state_to_index(state)
        next_index = self.state_to_index(next_state)

        # Q current
        current_q = self.q_table[current_index, action]

        # future Q
        if done:
            future_q = 0
        else:
            future_q = np.max(self.q_table[next_index])

        # target
        target = reward + self.gamma * future_q

        # TD error
        td_error = target - current_q

        #updating
        self.q_table[current_index, action] += (self.learning_rate * td_error)

