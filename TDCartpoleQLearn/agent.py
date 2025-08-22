import numpy as np

class Agent():
    def __init__(self, lr, gamma, n_actions, eps_start, eps_end, eps_dec):
        self.lr = lr
        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_dec = eps_dec
        self.n_actions = n_actions
        self.actions = [i for i in range(self.n_actions)]
        self.Q = {}  # Initialize an empty Q-table

    def max_action(self, state):
        """Choose the action with the highest Q-value, breaking ties randomly."""
        q_values = np.array([self.Q.get((state, a), 0.0) for a in self.actions])
        max_value = np.max(q_values)
        best_actions = [a for a in self.actions if self.Q.get((state, a), 0.0) == max_value]
        return np.random.choice(best_actions)  # Break ties randomly

    def choose_action(self, state):
        """ε-Greedy policy for action selection."""
        if np.random.random() < self.epsilon:
            return np.random.choice(self.actions)  # Explore
        return self.max_action(state)  # Exploit

    def decrement_epsilon(self):
        """Decrease epsilon with exponential decay, ensuring it never goes below eps_end."""
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_dec)

    def learn(self, state, action, reward, state_):
        """Update Q-table using the Bellman equation."""
        a_max = self.max_action(state_)

        # Ensure Q-values exist for unseen states
        if (state, action) not in self.Q:
            self.Q[(state, action)] = 0.0
        if (state_, a_max) not in self.Q:
            self.Q[(state_, a_max)] = 0.0

        # Q-learning update rule
        self.Q[(state, action)] += self.lr * (reward + self.gamma * self.Q[(state_, a_max)] - self.Q[(state, action)])
