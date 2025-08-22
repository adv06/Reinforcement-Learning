import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from agent import Agent

class CartPoleStateDigitizer():
    def __init__(self, bounds=(2.4, 4, 0.209, 4), n_bins=10):
        self.position_space = np.linspace(-1*bounds[0], bounds[0], n_bins) 
        self.velocity_space = np.linspace(-1*bounds[1], bounds[1], n_bins)
        self.pole_angle_space = np.linspace(-1*bounds[2], bounds[2], n_bins)
        self.pole_velocity_space = np.linspace(-1*bounds[3], bounds[3], n_bins)
    
    def digitize(self, observation):
        """Convert continuous state to discrete bins"""
        x, x_dot, theta, theta_dot = observation
        cart_x = int(np.digitize(x, self.position_space))
        cart_xdot = int(np.digitize(x_dot, self.velocity_space))
        pole_theta = int(np.digitize(theta, self.pole_angle_space))
        pole_thetadot = int(np.digitize(theta_dot, self.pole_velocity_space))
        return (cart_x, cart_xdot, pole_theta, pole_thetadot)
    
    def state_to_index(self, state):
        """Convert state tuple to a unique hashable index"""
        return hash(state)

def plot_learning_curve(scores, x):
    running_avg = np.zeros(len(scores))
    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i-100): i+1])
    plt.plot(x, running_avg)
    plt.title("Q-Learning on CartPole")
    plt.xlabel("Episodes")
    plt.ylabel("Average Reward (Last 100)")
    plt.show()

if __name__ == '__main__':
    env = gym.make('CartPole-v1')
    n_games = 50000

    eps_dec = 0.995  # Exponential decay factor

    digitizer = CartPoleStateDigitizer()
    ag = Agent(lr=0.01, gamma=0.99, n_actions=2, eps_start=1.0, eps_end=0.01, eps_dec=eps_dec)

    scores = []

    for i in range(n_games):
        observation, info = env.reset()
        done = False
        score = 0
        state = digitizer.digitize(observation)

        while not done:
            action = ag.choose_action(state)
            observation_, reward, terminated, truncated, info = env.step(action)
            state_ = digitizer.digitize(observation_)

            ag.learn(state, action, reward, state_)
            state = state_
            score += reward
            done = terminated or truncated

        if i % 5000 == 0:
            print(f"Episode {i} | Score: {score:.2f} | Epsilon: {ag.epsilon:.4f}")
        
        ag.decrement_epsilon()
        scores.append(score)

    x = [i+1 for i in range(n_games)]
    plot_learning_curve(scores, x)
