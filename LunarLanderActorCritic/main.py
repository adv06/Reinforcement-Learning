# INCOMPLETE TRAINING !!!!

import gymnasium as gym
import numpy as np 
from ActorCritic import Agent

from mlxtend.plotting import plot_learning_curves
import matplotlib.pyplot as plt

def plot_learning_curve(scores, x, figure_file):
    running_avg = np.zeros(len(scores))

    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i-100): (i+1)])
    
    plt.plot(x, running_avg)

    plt.title("AVEREGE OF PREV 100 RUNS")
    plt.savefig(figure_file)

if __name__ == '__main__':
    env = gym.make("LunarLander-v3")

    agent = Agent(gamma=0.99, lr = 5e-6, input_dims=[8], n_actions=4, fc1_dims=2048, fc2_dims = 1536)

    n_games = 3000

    fname = 'ACTOR_CRITIC_' + 'lunar_lander_'+str(agent.fc1_dims)+ '_fc1_dims_'+str(agent.fc2_dims)+'_fc2_dims_'+str(agent.lr)+'_'+str(n_games)+'games'

    figure_file = 'plots/'+fname+'.png'

    scores = []

    for i in range(n_games):
        done = False
        observation, info = env.reset()
        score = 0

        while not done:
            
            action = agent.choose_action(observation)
            observation_, reward, terminated, truncated, info = env.step(action)
            score += reward

            agent.learn(observation, reward, observation_, done)
            observation = observation_
            done = terminated or truncated
        scores.append(score)

        avg_score = np.mean(scores[-100:])

        print(f"episode {i} score {score} avg {avg_score}")

    x = [i+1 for i in range(n_games)]

    plot_learning_curve(scores, x, figure_file)

            

