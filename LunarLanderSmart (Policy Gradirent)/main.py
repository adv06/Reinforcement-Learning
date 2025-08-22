import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from reinforce_torch import PolicyGradientAgent

def plot_learning_curve(scores, x, figure_file):
    running_avg = np.zeros(len(scores))

    for i in range(len(running_avg)):
        running_avg[i] = np.mean(scores[max(0, i-100): (i+1)])
    
    plt.plot(x, running_avg)

    plt.title("AVEREGE OF PREV 100 RUNS")
    plt.savefig(figure_file)

if __name__ == '__main__':
    env = gym.make('LunarLander-v3')
    n_games = 3000
    agent = PolicyGradientAgent(gamma  = 0.99, lr = 0.0005, input_dims=[8], n_actions = 4)
    fname = 'REINFORCE_' + 'lunar_lunar_lr' + str(agent.lr)+ '_' + str(n_games) + 'games'
    figure_file = 'plots/'+fname+'.png'
    scores=[]

    for i in range(n_games):

        done = False
        observation, info = env.reset()
        score = 0

        while not done:
            action = agent.choose_action(observation)
            observation_, reward, terminated, truncated, info = env.step(action)

            score += reward
            agent.store_rewards(reward)
            observation = observation_
            done = terminated or truncated
        agent.learn()
        scores.append(score)

        avg_score = np.mean(scores[-100:])

        print(f"episode {i} score {score} avg {avg_score}")
    x = [i+1 for i in range(len(scores))]
    plot_learning_curve(scores, x, figure_file)
    