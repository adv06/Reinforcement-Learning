import gymnasium as gym
from agent import Agent

if __name__ == '__main__':
    env = gym.make('Blackjack-v1')
    agent = Agent()

    n_episodes = 50000

    for i in range(n_episodes):
        if i % 5000 == 0:
            print('episode: ', i)
        
        observation, info = env.reset()
        
        done = False

        while not done:
            action = agent.policy(observation)
            observation_, reward, terminated, truncated, info = env.step(action)
            
            agent.memory.append((observation, reward))
            observation = observation_
            
            done = terminated or truncated  # Update done condition
        agent.update_V()

    print(agent.V[(21, 3, True)])
    print(agent.V[(4, 1, False)])
