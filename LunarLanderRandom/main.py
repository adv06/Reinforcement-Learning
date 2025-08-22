import gymnasium as gym

if __name__ == '__main__':

    env = gym.make("LunarLander-v3")

    n_games = 100

    for i in range(n_games):
        observation, info = env.reset()
        score = 0 
        done = False 

        while(not done):

            # Take random action
            action = env.action_space.sample()
            obs_, reward, terminated, truncated, info = env.step(action)
            score += reward 
            done = truncated or terminated
            env.render()
        print(f"episode {i} score {score}")
