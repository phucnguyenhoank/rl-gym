import gymnasium as gym
import numpy as np


env = gym.make("BipedalWalker-v3", render_mode='human')
# print(env.action_space.high)
# print(env.action_space.low)
# print(env.observation_space)
# exit()

episode_num = 1


while True:
    got_terminated = False
    env.reset()
    episode_reward = 0
    step = 0
    done = False
    count = 0
    while not done:
        action = env.action_space.sample()
        _, reward, terminated, truncated, _ = env.step(action)
        if terminated:
            got_terminated = True
        done = terminated or truncated
        step += 1
        episode_reward += reward

        count += 1
    
    if got_terminated:
        print(f"Terminated, R={episode_reward}, T={count}")
    else:
        print(f"Truncated, R={episode_reward}, T={count}")

    episode_num += 1

env.close()
