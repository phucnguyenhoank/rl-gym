import gymnasium as gym
import numpy as np

env = gym.make("MountainCar-v0", max_episode_steps=1000)

episode_num = 1
got_terminated = False

while not got_terminated:

    env.reset()
    episode_reward = 0
    step = 0
    done = False

    while not done:
        action = env.action_space.sample()
        _, reward, terminated, truncated, _ = env.step(action)
        if terminated:
            got_terminated = True
        done = terminated or truncated
        step += 1
        episode_reward += reward
    
    if got_terminated:
        print(f"🏁 Episode {episode_num} goal reached in at step {step}! Reward {episode_reward}")
    else:
        print(f"❌ Episode {episode_num} ended for too low reward {episode_reward}. Retrying...")

    episode_num += 1

env.close()
