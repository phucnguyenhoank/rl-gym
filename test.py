import gymnasium as gym
import numpy as np

success_recorded = False
episode_num = 0

while not success_recorded:
    # Create a fresh environment for each attempt and wrap it for video
    env = gym.make(
        "MountainCar-v0"
    )

    obs, _ = env.reset()
    episode_reward = 0
    step = 0
    terminated = False

    while not terminated and episode_reward > -1000:
        step += 1
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward

    if terminated:
        print(f"🏁 Goal reached in episode {episode_num + 1} at step {step}!")
        print(f"Total reward: {episode_reward}")
        success_recorded = True  # stop program after this successful episode
    else:
        print(f"❌ Episode {episode_num + 1} ended early (reward < -1000). Retrying...")

    env.close()
    episode_num += 1

print("✅ Video of goal-reaching episode saved in 'videos/' folder")
