import gymnasium as gym
import numpy as np


env = gym.make("BipedalWalker-v3")


def out(x):
    print(f"out:{x}")
    print(f"out.type:{type(x)}")
    print(f"out.shape:{x.shape}")

obs, _ = env.reset()
out(obs)

print(env.observation_space.shape)
print(env.action_space.shape)