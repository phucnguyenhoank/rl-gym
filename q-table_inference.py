import gymnasium as gym
import numpy as np
import time

# Load trained Q-table
q = np.load("q_table.npy")
print("✅ Q-table loaded.")

# Setup environment
env = gym.make('MountainCar-v0', render_mode='human')  # 'human' to see it move
num_separators = 20
pos_space = np.linspace(env.observation_space.low[0], env.observation_space.high[0], num_separators)
vel_space = np.linspace(env.observation_space.low[1], env.observation_space.high[1], num_separators)

# Run inference
state, _ = env.reset()
terminated = False
total_reward = 0

while not terminated:
    state_p = np.digitize(state[0], pos_space)
    state_v = np.digitize(state[1], vel_space)

    # Select best action from Q-table (no exploration)
    action = np.argmax(q[state_p, state_v, :])

    new_state, reward, terminated, truncated, _ = env.step(action)
    total_reward += reward
    state = new_state

    if terminated:
        print(f"🏁 Episode finished with total reward: {total_reward}")
        break

    time.sleep(0.02)  # slow down rendering to visualize

env.close()
