
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


env = gym.make('MountainCar-v0')
# discretize the observation space 
num_separators = 20
pos_space = np.linspace(env.observation_space.low[0], env.observation_space.high[0], num_separators)    # Between -1.2 and 0.6
vel_space = np.linspace(env.observation_space.low[1], env.observation_space.high[1], num_separators)    # Between -0.07 and 0.07

# create q-table and hyperparameters
q = np.zeros(shape=(num_separators, num_separators, env.action_space.n))
learning_rate_a = 0.9
discount_factor = 0.9

num_episodes = 7000
epsilon = 1 # 100% random actions
epsilon_decay_rate = 2 / num_episodes

rewards_per_episode = np.zeros(num_episodes)
for i in range(num_episodes):
    # start one episodes
    state = env.reset()[0]      # Starting position, starting velocity always 0
    state_p = np.digitize(state[0], pos_space)
    state_v = np.digitize(state[1], vel_space)

    rng = np.random.default_rng(seed=42)
    terminated = False          # True when reached goal
    episode_reward = 0

    while(not terminated and episode_reward>-1000):
        if rng.random() < epsilon:
            # Choose random action (0=drive left, 1=stay neutral, 2=drive right)
            action = env.action_space.sample()
        else:
            action = np.argmax(q[state_p, state_v, :])

        new_state,reward,terminated,_,_ = env.step(action)
        new_state_p = np.digitize(new_state[0], pos_space)
        new_state_v = np.digitize(new_state[1], vel_space)

        q[state_p, state_v, action] = q[state_p, state_v, action] + learning_rate_a * (
            reward + discount_factor*np.max(q[new_state_p, new_state_v,:]) - q[state_p, state_v, action]
        )

        state = new_state
        state_p = new_state_p
        state_v = new_state_v

        episode_reward += reward
    epsilon = max(epsilon - epsilon_decay_rate, 0)
    rewards_per_episode[i] = episode_reward
    if i % 10 == 0:
        print(f"episode{i}/{num_episodes} | reward: {episode_reward}")
    # end an episode
# Save the trained Q-table
np.save("q_table.npy", q)
print("✅ Q-table saved to q_table.npy")

env.close()
plt.plot(rewards_per_episode)
plt.savefig(f'mountain_car.png')