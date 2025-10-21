# %%
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as distributions
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


# %%

# Create our training environment
env_train = gym.make('MountainCarContinuous-v0')
env_test  = gym.make('MountainCarContinuous-v0')

# %%
class BackboneNetwork(nn.Module):
    def __init__(self, in_features, hidden_dimensions, out_features, dropout):
        super().__init__()
        self.layer1 = nn.Linear(in_features, hidden_dimensions)
        self.layer2 = nn.Linear(hidden_dimensions, hidden_dimensions)
        self.layer3 = nn.Linear(hidden_dimensions, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Ensure input is float tensor
        x = x.float()  
        x = F.relu(self.layer1(x))
        x = self.dropout(x)
        x = F.relu(self.layer2(x))
        x = self.dropout(x)
        x = self.layer3(x)
        return x
    
class ActorCriticContinuous(nn.Module):
    def __init__(self, actor, critic, action_dim):
        super().__init__()
        self.actor = actor
        self.critic = critic
        # learnable log std (initialized small)
        self.log_std = nn.Parameter(torch.ones(action_dim) * -0.3)  # shape: (action_dim,)
    def forward(self, state):
        mean = self.actor(state)                 # shape: (batch, action_dim)
        value = self.critic(state)               # shape: (batch, 1)
        std = torch.exp(self.log_std)            # shape: (action_dim,)
        return mean, std, value

def create_agent(hidden_dimensions, dropout):
    INPUT_FEATURES = env_train.observation_space.shape[0]
    ACTION_DIM = env_train.action_space.shape[0]
    CRITIC_OUTPUT_FEATURES = 1
    actor = BackboneNetwork(INPUT_FEATURES, hidden_dimensions, ACTION_DIM, dropout)
    critic = BackboneNetwork(INPUT_FEATURES, hidden_dimensions, CRITIC_OUTPUT_FEATURES, dropout)
    agent = ActorCriticContinuous(actor, critic, ACTION_DIM)
    return agent

# %%
def calculate_returns(rewards, discount_factor):
    returns = []
    cumulative_reward = 0
    for r in reversed(rewards):
        cumulative_reward = r + cumulative_reward * discount_factor
        returns.insert(0, cumulative_reward)
    returns = torch.tensor(returns)
    # normalize the return
    returns = (returns - returns.mean()) / returns.std()
    return returns

# %%
def calculate_advantages(returns, values):
    advantages = returns - values
    # Normalize the advantage
    advantages = (advantages - advantages.mean()) / advantages.std()
    return advantages


# %%
def calculate_surrogate_loss(
        actions_log_probability_old,
        actions_log_probability_new,
        epsilon,
        advantages):
    advantages = advantages.detach()
    policy_ratio = (
            actions_log_probability_new - actions_log_probability_old
            ).exp()
    surrogate_loss_1 = policy_ratio * advantages
    surrogate_loss_2 = torch.clamp(
            policy_ratio, min=1.0-epsilon, max=1.0+epsilon
            ) * advantages
    surrogate_loss = torch.min(surrogate_loss_1, surrogate_loss_2)
    return surrogate_loss


# %%
def calculate_losses(
        surrogate_loss, entropy, entropy_coefficient, returns, value_pred):
    entropy_bonus = entropy_coefficient * entropy
    policy_loss = -(surrogate_loss + entropy_bonus).mean()
    value_loss = 0.5 * F.smooth_l1_loss(returns, value_pred)
    return policy_loss, value_loss


# %%
def init_training():
    states = []
    actions = []
    actions_log_probability = []
    values = []
    rewards = []
    done = False
    episode_reward = 0
    return states, actions, actions_log_probability, values, rewards, done, episode_reward


# %%
def collect_trajectories_continuous(env, agent, discount_factor, num_episodes=8):
    agent.train()
    all_states, all_actions_u, all_log_probs, all_values, all_rewards = [], [], [], [], []
    episode_rewards = []
    max_action = float(env.action_space.high[0])   # symmetric box assumed

    for _ in range(num_episodes):
        states, actions_u, log_probs, values, rewards = [], [], [], [], []
        episode_reward = 0.0
        state, _ = env.reset()
        done = False
        prev_state = state.copy()

        while not done:
            state_t = torch.FloatTensor(state).unsqueeze(0)  # (1, obs_dim)
            with torch.no_grad():
                mean, std, value = agent(state_t)  # mean: (1, action_dim), std: (action_dim,), value: (1,1)
            # create Normal with broadcasting std to batch
            normal = distributions.Normal(mean, std.unsqueeze(0))
            # sample u (pre-squash)
            u = normal.rsample()      # reparameterized sample (1, action_dim)
            # squash and scale
            action = torch.tanh(u) * max_action   # (1, action_dim)
            # log-prob correction for tanh
            log_prob_u = normal.log_prob(u)                       # (1, action_dim)
            log_prob_correction = torch.log(1 - torch.tanh(u).pow(2) + 1e-6)
            log_prob = (log_prob_u - log_prob_correction).sum(-1) # (1,)
            # to env
            action_to_env = action.cpu().numpy().squeeze(0)
            next_state, reward, terminated, truncated, _ = env.step(action_to_env)
            done = terminated or truncated

            # store
            states.append(state_t)
            actions_u.append(u)            # store u (pre-squash) as the 'action' reference
            log_probs.append(log_prob.squeeze(0))
            values.append(value.squeeze(0))   # (1,) -> (1,)
            rewards.append(reward)
            episode_reward += reward

            state = next_state

        all_states += states
        all_actions_u += actions_u
        all_log_probs += log_probs
        all_values += values
        all_rewards += rewards
        episode_rewards.append(episode_reward)

    # concatenate for training
    states = torch.cat(all_states)                    # (N, obs_dim)
    actions_u = torch.cat(all_actions_u).detach()     # (N, action_dim)
    old_log_probs = torch.stack(all_log_probs).detach()  # (N,)
    values = torch.cat(all_values).squeeze(-1)        # (N,)
    returns = calculate_returns(all_rewards, discount_factor)  # (N,)
    advantages = calculate_advantages(returns, values)        # (N,)

    return np.mean(episode_rewards), states, actions_u, old_log_probs, advantages, returns


# %%
def update_policy_continuous(
        agent,
        states,
        actions_u,                 # stored pre-squash values
        actions_log_probability_old,
        advantages,
        returns,
        optimizer,
        ppo_steps,
        epsilon,
        entropy_coefficient):
    BATCH_SIZE = 128
    total_policy_loss = 0.0
    total_value_loss = 0.0

    dataset = TensorDataset(states, actions_u, actions_log_probability_old, advantages, returns)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    max_action = float(env_train.action_space.high[0])

    for _ in range(ppo_steps):
        for batch in loader:
            states_b, actions_u_b, old_logp_b, adv_b, returns_b = batch
            mean, std, value_pred = agent(states_b)   # mean: (B, action_dim), std: (action_dim,)
            # broadcast std
            normal = distributions.Normal(mean, std.unsqueeze(0))
            # compute new log_prob for stored u (pre-squash)
            u = actions_u_b                           # (B, action_dim)
            logp_u = normal.log_prob(u)               # (B, action_dim)
            logp_correction = torch.log(1 - torch.tanh(u).pow(2) + 1e-6)  # (B, action_dim)
            logp = (logp_u - logp_correction).sum(-1)  # (B,)

            # policy ratio
            policy_ratio = (logp - old_logp_b).exp()
            surrogate1 = policy_ratio * adv_b
            surrogate2 = torch.clamp(policy_ratio, 1.0 - epsilon, 1.0 + epsilon) * adv_b
            surrogate = torch.min(surrogate1, surrogate2)

            # entropy approx
            entropy = normal.entropy().sum(-1).mean()  # scalar

            policy_loss = -(surrogate + entropy_coefficient * entropy).mean()
            value_pred = value_pred.squeeze(-1)
            value_loss = 0.5 * F.smooth_l1_loss(value_pred, returns_b)

            optimizer.zero_grad()
            # combine grads: backward on both losses
            (policy_loss + value_loss).backward()
            optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()

    return total_policy_loss / ppo_steps, total_value_loss / ppo_steps

# %%
def evaluate_continuous(env, agent):
    agent.eval()
    state, _ = env.reset()
    done = False
    episode_reward = 0.0
    max_action = float(env.action_space.high[0])
    while not done:
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            mean, std, _ = agent(state_t)
            action = torch.tanh(mean) * max_action    # deterministic
        action_to_env = action.cpu().numpy().squeeze(0)
        state, reward, terminated, truncated, _ = env.step(action_to_env)
        done = terminated or truncated
        episode_reward += reward
    return episode_reward


# %%
def plot_train_rewards(train_rewards, reward_threshold):
    plt.figure(figsize=(12, 8))
    plt.plot(train_rewards, label='Training Reward')
    plt.xlabel('Episode', fontsize=20)
    plt.ylabel('Training Reward', fontsize=20)
    plt.hlines(reward_threshold, 0, len(train_rewards), color='y')
    plt.legend(loc='lower right')
    plt.grid()
    plt.show()

def plot_test_rewards(test_rewards, reward_threshold):
    plt.figure(figsize=(12, 8))
    plt.plot(test_rewards, label='Testing Reward')
    plt.xlabel('Episode', fontsize=20)
    plt.ylabel('Testing Reward', fontsize=20)
    plt.hlines(reward_threshold, 0, len(test_rewards), color='y')
    plt.legend(loc='lower right')
    plt.grid()
    plt.show()

def plot_losses(policy_losses, value_losses):
    plt.figure(figsize=(12, 8))
    plt.plot(value_losses, label='Value Losses')
    plt.plot(policy_losses, label='Policy Losses')
    plt.xlabel('Episode', fontsize=20)
    plt.ylabel('Loss', fontsize=20)
    plt.legend(loc='lower right')
    plt.grid()
    plt.show()


# %%
def run_ppo():
    MAX_EPISODES = 300
    DISCOUNT_FACTOR = 0.99
    REWARD_THRESHOLD = 50
    PRINT_INTERVAL = 10
    PPO_STEPS = 8
    N_TRIALS = 100
    EPSILON = 0.2
    ENTROPY_COEFFICIENT = 0.05
    HIDDEN_DIMENSIONS = 64
    DROPOUT = 0.2
    LEARNING_RATE = 0.001
    train_rewards = []
    test_rewards = []
    policy_losses = []
    value_losses = []
    agent = create_agent(HIDDEN_DIMENSIONS, DROPOUT)
    optimizer = optim.Adam(agent.parameters(), lr=LEARNING_RATE)
    for episode in range(1, MAX_EPISODES+1):
        train_reward, states, actions, actions_log_probability, advantages, returns = collect_trajectories_continuous(
                env_train,
                agent,
                DISCOUNT_FACTOR)
        policy_loss, value_loss = update_policy_continuous(
                agent,
                states,
                actions,
                actions_log_probability,
                advantages,
                returns,
                optimizer,
                PPO_STEPS,
                EPSILON,
                ENTROPY_COEFFICIENT)
        test_reward = evaluate_continuous(env_test, agent)
        policy_losses.append(policy_loss)
        value_losses.append(value_loss)
        train_rewards.append(train_reward)
        test_rewards.append(test_reward)
        mean_train_rewards = np.mean(train_rewards[-N_TRIALS:])
        mean_test_rewards = np.mean(test_rewards[-N_TRIALS:])
        mean_abs_policy_loss = np.mean(np.abs(policy_losses[-N_TRIALS:]))
        mean_abs_value_loss = np.mean(np.abs(value_losses[-N_TRIALS:]))
        if episode % PRINT_INTERVAL == 0:
            print(f'Episode: {episode:3} | \
                  Mean Train Rewards: {mean_train_rewards:3.1f} \
                  | Mean Test Rewards: {mean_test_rewards:3.1f} \
                  | Mean Abs Policy Loss: {mean_abs_policy_loss:2.2f} \
                  | Mean Abs Value Loss: {mean_abs_value_loss:2.2f}')
        if mean_test_rewards >= REWARD_THRESHOLD:
            print(f'Reached reward threshold in {episode} episodes')
            break
    plot_train_rewards(train_rewards, REWARD_THRESHOLD)
    plot_test_rewards(test_rewards, REWARD_THRESHOLD)
    plot_losses(policy_losses, value_losses)

    # Save trained agent
    torch.save(agent.state_dict(), "ppo_mountaincar.pt")
    print("✅ Model saved as ppo_mountaincar.pt")


run_ppo()
# %%
