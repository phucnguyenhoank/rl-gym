# Fixed PPO continuous implementation for MountainCarContinuous-v0
# - Naming and logic bugs fixed
# - Shapes and detach usage clarified
# - Data types normalized
# - Average losses returned correctly
# - Added optional gradient clipping

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as distributions
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# Create our training environment
env_train = gym.make('BipedalWalker-v3')
env_test  = gym.make('BipedalWalker-v3')

DEVICE = torch.device('cpu')

class BackboneNetwork(nn.Module):
    def __init__(self, in_features, hidden_dimensions, out_features):
        super().__init__()
        self.layer1 = nn.Linear(in_features, hidden_dimensions)
        self.layer2 = nn.Linear(hidden_dimensions, hidden_dimensions)
        self.layer3 = nn.Linear(hidden_dimensions, out_features)

    def forward(self, x):
        x = x.float()
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        return x

class ActorCriticContinuous(nn.Module):
    def __init__(self, actor, critic, action_dim):
        super().__init__()
        self.actor = actor
        self.critic = critic
        # learnable log std (initialized std=1)
        self.log_std = nn.Parameter(torch.zeros(action_dim))  # shape: (action_dim,)

    def forward(self, state):
        mean = self.actor(state)                 # shape: (batch, action_dim)
        value = self.critic(state)               # shape: (batch, 1)
        std = torch.exp(self.log_std)            # shape: (action_dim,)
        return mean, std, value


def create_agent(hidden_dimensions):
    INPUT_FEATURES = env_train.observation_space.shape[0]
    ACTION_DIM = env_train.action_space.shape[0]
    CRITIC_OUTPUT_FEATURES = 1
    actor = BackboneNetwork(INPUT_FEATURES, hidden_dimensions, ACTION_DIM)
    critic = BackboneNetwork(INPUT_FEATURES, hidden_dimensions, CRITIC_OUTPUT_FEATURES)
    agent = ActorCriticContinuous(actor, critic, ACTION_DIM).to(DEVICE)
    return agent

# Returns (no normalization here). Kept float32 dtype
def calculate_returns(rewards, discount_factor):
    returns = []
    cumulative_reward = 0.0
    for r in reversed(rewards):
        cumulative_reward = r + cumulative_reward * discount_factor
        returns.insert(0, cumulative_reward)
    returns = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
    return returns

# Advantage normalization (stable)
def calculate_advantages(returns, values):
    advantages = returns - values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return advantages

# Helper to initialize lists
def init_collecting():
    states = []
    u_actions = []
    action_log_probabilities = []
    values = []
    rewards = []
    done = False
    episode_reward = 0.0
    return states, u_actions, action_log_probabilities, values, rewards, done, episode_reward

# Collect a single episode of transitions. Everything inside no_grad to avoid building graph
def collect_one_episode_trajectories(env, agent, discount_factor):
    states, u_actions, action_log_probs, values, rewards, done, episode_reward = init_collecting()

    state, _ = env.reset() # (state_dim,)
    # get bounds once (use device)
    action_high = torch.from_numpy(env.action_space.high).to(DEVICE).float()   # shape: (action_dim,)
    action_low  = torch.from_numpy(env.action_space.low).to(DEVICE).float()    # shape: (action_dim,)

    agent.train()
    with torch.no_grad():
        count = 0
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)  # [1, state_dim]

            mean, std, value = agent(state_tensor) # (1, action_dim), (action_dim,), (1, 1)
            normal = distributions.Normal(mean, std.unsqueeze(0))
            u = normal.rsample()                      # reparameterized sample (1, action_dim)
            t = torch.tanh(u)                         # squash so it is in range (-1, 1)
            # u: (B, action_dim), B=1 in this case
            action = t * action_high.unsqueeze(0)     # scale, broadcasts -> (B, action_dim)
            
            # asymmetric bounds
            # action = ((t + 1.0) / 2.0) * (action_high - action_low).unsqueeze(0) + action_low.unsqueeze(0)

            # log-prob correction for tanh
            log_prob_u = normal.log_prob(u)                          # [1, action_dim]
            log_prob_correction = torch.log(1 - torch.tanh(u).pow(2) + 1e-6)
            log_prob_action = (log_prob_u - log_prob_correction).sum(-1)    # [1]

            state, reward, terminated, truncated, _ = env.step(action.cpu().numpy().squeeze(0))
            done = bool(terminated or truncated)
            count += 1
            episode_reward += float(reward)
            
            if terminated:
                print(f'TERMINATED, T={count}, R={episode_reward}')

            # store (detach not necessary here because we are in no_grad, but keep consistent types)
            states.append(state_tensor.cpu())              # list of [1, state_dim]
            u_actions.append(u.cpu())                      # list of [1, action_dim]
            action_log_probs.append(log_prob_action.cpu()) # list of [1]
            values.append(value.squeeze(0).cpu())          # list of [1]
            rewards.append(float(reward))                  # list of scalar


    # convert lists to tensors
    states = torch.cat(states, dim=0).to(DEVICE)                      # [T, state_dim]
    u_actions = torch.cat(u_actions, dim=0).to(DEVICE)                # [T, action_dim]
    action_log_probs = torch.cat(action_log_probs, dim=0).to(DEVICE)  # [T]
    values = torch.cat(values, dim=0).to(DEVICE)                      # [T]

    returns = calculate_returns(rewards, discount_factor)             # [T]
    advantages = calculate_advantages(returns, values)                # [T]

    # Ensure everything is float32
    states = states.float()
    u_actions = u_actions.float()
    action_log_probs = action_log_probs.float()
    values = values.float()
    returns = returns.float()
    advantages = advantages.float()

    return episode_reward, states, u_actions, action_log_probs, returns, advantages

# PPO update loop
def update_policy_continuous(agent,
                             states,
                             u_actions,
                             action_log_probs_old,
                             returns,
                             advantages,
                             optimizer,
                             ppo_steps,
                             epsilon,
                             entropy_coefficient,
                             batch_size=128,
                             max_grad_norm=0.5):

    # treat collected data as constants
    states = states.detach()
    u_actions = u_actions.detach()
    action_log_probs_old = action_log_probs_old.detach()
    returns = returns.detach()
    advantages = advantages.detach()

    # ensure float dtype and same device
    states = states.float().to(DEVICE)
    u_actions = u_actions.float().to(DEVICE)
    action_log_probs_old = action_log_probs_old.float().to(DEVICE)
    returns = returns.float().to(DEVICE)
    advantages = advantages.float().to(DEVICE)

    dataset = TensorDataset(states, u_actions, action_log_probs_old, returns, advantages)
    loader = DataLoader(dataset, batch_size=min(batch_size, len(states)), shuffle=True)

    total_policy_loss = 0.0
    total_value_loss = 0.0
    num_updates = 0

    agent.train()
    for _ in range(ppo_steps):
        for (batch_states, batch_u_actions, batch_logp_old, batch_returns, batch_adv) in loader:
            batch_states = batch_states.to(DEVICE)
            batch_u_actions = batch_u_actions.to(DEVICE)
            batch_logp_old = batch_logp_old.to(DEVICE)
            batch_returns = batch_returns.to(DEVICE)
            batch_adv = batch_adv.to(DEVICE)

            mean, std, value_pred = agent(batch_states)   # mean: (B, action_dim), std: (action_dim,), value: (B, 1)
            new_normal = distributions.Normal(mean, std.unsqueeze(0))

            # log prob for stored pre-squash u
            logp_u = new_normal.log_prob(batch_u_actions)               # (B, action_dim)
            logp_correction = torch.log(1 - torch.tanh(batch_u_actions).pow(2) + 1e-6)
            logp = (logp_u - logp_correction).sum(-1)  # (B,)

            # policy ratio and clipped surrogate
            policy_ratio = (logp - batch_logp_old).exp()
            surrogate1 = policy_ratio * batch_adv
            surrogate2 = torch.clamp(policy_ratio, 1.0 - epsilon, 1.0 + epsilon) * batch_adv
            surrogate = torch.min(surrogate1, surrogate2)

            # entropy (scalar)
            entropy = new_normal.entropy().sum(-1).mean()

            # losses
            policy_loss = -surrogate.mean() - entropy_coefficient * entropy
            value_pred = value_pred.squeeze(-1)
            value_loss = 0.5 * F.smooth_l1_loss(value_pred, batch_returns)

            optimizer.zero_grad()
            (policy_loss + value_loss).backward()

            # gradient clipping
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)

            optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_updates += 1

    # return average losses per optimizer step
    avg_policy_loss = total_policy_loss / max(1, num_updates)
    avg_value_loss = total_value_loss / max(1, num_updates)
    return avg_policy_loss, avg_value_loss

# Evaluation (deterministic)
def evaluate_continuous(env, agent):
    agent.eval()
    state, _ = env.reset()
    done = False
    episode_reward = 0.0
    max_action = float(env.action_space.high[0])
    while not done:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            mean, std, _ = agent(state_t)
            action = torch.tanh(mean) * max_action    # deterministic

        state, reward, terminated, truncated, _ = env.step(action.cpu().numpy().squeeze(0))
        done = bool(terminated or truncated)
        episode_reward += float(reward)
    return episode_reward

# plotting helpers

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

# Main training loop

def run_ppo(model_file=None):
    MAX_EPISODES = 3000
    DISCOUNT_FACTOR = 0.99
    REWARD_THRESHOLD = 92
    PRINT_INTERVAL = 10
    PPO_STEPS = 8
    N_TRIALS = 100
    EPSILON = 0.2
    HIDDEN_DIMENSIONS = 64
    LEARNING_RATE = 3e-4

    INITIAL_ENTROPY_COEF = 0.5
    FINAL_ENTROPY_COEF = 0.005
    DECAY_RATE = (FINAL_ENTROPY_COEF / INITIAL_ENTROPY_COEF) ** (1 / MAX_EPISODES)
    entropy_coefficient = INITIAL_ENTROPY_COEF

    train_rewards = []
    test_rewards = []
    policy_losses = []
    value_losses = []

    agent = create_agent(HIDDEN_DIMENSIONS)
    optimizer = optim.Adam(agent.parameters(), lr=LEARNING_RATE)

    for episode in range(1, MAX_EPISODES + 1):
        entropy_coefficient = max(FINAL_ENTROPY_COEF, INITIAL_ENTROPY_COEF * (DECAY_RATE ** episode))

        episode_reward, states, u_actions, actions_log_probability, returns, advantages = collect_one_episode_trajectories(env_train, agent, DISCOUNT_FACTOR)

        policy_loss, value_loss = update_policy_continuous(
            agent,
            states,
            u_actions,
            actions_log_probability,
            returns,
            advantages,
            optimizer,
            PPO_STEPS,
            EPSILON,
            entropy_coefficient)

        test_reward = evaluate_continuous(env_test, agent)

        policy_losses.append(policy_loss)
        value_losses.append(value_loss)
        train_rewards.append(episode_reward)
        test_rewards.append(test_reward)

        mean_train_rewards = np.mean(train_rewards[-N_TRIALS:])
        mean_test_rewards = np.mean(test_rewards[-N_TRIALS:])
        mean_abs_policy_loss = np.mean(np.abs(policy_losses[-N_TRIALS:]))
        mean_abs_value_loss = np.mean(np.abs(value_losses[-N_TRIALS:]))

        if episode % PRINT_INTERVAL == 0:
            print(f'Episode: {episode} | Mean Train Rewards: {mean_train_rewards:.3f} | Mean Test Rewards: {mean_test_rewards:.3f} | Mean Abs Policy Loss: {mean_abs_policy_loss:.3f} | Mean Abs Value Loss: {mean_abs_value_loss:.3f} | entropy_coefficient: {entropy_coefficient:.3f}')

        if mean_test_rewards >= REWARD_THRESHOLD:
            print(f'Reached reward threshold in {episode} episodes')
            break

    plot_train_rewards(train_rewards, REWARD_THRESHOLD)
    plot_test_rewards(test_rewards, REWARD_THRESHOLD)
    plot_losses(policy_losses, value_losses)

    # Save trained agent
    if model_file:
        torch.save(agent.state_dict(), model_file)
        print(f"✅ Model saved as {model_file}")


if __name__ == '__main__':
    run_ppo(model_file="ppo_bipedal_walker.pt")
