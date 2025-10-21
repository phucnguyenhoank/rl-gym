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
env_train = gym.make('MountainCar-v0', max_episode_steps=1000)
env_test = gym.make('MountainCar-v0', max_episode_steps=1000)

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
    
class ActorCritic(nn.Module):
    def __init__(self, actor, critic):
        super().__init__()
        self.actor = actor
        self.critic = critic
    def forward(self, state):
        action_pred = self.actor(state)
        value_pred = self.critic(state)
        return action_pred, value_pred

def create_agent(hidden_dimensions, dropout, model_file=None):
    INPUT_FEATURES = env_train.observation_space.shape[0]
    HIDDEN_DIMENSIONS = hidden_dimensions
    ACTOR_OUTPUT_FEATURES = env_train.action_space.n
    CRITIC_OUTPUT_FEATURES = 1
    DROPOUT = dropout
    actor = BackboneNetwork(
            INPUT_FEATURES, HIDDEN_DIMENSIONS, ACTOR_OUTPUT_FEATURES, DROPOUT)
    critic = BackboneNetwork(
            INPUT_FEATURES, HIDDEN_DIMENSIONS, CRITIC_OUTPUT_FEATURES, DROPOUT)
    agent = ActorCritic(actor, critic)
    if model_file:
        agent.load_state_dict(torch.load(model_file, map_location="cpu"))
    return agent

# %%
def calculate_returns(rewards, discount_factor):
    returns = []
    cumulative_reward = 0
    for r in reversed(rewards):
        cumulative_reward = r + cumulative_reward * discount_factor
        returns.insert(0, cumulative_reward)
    returns = torch.tensor(returns, dtype=torch.float32)
    return returns

# %%
def calculate_advantages(returns, values):
    # returns: [T], values: [T]
    advantages = returns - values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return advantages


# %%
def calculate_surrogate_loss(
        action_log_probs_old,
        action_log_probs_new,
        epsilon,
        advantages):
    advantages = advantages.detach()
    policy_ratios = (action_log_probs_new - action_log_probs_old).exp()
    surrogate_losses_1 = policy_ratios * advantages
    surrogate_losses_2 = torch.clamp(policy_ratios, min=1.0 - epsilon, max=1.0 + epsilon) * advantages
    surrogate_losses = torch.min(surrogate_losses_1, surrogate_losses_2)
    return surrogate_losses


# %%
def calculate_losses(surrogate_losses, entropies, entropy_coefficient, returns, value_pred):
    entropy_bonus = entropy_coefficient * entropies
    policy_loss = -(surrogate_losses + entropy_bonus).mean()
    # value_pred and returns should both be shape [batch_size]
    value_loss = 0.5 * F.smooth_l1_loss(value_pred, returns)  # keep args consistent
    return policy_loss, value_loss


# %%
def init_training():
    states = []
    actions = []
    action_log_probabilities = []
    values = []
    rewards = []
    done = False
    episode_reward = 0
    return states, actions, action_log_probabilities, values, rewards, done, episode_reward


# %%
def collect_one_episode_trajectories(env, agent, discount_factor):
    # Lists to store trajectory elements
    states, actions, action_log_probs, values, rewards, done, episode_reward = init_training()
    state, _ = env.reset()
    agent.train()

    while not done:
        # Convert current state to a 1xstate_dim tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0)  # shape: [1, state_dim]

        # Get action distribution from policy
        action_pred, value_pred = agent(state_tensor)  # tensors: [1, num_actions], [1, 1]
        action_probs = F.softmax(action_pred, dim=-1)
        dist = distributions.Categorical(action_probs)

        # Sample action
        action = dist.sample()               # tensor: [1]
        log_prob = dist.log_prob(action)     # tensor: [1]
        
        # Step environment
        state, reward, terminated, truncated, _ = env.step(action.item())
        episode_reward += reward
        done = terminated or truncated

        if terminated:
            print('TERMINATED')

        # Store trajectory
        states.append(state_tensor)           # list of [1, state_dim]
        actions.append(action)                # list of [1]
        action_log_probs.append(log_prob)     # list of [1]
        values.append(value_pred[0])          # [1]
        rewards.append(reward)                # list of scalar floats

    # Convert lists to tensors for training
    states = torch.cat(states, dim=0)                # [num_steps, state_dim]
    actions = torch.cat(actions, dim=0)              # [num_steps]
    action_log_probs = torch.cat(action_log_probs)   # [num_steps]
    values = torch.cat(values)                       # [num_steps]
    returns = calculate_returns(rewards, discount_factor)  # [num_steps]
    advantages = calculate_advantages(returns, values)     # [num_steps]

    return episode_reward, states, actions, action_log_probs, advantages, returns


# %%
def update_policy(
        agent,
        states,
        actions,
        action_log_probs_old,
        advantages,
        returns,
        optimizer,
        ppo_steps,
        epsilon,
        entropy_coefficient,
        batch_size=64):
    device = next(agent.parameters()).device
    # ensure tensors are float/dtype and detached
    action_log_probs_old = action_log_probs_old.detach()
    actions = actions.detach()
    advantages = advantages.detach()
    returns = returns.detach()

    dataset = TensorDataset(states, actions, action_log_probs_old, advantages, returns)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    total_policy_loss = 0.0
    total_value_loss = 0.0
    n_updates = 0

    for _ in range(ppo_steps):
        for (batch_states, batch_actions, batch_logp_old, batch_adv, batch_returns) in loader:
            # move to device
            batch_states = batch_states.to(device)
            batch_actions = batch_actions.to(device)
            batch_logp_old = batch_logp_old.to(device)
            batch_adv = batch_adv.to(device)
            batch_returns = batch_returns.to(device)

            action_preds, value_preds = agent(batch_states)   # [B, n_actions], [B,1]
            value_preds = value_preds.squeeze(-1)             # [B]

            action_probs = F.softmax(action_preds, dim=-1)
            dist_new = distributions.Categorical(action_probs)
            entropies = dist_new.entropy()                    # [B]
            batch_logp_new = dist_new.log_prob(batch_actions) # [B]

            surrogate = calculate_surrogate_loss(batch_logp_old, batch_logp_new, epsilon, batch_adv)

            policy_loss, value_loss = calculate_losses(surrogate, entropies, entropy_coefficient, batch_returns, value_preds)

            loss = policy_loss + value_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            n_updates += 1

    # return average per update
    if n_updates == 0:
        return 0.0, 0.0
    return total_policy_loss / n_updates, total_value_loss / n_updates


# %%
def evaluate(env, agent):
    agent.eval()
    rewards = []
    done = False
    episode_reward = 0
    state, _ = env.reset()
    while not done:
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            action_pred, _ = agent(state)
            action_prob = F.softmax(action_pred, dim=-1)
        action = torch.argmax(action_prob, dim=-1)
        state, reward, terminated, truncated, _ = env.step(action.item())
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
    MAX_EPISODES = 1000
    DISCOUNT_FACTOR = 0.99
    REWARD_THRESHOLD = 0
    PRINT_INTERVAL = 10
    PPO_STEPS = 8
    N_TRIALS = 100
    EPSILON = 0.2

    INITIAL_ENTROPY_COEF = 0.03
    FINAL_ENTROPY_COEF = 0.01
    DECAY_RATE = (FINAL_ENTROPY_COEF / INITIAL_ENTROPY_COEF) ** (1 / MAX_EPISODES)
    entropy_coefficient = INITIAL_ENTROPY_COEF

    HIDDEN_DIMENSIONS = 64
    DROPOUT = 0.2
    LEARNING_RATE = 3e-4
    train_rewards = []
    test_rewards = []
    policy_losses = []
    value_losses = []
    agent = create_agent(HIDDEN_DIMENSIONS, DROPOUT, "ppo_mountain.pt")
    optimizer = optim.Adam(agent.parameters(), lr=LEARNING_RATE)
    for episode in range(1, MAX_EPISODES+1):
        entropy_coefficient = max(FINAL_ENTROPY_COEF, INITIAL_ENTROPY_COEF * (DECAY_RATE ** episode))

        episode_reward, states, actions, action_log_probs, advantages, returns = collect_one_episode_trajectories(
                env_train,
                agent,
                DISCOUNT_FACTOR)
        avg_policy_loss, avg_value_loss = update_policy(
                agent,
                states,
                actions,
                action_log_probs,
                advantages,
                returns,
                optimizer,
                PPO_STEPS,
                EPSILON,
                entropy_coefficient)
        test_reward = evaluate(env_test, agent)

        policy_losses.append(avg_policy_loss)
        value_losses.append(avg_value_loss)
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
    torch.save(agent.state_dict(), "ppo_mountain-car.pt")
    print("✅ Model saved as ppo_mountain-car.pt")

run_ppo()
# %%
