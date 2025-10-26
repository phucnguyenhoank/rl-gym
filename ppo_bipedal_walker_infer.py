import torch
import torch.nn.functional as F
import gymnasium as gym
from torch import nn, distributions

# -------------------------
# Environment & Model setup
# -------------------------
ENV_NAME = 'BipedalWalker-v3'
MODEL_PATH = 'ppo_bipedal_walker.pt'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# create a temporary training env for dimensions
env_train = gym.make(ENV_NAME)

# -------------------------
# Backbone and Actor-Critic
# -------------------------
class BackboneNetwork(nn.Module):
    def __init__(self, in_features, hidden_dimensions, out_features, dropout):
        super().__init__()
        self.layer1 = nn.Linear(in_features, hidden_dimensions)
        self.layer2 = nn.Linear(hidden_dimensions, hidden_dimensions)
        self.layer3 = nn.Linear(hidden_dimensions, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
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
        # learnable log std (initialized std=1)
        self.log_std = nn.Parameter(torch.zeros(action_dim))  # shape: (action_dim,)

    def forward(self, state):
        mean = self.actor(state)       # shape: (batch, action_dim)
        value = self.critic(state)     # shape: (batch, 1)
        std = torch.exp(self.log_std)  # shape: (action_dim,)
        return mean, std, value


def create_agent(hidden_dimensions=64, dropout=0.2):
    """Create PPO agent for BipedalWalker-v3."""
    input_features = env_train.observation_space.shape[0]
    action_dim = env_train.action_space.shape[0]
    critic_output_features = 1

    actor = BackboneNetwork(input_features, hidden_dimensions, action_dim, dropout)
    critic = BackboneNetwork(input_features, hidden_dimensions, critic_output_features, dropout)
    agent = ActorCriticContinuous(actor, critic, action_dim).to(DEVICE)
    return agent


# -------------------------
# Load trained PPO model
# -------------------------
agent = create_agent()
agent.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
agent.eval()
print("✅ Loaded trained PPO agent for BipedalWalker-v3.")

# -------------------------
# Run demo
# -------------------------
env = gym.make(ENV_NAME)
max_action = float(env.action_space.high[0])

while True:
    state, _ = env.reset()
    done = False
    total_reward = 0.0

    count = 0
    while not done:
        state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            mean, std, _ = agent(state_t)
            # Deterministic policy (mean action)
            action = torch.tanh(mean) * max_action
        action_np = action.cpu().numpy().squeeze(0)
        print(action_np)

        state, reward, terminated, truncated, _ = env.step(action_np)
        done = terminated or truncated
        count += 1
        if terminated:
            print(f"TER")
        total_reward += reward

    print(f"🎯 Episode finished with total reward: {total_reward:.2f}, T={count}")

env.close()
