import torch
import torch.nn.functional as F
import gymnasium as gym
from torch import nn, distributions

ENV_NAME = 'MountainCarContinuous-v0'

# --- Define the same networks as during training ---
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
        return self.layer3(x)

# class ActorCritic(nn.Module):
#     def __init__(self, actor, critic):
#         super().__init__()
#         self.actor = actor
#         self.critic = critic
#     def forward(self, state):
#         return self.actor(state), self.critic(state)

# def create_agent(hidden_dimensions=64, dropout=0.2):
#     env = gym.make(ENV_NAME)
#     in_features = env.observation_space.shape[0]
#     out_features = env.action_space.n
#     actor = BackboneNetwork(in_features, hidden_dimensions, out_features, dropout)
#     critic = BackboneNetwork(in_features, hidden_dimensions, 1, dropout)
#     return ActorCritic(actor, critic)

  
class ActorCriticContinuous(nn.Module):
    def __init__(self, actor, critic, action_dim):
        super().__init__()
        self.actor = actor
        self.critic = critic
        # learnable log std (initialized small)
        self.log_std = nn.Parameter(torch.zeros(action_dim) - 0.5)  # shape: (action_dim,)
    def forward(self, state):
        mean = self.actor(state)                 # shape: (batch, action_dim)
        value = self.critic(state)               # shape: (batch, 1)
        std = torch.exp(self.log_std)            # shape: (action_dim,)
        return mean, std, value

def create_agent_continuous(hidden_dimensions=64, dropout=0.2):
    env = gym.make(ENV_NAME)
    INPUT_FEATURES = env.observation_space.shape[0]
    ACTION_DIM = env.action_space.shape[0]
    CRITIC_OUTPUT_FEATURES = 1
    actor = BackboneNetwork(INPUT_FEATURES, hidden_dimensions, ACTION_DIM, dropout)
    critic = BackboneNetwork(INPUT_FEATURES, hidden_dimensions, CRITIC_OUTPUT_FEATURES, dropout)
    agent = ActorCriticContinuous(actor, critic, ACTION_DIM)
    return agent

# --- Load trained model ---
agent = create_agent_continuous()
agent.load_state_dict(torch.load("ppo_mountaincar_cont.pt", map_location="cpu"))
agent.eval()
print("✅ Loaded trained agent.")

# --- Create environment with render ---
env = gym.make(ENV_NAME, render_mode='human')

while True:
        
    # --- Run inference / demonstration ---
    state, _ = env.reset()
    max_action = float(env.action_space.high[0])
    done = False
    episode_reward = 0

    while not done:
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            mean, std, _ = agent(state_t)
            action = torch.tanh(mean) * max_action    # deterministic
        action_to_env = action.cpu().numpy().squeeze(0)
        state, reward, terminated, truncated, _ = env.step(action_to_env)
        if truncated:
            print('truncated')
        done = terminated or truncated
        episode_reward += reward

    print(f"🎯 Episode finished with reward: {episode_reward}")
env.close()
