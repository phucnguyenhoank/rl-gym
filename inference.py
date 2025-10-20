import torch
import torch.nn.functional as F
import gymnasium as gym
from torch import nn, distributions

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

class ActorCritic(nn.Module):
    def __init__(self, actor, critic):
        super().__init__()
        self.actor = actor
        self.critic = critic
    def forward(self, state):
        return self.actor(state), self.critic(state)

def create_agent(hidden_dimensions=64, dropout=0.2):
    env = gym.make('CartPole-v1')
    in_features = env.observation_space.shape[0]
    out_features = env.action_space.n
    actor = BackboneNetwork(in_features, hidden_dimensions, out_features, dropout)
    critic = BackboneNetwork(in_features, hidden_dimensions, 1, dropout)
    return ActorCritic(actor, critic)

# --- Load trained model ---
agent = create_agent()
agent.load_state_dict(torch.load("ppo_cartpole.pt", map_location="cpu"))
agent.eval()
print("✅ Loaded trained agent.")

# --- Create environment with render ---
env = gym.make('CartPole-v1', render_mode='human')

# --- Run inference / demonstration ---
state, _ = env.reset()
done = False
episode_reward = 0

while not done:
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        action_pred, _ = agent(state_t)
        action_prob = F.softmax(action_pred, dim=-1)
        action = torch.argmax(action_prob, dim=-1).item()
    state, reward, terminated, truncated, _ = env.step(action)
    if truncated:
        print("truncated")
    done = terminated or truncated
    episode_reward += reward

print(f"🎯 Episode finished with reward: {episode_reward}")
env.close()
