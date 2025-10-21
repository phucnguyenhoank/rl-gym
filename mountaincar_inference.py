import torch
import torch.nn.functional as F
import torch.nn as nn
import gymnasium as gym
import numpy as np

ENV_NAME = 'MountainCar-v0'

class BackboneNetwork(nn.Module):
    def __init__(self, in_features, hidden_dimensions, out_features, dropout):
        super().__init__()
        self.layer1 = nn.Linear(in_features, hidden_dimensions)
        self.layer2 = nn.Linear(hidden_dimensions, hidden_dimensions)
        self.layer3 = nn.Linear(hidden_dimensions, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.layer1(x.float()))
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
    env = gym.make(ENV_NAME)
    in_features = env.observation_space.shape[0]
    out_features = env.action_space.n
    return ActorCritic(
        BackboneNetwork(in_features, hidden_dimensions, out_features, dropout),
        BackboneNetwork(in_features, hidden_dimensions, 1, dropout)
    )

agent = create_agent()
agent.load_state_dict(torch.load("ppo_mountain-car.pt", map_location="cpu"))
agent.eval()
print("✅ Loaded trained agent.")

env = gym.make(ENV_NAME, render_mode='human')

running = True

while running:

    state, _ = env.reset()
    done = False
    episode_reward = 0

    while not done:
        # single line to convert state and get action
        action_to_env = int(np.argmax(agent(torch.from_numpy(np.array(state, dtype=np.float32)).unsqueeze(0))[0].detach().numpy(), axis=-1))

        state, reward, terminated, truncated, _ = env.step(action_to_env)
        done = terminated or truncated
        if truncated:
            running = False
        episode_reward += reward

    print(f"🎯 Episode finished with reward: {episode_reward}")
env.close()
