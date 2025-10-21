import torch

def calculate_returns(rewards, discount_factor):
    returns = []
    cumulative_reward = 0
    for r in reversed(rewards):
        cumulative_reward = r + cumulative_reward * discount_factor
        returns.insert(0, cumulative_reward)
    returns = torch.tensor(returns, dtype=torch.float32)
    return returns

def calculate_advantages(returns, values):
    # returns: [T], values: [T]
    advantages = returns - values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return advantages

r = [-1, -1, -1, -1, -1, 0]
y = 0.99

returns = calculate_returns(r, y)
print(returns)
values = torch.tensor([0, 0, 0, 0, 0, 0])

advantages = calculate_advantages(returns, values)
print(advantages)