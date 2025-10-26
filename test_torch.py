import torch
import torch.nn as nn
import torch.distributions as distributions

# mean = torch.tensor(0.0)
# std = torch.tensor(1.0)
batch_size = 5
action_dim = 2
mean = torch.zeros(batch_size, action_dim)
std = torch.ones(batch_size, action_dim)

normal = distributions.Normal(mean, std)

u = normal.rsample()
print(u)
print(u.shape)
print(normal.entropy())