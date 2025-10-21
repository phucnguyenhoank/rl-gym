import torch
import torch.nn as nn
import torch.distributions as distributions

mean = torch.tensor([[3.2], [2.2]])
std = torch.tensor([0.2])
normal = distributions.Normal(mean, std.unsqueeze(0))

u = normal.rsample()
print(u)