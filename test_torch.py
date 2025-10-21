import torch
import torch.nn as nn

    
a = torch.tensor(1.3)
b = torch.tensor(2.3, requires_grad=True)
b_detach = b.detach()
c = a * b

c.backward()

print(b)
print(b.grad)