import torch.nn as nn
import torch.nn.functional as F

class Projector(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # Input dim is usually vision_hidden_size * 4 due to the patch merging strategy
        self.linear1 = nn.Linear(input_dim, output_dim)
        self.linear2 = nn.Linear(output_dim, output_dim)
        
    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))
