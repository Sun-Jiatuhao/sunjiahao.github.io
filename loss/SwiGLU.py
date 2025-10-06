import torch
import torch.nn.functional as F
import torch.nn as nn

class SwiGLU(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().init()
        self.project_in = nn.Linear(input_dim, hidden_dim * 2)
        self.project_out = nn.Linear(hidden_dim, input_dim)
    
    def forward(self, x):
        x_proj = self.project_in(x)
        x1, x2 = x_proj.chunk(2, dim=-1)
        m = F.silu(x2) * x1
        return self.project_out(m)