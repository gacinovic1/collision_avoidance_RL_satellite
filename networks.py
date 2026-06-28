import torch.nn as nn
import numpy as np
import torch
import torch.nn.functional as F


class NN_PPO(nn.Module):
    def __init__(self, n_inputs, n_outputs, hidden_dim_1 = 256, hidden_dim_2 = 128) -> None:
        super().__init__()

        self.backbone = nn.Sequential(nn.Linear(n_inputs, hidden_dim_1) , nn.ReLU())
        self.actor_FC = nn.Sequential(nn.Linear(hidden_dim_1, hidden_dim_2) , nn.ReLU(),nn.Linear(hidden_dim_2, hidden_dim_2) , nn.ReLU())

        self.alpha_head = nn.Sequential(nn.Linear(hidden_dim_2, n_outputs), nn.Softplus())
        self.beta_head  = nn.Sequential(nn.Linear(hidden_dim_2, n_outputs), nn.Softplus())

        self.critic = nn.Sequential(nn.Linear(hidden_dim_1, hidden_dim_2), nn.ReLU(), nn.Linear(hidden_dim_2, 1))

    def forward(self, x):
        x = self.backbone(x)
        V = self.critic(x)

        x = self.actor_FC(x)
        alpha = self.alpha_head(x) + 1
        beta  = self.beta_head(x)  + 1

        return alpha, beta, V
    
    
class NN_REINFORCE(nn.Module):
    def __init__(self, n_inputs, n_outputs, hidden_dim_1 = 256, hidden_dim_2 = 128) -> None:
        super().__init__()

        self.backbone = nn.Sequential(nn.Linear(n_inputs, hidden_dim_1) , nn.ReLU())
        self.actor_FC = nn.Sequential(nn.Linear(hidden_dim_1, hidden_dim_2) , nn.ReLU(),nn.Linear(hidden_dim_2, hidden_dim_2) , nn.ReLU())

        self.alpha_head = nn.Sequential(nn.Linear(hidden_dim_2, n_outputs), nn.Softplus())
        self.beta_head  = nn.Sequential(nn.Linear(hidden_dim_2, n_outputs), nn.Softplus())


    def forward(self, x):
        x = self.backbone(x)

        x = self.actor_FC(x)
        alpha = self.alpha_head(x) + 1
        beta  = self.beta_head(x)  + 1

        return alpha, beta
    
 