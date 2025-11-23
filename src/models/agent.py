import torch
import torch.nn as nn

class Controller(nn.Module):
    """
    Simple Policy Network (Controller).
    Decides action based on current latent state z and world model state h.
    """
    def __init__(self, latent_dim=64, hidden_dim=256, action_dim=6):
        super(Controller, self).__init__()
        # Input: Latent state (from VAE) + Hidden state context (from Transformer)
        # Note: If using Transformer, 'hidden_dim' might be d_model
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh() # Assuming continuous actions -1 to 1
        )

    def forward(self, z, h):
        # z: (Batch, Latent_Dim)
        # h: (Batch, Hidden_Dim) - Context from World Model
        combined = torch.cat([z, h], dim=1)
        action = self.fc(combined)
        return action

