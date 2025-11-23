import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class WorldModelTransformer(nn.Module):
    """
    Transformer-based Dynamic Model.
    Predicts next latent state z_{t+1} given history of z and actions a.
    """
    def __init__(self, latent_dim=64, action_dim=6, d_model=256, nhead=4, num_layers=4):
        super(WorldModelTransformer, self).__init__()
        self.model_type = 'Transformer'
        
        # Input embedding: Combine z and a
        self.input_proj = nn.Linear(latent_dim + action_dim, d_model)
        
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer Encoder (We treat the sequence as context)
        # Using TransformerEncoder because we process the whole sequence to predict next step, 
        # but in causal setting we need masking.
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=512, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # Output head: Predict next z (Mean and LogVar for stochasticity)
        self.predict_mu = nn.Linear(d_model, latent_dim)
        self.predict_logvar = nn.Linear(d_model, latent_dim)
        
        self.d_model = d_model

    def forward(self, z_seq, a_seq, src_mask=None):
        """
        z_seq: (Seq_Len, Batch, Latent_Dim)
        a_seq: (Seq_Len, Batch, Action_Dim)
        """
        # Concatenate z and a
        x = torch.cat([z_seq, a_seq], dim=-1)
        
        # Project to d_model
        x = self.input_proj(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        
        # Causal Masking (if not provided) to prevent looking ahead
        if src_mask is None:
            mask = torch.triu(torch.ones(len(x), len(x)) * float('-inf'), diagonal=1)
            src_mask = mask.to(x.device)
            
        output = self.transformer_encoder(x, mask=src_mask)
        
        # Predict next state for each step
        mu = self.predict_mu(output)
        logvar = self.predict_logvar(output)
        
        return mu, logvar

