import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from models.vision import VAE
from models.dynamics import WorldModelTransformer
import numpy as np

# Dummy Dataset for demonstration
class DummyRolloutDataset(Dataset):
    def __init__(self, seq_len=32, num_samples=100):
        self.data = []
        for _ in range(num_samples):
            # Random images (B, 3, 64, 64) and actions
            obs = torch.randn(seq_len, 3, 64, 64)
            actions = torch.randn(seq_len, 6)
            self.data.append((obs, actions))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def train_vae(vae, dataset, epochs=5, device='cpu'):
    optimizer = optim.Adam(vae.parameters(), lr=1e-3)
    vae.train()
    print("Training VAE...")
    
    for epoch in range(epochs):
        total_loss = 0
        for obs_seq, _ in dataset:
            # Flatten sequence to batch
            obs_batch = obs_seq.view(-1, 3, 64, 64).to(device)
            
            optimizer.zero_grad()
            recon, mu, logvar = vae(obs_batch)
            
            # VAE Loss: Recon + KLD
            recon_loss = torch.nn.functional.mse_loss(recon, obs_batch, reduction='sum')
            kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kld_loss
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}, VAE Loss: {total_loss/len(dataset)}")
    return vae

def train_dynamics(vae, world_model, dataset, epochs=5, device='cpu'):
    optimizer = optim.Adam(world_model.parameters(), lr=1e-3)
    world_model.train()
    vae.eval()
    print("Training World Model...")
    
    for epoch in range(epochs):
        total_loss = 0
        for obs_seq, action_seq in dataset:
            obs_seq = obs_seq.to(device) # (Seq, 3, 64, 64)
            action_seq = action_seq.to(device) # (Seq, Action_Dim)
            
            with torch.no_grad():
                # Encode observations to latent z
                # Reshape for VAE: (Seq*B, ...) -> (Seq, B, ...)
                # Here batch size is 1 for simplicity of the loop, usually (B, Seq, ...)
                # Let's assume data loader gives (B, Seq, ...) but here we iterated raw list
                # For this dummy: obs_seq is (Seq, 3, 64, 64)
                mu, logvar = vae.encoder(obs_seq)
                z_seq = vae.reparameterize(mu, logvar) # (Seq, Latent)
                
                # Prepare inputs/targets for transformer
                # Input: z_0...z_{T-1}, a_0...a_{T-1}
                # Target: z_1...z_T
                input_z = z_seq[:-1].unsqueeze(1) # (Seq-1, 1, Latent) for Transformer (S, B, E)
                input_a = action_seq[:-1].unsqueeze(1)
                target_z = z_seq[1:].unsqueeze(1)
            
            optimizer.zero_grad()
            pred_mu, pred_logvar = world_model(input_z, input_a)
            
            # Loss: Gaussian Negative Log Likelihood
            # minimize 0.5 * (logvar + (target - mu)^2 / exp(logvar))
            loss = 0.5 * torch.sum(pred_logvar + (target_z - pred_mu)**2 / torch.exp(pred_logvar))
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}, Dynamics Loss: {total_loss/len(dataset)}")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Hyperparams
    LATENT_DIM = 64
    ACTION_DIM = 6
    
    # Initialize Models
    vae = VAE(latent_dim=LATENT_DIM).to(device)
    world_model = WorldModelTransformer(latent_dim=LATENT_DIM, action_dim=ACTION_DIM).to(device)
    
    # Dummy Data
    dataset = DummyRolloutDataset()
    
    # Train Pipeline
    train_vae(vae, dataset, device=device)
    train_dynamics(vae, world_model, dataset, device=device)
    
    print("Training Complete. Models ready for Controller training.")

