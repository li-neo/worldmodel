import torch
import matplotlib.pyplot as plt
from models.vision import VAE
from models.dynamics import WorldModelTransformer
from models.agent import Controller

def dream_trajectory(vae, world_model, controller, initial_obs, steps=50, device='cpu'):
    """
    Simulate a trajectory in the 'dream' (latent space) using the World Model.
    """
    vae.eval()
    world_model.eval()
    controller.eval()
    
    # 1. Encode initial observation
    with torch.no_grad():
        # initial_obs: (1, 3, 64, 64)
        mu, logvar = vae.encoder(initial_obs.to(device))
        z = vae.reparameterize(mu, logvar) # (1, Latent)
        
        # Initialize history for Transformer
        # In a real efficient impl, we'd use KV-caching or state passing.
        # Here we just accumulate history for simplicity.
        z_history = z.unsqueeze(0) # (Seq=1, Batch=1, Latent)
        a_history = torch.zeros(0, 1, 6).to(device) # Empty action history
        
        decoded_images = []
        
        print(f"Starting Dream for {steps} steps...")
        for t in range(steps):
            # 2. Controller chooses action based on current z
            # Ideally Controller needs hidden state context.
            # For now, we pass the last z.
            current_z = z_history[-1]
            
            # Create a dummy hidden state or use transformer output if we had it from prev step
            # For simplicity in this demo, we just use zero-context
            dummy_h = torch.zeros(1, 256).to(device) 
            
            action = controller(current_z, dummy_h) # (1, Action)
            
            # 3. World Model predicts next z
            # Input: Sequence so far
            # Note: This is O(N^2) without caching, fine for short dreams.
            # We need to append action to history for the 'past' 
            # (Transformer takes z_{0:t} and a_{0:t} to predict z_{1:t+1})
            
            current_a = action.unsqueeze(0) # (1, 1, Action)
            
            # If first step, we just have initial z, we need an initial action placeholder or just start prediction
            # Standard causal transformer: input [z0], [a0] -> predict [z1]
            if a_history.size(0) == 0:
                # For the very first step, we need an action associated with z0 to predict z1
                # The controller just gave us a0 based on z0
                a_history = current_a
            else:
                a_history = torch.cat([a_history, current_a], dim=0)
            
            # Predict
            # We feed in full history z_{0:t} and a_{0:t}
            # Output corresponds to predictions for z_{1:t+1}
            mu_next, logvar_next = world_model(z_history, a_history)
            
            # Take the last step prediction as the new state z_{t+1}
            next_z_dist_mu = mu_next[-1]
            next_z_dist_logvar = logvar_next[-1]
            
            # Sample next z
            std = torch.exp(0.5 * next_z_dist_logvar)
            next_z = next_z_dist_mu + torch.randn_like(std) * std
            
            # Append to history for next iteration
            z_history = torch.cat([z_history, next_z.unsqueeze(0)], dim=0)
            
            # Decode to visualize
            recon_img = vae.decoder(next_z)
            decoded_images.append(recon_img.cpu().squeeze(0)) # Remove batch dim
            
    return decoded_images

def save_dream_gif(images, filename="dream.gif"):
    # Helper to save sequence of tensors as gif
    # images: list of (3, 64, 64) tensors
    try:
        import imageio
        # Convert to numpy [0, 255] uint8
        frames = []
        for img in images:
            # img is (C, H, W), permute to (H, W, C)
            ndarr = img.permute(1, 2, 0).numpy()
            ndarr = (ndarr * 255).astype('uint8')
            frames.append(ndarr)
        imageio.mimsave(filename, frames, fps=10)
        print(f"Dream saved to {filename}")
    except ImportError:
        print("imageio not installed, skipping GIF save.")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Hyperparams
    LATENT_DIM = 64
    ACTION_DIM = 6
    
    # Load Models (Randomly initialized for demo)
    vae = VAE(latent_dim=LATENT_DIM).to(device)
    world_model = WorldModelTransformer(latent_dim=LATENT_DIM, action_dim=ACTION_DIM).to(device)
    controller = Controller(latent_dim=LATENT_DIM, action_dim=ACTION_DIM).to(device)
    
    # Dummy Initial Observation
    initial_obs = torch.randn(1, 3, 64, 64).to(device)
    
    # Run Dream
    dream_frames = dream_trajectory(vae, world_model, controller, initial_obs, steps=20, device=device)
    
    # Save
    save_dream_gif(dream_frames, "worldmodel/dream_output.gif")
