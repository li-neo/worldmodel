import argparse
import torch
import os
from models.vision import VAE
from models.dynamics import WorldModelTransformer
from models.agent import Controller
from train import train_vae, train_dynamics, DummyRolloutDataset
from dream import dream_trajectory, save_dream_gif

def main():
    parser = argparse.ArgumentParser(description="World Model Training and Dreaming")
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'dream'], help='Mode: train or dream')
    parser.add_argument('--epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--steps', type=int, default=50, help='Number of dream steps')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    LATENT_DIM = 64
    ACTION_DIM = 6
    
    # Initialize Models
    vae = VAE(latent_dim=LATENT_DIM).to(device)
    world_model = WorldModelTransformer(latent_dim=LATENT_DIM, action_dim=ACTION_DIM).to(device)
    controller = Controller(latent_dim=LATENT_DIM, action_dim=ACTION_DIM).to(device)

    # Checkpoints directory
    os.makedirs("checkpoints", exist_ok=True)
    vae_path = "checkpoints/vae.pth"
    wm_path = "checkpoints/world_model.pth"
    ctrl_path = "checkpoints/controller.pth"

    if args.mode == 'train':
        print("=== Starting Training Phase ===")
        # 1. Generate/Load Data
        dataset = DummyRolloutDataset(num_samples=200)
        
        # 2. Train VAE
        vae = train_vae(vae, dataset, epochs=args.epochs, device=device)
        torch.save(vae.state_dict(), vae_path)
        print(f"VAE saved to {vae_path}")
        
        # 3. Train World Model
        # In reality, we would use VAE to pre-process data into z's before training WM for efficiency
        train_dynamics(vae, world_model, dataset, epochs=args.epochs, device=device)
        torch.save(world_model.state_dict(), wm_path)
        print(f"World Model saved to {wm_path}")
        
        # 4. Train Controller (Not implemented in this demo, usually RL via PPO/CMA-ES using World Model)
        print("Controller training skipped in this demo (requires RL loop). Saving random init.")
        torch.save(controller.state_dict(), ctrl_path)

    elif args.mode == 'dream':
        print("=== Starting Dreaming Phase ===")
        # Load weights
        if os.path.exists(vae_path) and os.path.exists(wm_path):
            vae.load_state_dict(torch.load(vae_path, map_location=device))
            world_model.load_state_dict(torch.load(wm_path, map_location=device))
            if os.path.exists(ctrl_path):
                controller.load_state_dict(torch.load(ctrl_path, map_location=device))
            print("Models loaded.")
        else:
            print("Checkpoints not found, using random initialization.")

        # Initial observation (random noise for demo)
        initial_obs = torch.randn(1, 3, 64, 64).to(device)
        
        # Dream
        frames = dream_trajectory(vae, world_model, controller, initial_obs, steps=args.steps, device=device)
        save_dream_gif(frames, "dream_result.gif")

if __name__ == "__main__":
    main()
