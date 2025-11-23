import torch
import os
import matplotlib.pyplot as plt

def save_checkpoint(model, optimizer, epoch, filepath):
    """Saves model checkpoint."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, filepath)
    print(f"Checkpoint saved to {filepath}")

def load_checkpoint(model, optimizer, filepath, device='cpu'):
    """Loads model checkpoint."""
    if os.path.exists(filepath):
        checkpoint = torch.load(filepath, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Checkpoint loaded from {filepath}")
        return start_epoch
    else:
        print(f"No checkpoint found at {filepath}")
        return 0

def visualize_batch(images, title="Batch Visualization", save_path=None):
    """Visualizes a batch of images."""
    # images: (B, 3, H, W)
    images = images.detach().cpu()
    grid_size = int(images.size(0)**0.5)
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    
    for i, ax in enumerate(axes.flat):
        if i < len(images):
            img = images[i].permute(1, 2, 0).numpy()
            # Normalize to 0-1 if needed
            img = (img - img.min()) / (img.max() - img.min())
            ax.imshow(img)
            ax.axis('off')
            
    plt.suptitle(title)
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

