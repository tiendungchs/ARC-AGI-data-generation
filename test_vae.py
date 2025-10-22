import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from VAE import VAE, ImageDataset
import os
from pathlib import Path

color_map = {
  -1: "#ffffff",
  0: "#000000",
  1: "#1E93FF",
  2: "#F93C31",
  3: "#4FCC30",
  4: "#FFDC00",
  5: "#999999",
  6: "#E53AA3",
  7: "#FF851B",
  8: "#87D8F1",
  9: "#921231",
}

def create_custom_colormap():
    """Create a custom colormap from the color_map dictionary."""
    colors = [color_map[i] for i in range(-1, 10)]
    return ListedColormap(colors)

def rescale_image(img):
    """Rescale image from [0, 1] to [-1, 9] and convert to integer."""
    rescaled = img * 10 - 1
    rescaled = np.clip(rescaled, -1, 9)
    return np.round(rescaled).astype(int)

def create_output_dir(output_dir='vae_results'):
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir

def load_vae_model(model_path, input_channels=1, latent_dim=32, device='cuda'):
    """Load a trained VAE model from checkpoint."""
    model = VAE(input_channels=input_channels, latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_path}")
    return model

def test_reconstruction(model, dataset, num_samples=10, device='cuda', output_dir='vae_results'):
    """Test reconstruction quality on random samples from the dataset."""
    model.eval()
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    # Create custom colormap
    custom_cmap = create_custom_colormap()
    
    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 2, 4))
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            # Get original image
            original = dataset[idx].unsqueeze(0).to(device)
            
            # Reconstruct
            reconstructed, mu, logvar = model(original)
            
            # Move to CPU and convert to numpy
            original_np = original.squeeze().cpu().numpy()
            original_np = rescale_image(original_np)
            reconstructed_np = reconstructed.squeeze().cpu().numpy()
            reconstructed_np = rescale_image(reconstructed_np)

            # Plot original
            axes[0, i].imshow(original_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[0, i].axis('off')
            if i == 0:
                axes[0, i].set_title('Original', fontsize=10)
            
            # Plot reconstruction
            axes[1, i].imshow(reconstructed_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[1, i].axis('off')
            if i == 0:
                axes[1, i].set_title('Reconstructed', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'reconstruction_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"Saved reconstruction comparison to {output_dir}/reconstruction_comparison.png")
    plt.close()

def test_generation(model, num_samples=16, latent_dim=32, device='cuda', output_dir='vae_results'):
    """Generate new images from random latent vectors."""
    model.eval()
    
    # Create custom colormap
    custom_cmap = create_custom_colormap()
    
    # Determine grid size
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 2, grid_size * 2))
    axes = axes.flatten()
    
    with torch.no_grad():
        # Sample from standard normal distribution
        z = torch.randn(num_samples, latent_dim).to(device)
        generated = model.decode(z)
        
        for i in range(num_samples):
            img = generated[i].squeeze().cpu().numpy()
            img = rescale_image(img)
            axes[i].imshow(img, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[i].axis('off')
        
        # Hide extra subplots
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
    
    plt.suptitle('Generated Images from Random Latent Vectors', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'generated_samples.png'), dpi=150, bbox_inches='tight')
    print(f"Saved generated samples to {output_dir}/generated_samples.png")
    plt.close()

def test_latent_interpolation(model, dataset, device='cuda', output_dir='vae_results', num_steps=10):
    """Interpolate between two images in latent space."""
    model.eval()
    
    # Create custom colormap
    custom_cmap = create_custom_colormap()
    
    # Select two random images
    idx1, idx2 = np.random.choice(len(dataset), 2, replace=False)
    img1 = dataset[idx1].unsqueeze(0).to(device)
    img2 = dataset[idx2].unsqueeze(0).to(device)
    
    with torch.no_grad():
        # Encode both images
        mu1, _ = model.encode(img1)
        mu2, _ = model.encode(img2)
        
        # Create interpolation steps
        alphas = np.linspace(0, 1, num_steps)
        
        fig, axes = plt.subplots(1, num_steps, figsize=(num_steps * 2, 2))
        
        for i, alpha in enumerate(alphas):
            # Interpolate in latent space
            z_interp = (1 - alpha) * mu1 + alpha * mu2
            
            # Decode
            img_interp = model.decode(z_interp)
            img_np = img_interp.squeeze().cpu().numpy()
            img_np = rescale_image(img_np)
            
            axes[i].imshow(img_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[i].axis('off')
            axes[i].set_title(f'{alpha:.1f}', fontsize=8)
    
    plt.suptitle('Latent Space Interpolation', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latent_interpolation.png'), dpi=150, bbox_inches='tight')
    print(f"Saved latent interpolation to {output_dir}/latent_interpolation.png")
    plt.close()

def compute_reconstruction_metrics(model, dataset, num_samples=100, device='cuda'):
    """Compute reconstruction metrics (MSE, MAE)."""
    model.eval()
    
    mse_list = []
    mae_list = []
    
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    with torch.no_grad():
        for idx in indices:
            original = dataset[idx].unsqueeze(0).to(device)
            reconstructed, _, _ = model(original)
            
            # Compute MSE
            mse = torch.mean((original - reconstructed) ** 2).item()
            mse_list.append(mse)
            
            # Compute MAE
            mae = torch.mean(torch.abs(original - reconstructed)).item()
            mae_list.append(mae)
    
    avg_mse = np.mean(mse_list)
    avg_mae = np.mean(mae_list)
    std_mse = np.std(mse_list)
    std_mae = np.std(mae_list)
    
    print(f"\nReconstruction Metrics (n={len(indices)}):")
    print(f"  MSE: {avg_mse:.6f} ± {std_mse:.6f}")
    print(f"  MAE: {avg_mae:.6f} ± {std_mae:.6f}")
    
    return avg_mse, avg_mae, mse_list, mae_list

def visualize_latent_space_2d(model, dataset, num_samples=500, device='cuda', output_dir='vae_results'):
    """Visualize latent space in 2D using PCA if latent_dim > 2."""
    model.eval()
    
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    latent_vectors = []
    
    with torch.no_grad():
        for idx in indices:
            img = dataset[idx].unsqueeze(0).to(device)
            mu, _ = model.encode(img)
            latent_vectors.append(mu.cpu().numpy())
    
    latent_vectors = np.concatenate(latent_vectors, axis=0)  # Shape: (num_samples, latent_dim)
    
    # If latent_dim > 2, use PCA to reduce to 2D
    if latent_vectors.shape[1] > 2:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        latent_2d = pca.fit_transform(latent_vectors)
        title = f'Latent Space (PCA projection, explained variance: {pca.explained_variance_ratio_.sum():.2%})'
    else:
        latent_2d = latent_vectors
        title = 'Latent Space (2D)'
    
    # Visualize
    plt.figure(figsize=(10, 8))
    plt.scatter(latent_2d[:, 0], latent_2d[:, 1], alpha=0.5, s=10)
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latent_space_2d.png'), dpi=150, bbox_inches='tight')
    print(f"Saved latent space visualization to {output_dir}/latent_space_2d.png")
    plt.close()

def save_comparison_grid(model, dataset, num_samples=25, device='cuda', output_dir='vae_results'):
    """Create a large comparison grid of original vs reconstructed images."""
    model.eval()
    
    # Create custom colormap
    custom_cmap = create_custom_colormap()
    
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    fig, axes = plt.subplots(grid_size * 2, grid_size, figsize=(grid_size * 2, grid_size * 4))
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            row = (i // grid_size) * 2
            col = i % grid_size
            
            # Get original image
            original = dataset[idx].unsqueeze(0).to(device)
            
            # Reconstruct
            reconstructed, _, _ = model(original)
            
            # Move to CPU and convert to numpy
            original_np = original.squeeze().cpu().numpy()
            original_np = rescale_image(original_np)
            reconstructed_np = reconstructed.squeeze().cpu().numpy()
            reconstructed_np = rescale_image(reconstructed_np)
            
            # Plot original
            axes[row, col].imshow(original_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[row, col].axis('off')
            
            # Plot reconstruction
            axes[row + 1, col].imshow(reconstructed_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[row + 1, col].axis('off')
    
    # Hide extra subplots
    for i in range(num_samples, grid_size * grid_size):
        row = (i // grid_size) * 2
        col = i % grid_size
        axes[row, col].axis('off')
        axes[row + 1, col].axis('off')
    
    plt.suptitle('Reconstruction Grid (Top: Original, Bottom: Reconstructed)', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'reconstruction_grid.png'), dpi=150, bbox_inches='tight')
    print(f"Saved reconstruction grid to {output_dir}/reconstruction_grid.png")
    plt.close()

def test_latent_sampling_grid(model, latent_dim=32, device='cuda', output_dir='vae_results', grid_size=10):
    """Sample latent space systematically in a grid (for 2D latent space) or randomly."""
    model.eval()
    
    # Create custom colormap
    custom_cmap = create_custom_colormap()
    
    if latent_dim == 2:
        # For 2D latent space, create a grid
        range_vals = np.linspace(-3, 3, grid_size)
        z_grid = []
        
        for z1 in range_vals:
            for z2 in range_vals:
                z_grid.append([z1, z2])
        
        z_grid = torch.FloatTensor(z_grid).to(device)
    else:
        # For higher dimensional latent space, sample randomly
        num_samples = grid_size * grid_size
        z_grid = torch.randn(num_samples, latent_dim).to(device)
    
    with torch.no_grad():
        generated = model.decode(z_grid)
        
        fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 1.5, grid_size * 1.5))
        axes = axes.flatten()
        
        for i in range(len(generated)):
            img = generated[i].squeeze().cpu().numpy()
            img = rescale_image(img)
            axes[i].imshow(img, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[i].axis('off')
    
    if latent_dim == 2:
        plt.suptitle('Latent Space Grid Sampling (2D)', fontsize=14)
    else:
        plt.suptitle(f'Random Latent Space Sampling ({latent_dim}D)', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latent_sampling_grid.png'), dpi=150, bbox_inches='tight')
    print(f"Saved latent sampling grid to {output_dir}/latent_sampling_grid.png")
    plt.close()

def main():
    """Main testing function."""
    # Configuration
    LATENT_DIM = 32
    INPUT_CHANNELS = 1
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {DEVICE}")
    
    # Create output directory
    output_dir = create_output_dir('vae_results')
    
    # Load datasets
    print("\nLoading datasets...")
    images = np.load('arc_agi_img_dataset.npy')
    dataset = ImageDataset(images)
    dataset.images = dataset.images.to(DEVICE)
    print(f"Original dataset size: {len(dataset)}")
    
    images_aug = np.load('arc_agi_augmented_img_dataset.npy')
    dataset_aug = ImageDataset(images_aug)
    dataset_aug.images = dataset_aug.images.to(DEVICE)
    print(f"Augmented dataset size: {len(dataset_aug)}")
    
    # Test both models
    model_paths = [
        ('vae_model.pth', dataset, 'vae_results/original'),
        ('vae_model_aug.pth', dataset_aug, 'vae_results/augmented')
    ]
    
    for model_path, test_dataset, result_dir in model_paths:
        if not os.path.exists(model_path):
            print(f"\nSkipping {model_path} - file not found")
            continue
        
        print(f"\n{'='*60}")
        print(f"Testing model: {model_path}")
        print(f"{'='*60}")
        
        # Create subdirectory for this model
        create_output_dir(result_dir)
        
        # Load model
        model = load_vae_model(model_path, INPUT_CHANNELS, LATENT_DIM, DEVICE)
        
        # Test 1: Reconstruction quality
        print("\n1. Testing reconstruction quality...")
        test_reconstruction(model, test_dataset, num_samples=10, device=DEVICE, output_dir=result_dir)
        
        # Test 2: Generate new samples
        print("\n2. Generating new samples...")
        test_generation(model, num_samples=16, latent_dim=LATENT_DIM, device=DEVICE, output_dir=result_dir)
        
        # Test 3: Latent space interpolation
        print("\n3. Testing latent space interpolation...")
        test_latent_interpolation(model, test_dataset, device=DEVICE, output_dir=result_dir, num_steps=10)
        
        # Test 4: Compute metrics
        print("\n4. Computing reconstruction metrics...")
        compute_reconstruction_metrics(model, test_dataset, num_samples=200, device=DEVICE)
        
        # Test 5: Visualize latent space
        print("\n5. Visualizing latent space...")
        visualize_latent_space_2d(model, test_dataset, num_samples=500, device=DEVICE, output_dir=result_dir)
        
        # Test 6: Large comparison grid
        print("\n6. Creating comparison grid...")
        save_comparison_grid(model, test_dataset, num_samples=25, device=DEVICE, output_dir=result_dir)
        
        # Test 7: Latent sampling grid
        print("\n7. Creating latent sampling grid...")
        test_latent_sampling_grid(model, latent_dim=LATENT_DIM, device=DEVICE, output_dir=result_dir, grid_size=8)
    
    print(f"\n{'='*60}")
    print(f"All tests completed! Results saved to {output_dir}/")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
