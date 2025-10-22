import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from VAE_improved import ImprovedVAE, ImageDataset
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

def create_output_dir(output_dir='vae_results_improved'):
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir

def load_vae_model(model_path, input_channels=1, latent_dim=64, device='cuda'):
    """Load a trained VAE model from checkpoint."""
    model = ImprovedVAE(input_channels=input_channels, latent_dim=latent_dim).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_path}")
    return model

def test_reconstruction(model, dataset, num_samples=10, device='cuda', output_dir='vae_results_improved'):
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

def test_generation(model, num_samples=16, latent_dim=64, device='cuda', output_dir='vae_results_improved'):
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

def test_latent_interpolation(model, dataset, device='cuda', output_dir='vae_results_improved', num_steps=10):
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

def save_comparison_grid(model, dataset, num_samples=25, device='cuda', output_dir='vae_results_improved'):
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

def compare_models_side_by_side(old_model, new_model, dataset, num_samples=5, device='cuda', output_dir='vae_results_improved'):
    """Compare old and improved models side by side."""
    old_model.eval()
    new_model.eval()
    
    custom_cmap = create_custom_colormap()
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    fig, axes = plt.subplots(3, num_samples, figsize=(num_samples * 2.5, 7.5))
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            original = dataset[idx].unsqueeze(0).to(device)
            
            # Old model reconstruction
            old_recon, _, _ = old_model(original)
            
            # New model reconstruction
            new_recon, _, _ = new_model(original)
            
            # Convert to numpy
            original_np = rescale_image(original.squeeze().cpu().numpy())
            old_recon_np = rescale_image(old_recon.squeeze().cpu().numpy())
            new_recon_np = rescale_image(new_recon.squeeze().cpu().numpy())
            
            # Plot original
            axes[0, i].imshow(original_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[0, i].axis('off')
            if i == 0:
                axes[0, i].set_ylabel('Original', fontsize=12)
            
            # Plot old reconstruction
            axes[1, i].imshow(old_recon_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[1, i].axis('off')
            if i == 0:
                axes[1, i].set_ylabel('Old VAE', fontsize=12)
            
            # Plot new reconstruction
            axes[2, i].imshow(new_recon_np, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[2, i].axis('off')
            if i == 0:
                axes[2, i].set_ylabel('Improved VAE', fontsize=12)
    
    plt.suptitle('Model Comparison: Original vs Old VAE vs Improved VAE', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"Saved model comparison to {output_dir}/model_comparison.png")
    plt.close()

def main():
    """Main testing function."""
    # Configuration
    LATENT_DIM = 64
    INPUT_CHANNELS = 1
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {DEVICE}")
    
    # Create output directory
    output_dir = create_output_dir('vae_results_improved')
    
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
    
    # Test improved models
    model_paths = [
        ('vae_model_improved.pth', dataset, 'vae_results_improved/original'),
        ('vae_model_improved_aug.pth', dataset_aug, 'vae_results_improved/augmented')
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
        
        # Test 5: Large comparison grid
        print("\n5. Creating comparison grid...")
        save_comparison_grid(model, test_dataset, num_samples=25, device=DEVICE, output_dir=result_dir)
    
    # Test 6: Compare old vs new models if both exist
    print(f"\n{'='*60}")
    print("Comparing Old vs Improved Models")
    print(f"{'='*60}")
    
    if os.path.exists('vae_model.pth') and os.path.exists('vae_model_improved.pth'):
        from VAE import VAE
        
        print("\nLoading old model...")
        old_model = VAE(input_channels=1, latent_dim=32).to(DEVICE)
        old_model.load_state_dict(torch.load('vae_model.pth', map_location=DEVICE))
        old_model.eval()
        
        print("Loading improved model...")
        new_model = load_vae_model('vae_model_improved.pth', INPUT_CHANNELS, LATENT_DIM, DEVICE)
        
        print("\nCreating side-by-side comparison...")
        compare_models_side_by_side(old_model, new_model, dataset, num_samples=5, device=DEVICE, output_dir=output_dir)
        
        # Compare metrics
        print("\nOld Model Metrics:")
        old_mse, old_mae, _, _ = compute_reconstruction_metrics(old_model, dataset, num_samples=200, device=DEVICE)
        
        print("\nImproved Model Metrics:")
        new_mse, new_mae, _, _ = compute_reconstruction_metrics(new_model, dataset, num_samples=200, device=DEVICE)
        
        print(f"\n{'='*60}")
        print("IMPROVEMENT SUMMARY")
        print(f"{'='*60}")
        print(f"MSE Improvement: {(1 - new_mse/old_mse)*100:.2f}%")
        print(f"MAE Improvement: {(1 - new_mae/old_mae)*100:.2f}%")
    
    print(f"\n{'='*60}")
    print(f"All tests completed! Results saved to {output_dir}/")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
