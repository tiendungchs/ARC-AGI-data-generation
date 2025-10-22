import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from VAE_improved import ImprovedVAE, ImageDataset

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
    colors = [color_map[i] for i in range(-1, 10)]
    return ListedColormap(colors)

def rescale_image(img):
    rescaled = img * 10 - 1
    rescaled = np.clip(rescaled, -1, 9)
    return np.round(rescaled).astype(int)

def diagnose_posterior_collapse(model_path, dataset, device='cuda'):
    """Diagnose if the model is experiencing posterior collapse."""
    
    # Load model
    model = ImprovedVAE(input_channels=1, latent_dim=64).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print("=" * 80)
    print(f"DIAGNOSING MODEL: {model_path}")
    print("=" * 80)
    
    custom_cmap = create_custom_colormap()
    
    # Test 1: Check if different random z produce different outputs
    print("\n1. Testing Random Latent Vectors")
    print("-" * 80)
    
    num_samples = 8
    latent_dim = 64
    
    with torch.no_grad():
        # Generate from different random z
        random_zs = []
        outputs = []
        
        for i in range(num_samples):
            z = torch.randn(1, latent_dim).to(device)
            output = model.decode(z)
            
            random_zs.append(z.cpu().numpy())
            outputs.append(output.cpu().numpy())
        
        # Check if outputs are all similar
        outputs_array = np.array(outputs)
        mean_output = np.mean(outputs_array, axis=0)
        variance_per_pixel = np.var(outputs_array, axis=0)
        mean_variance = np.mean(variance_per_pixel)
        
        print(f"Mean variance across generated images: {mean_variance:.6f}")
        print(f"Max variance: {np.max(variance_per_pixel):.6f}")
        
        if mean_variance < 0.001:
            print("⚠️  WARNING: Very low variance! Model may be producing nearly identical outputs.")
        else:
            print("✓ Outputs show good diversity")
        
        # Visualize the outputs
        fig, axes = plt.subplots(2, num_samples // 2, figsize=(12, 6))
        axes = axes.flatten()
        
        for i in range(num_samples):
            img = rescale_image(outputs[i][0, 0])
            axes[i].imshow(img, cmap=custom_cmap, vmin=-1, vmax=9)
            axes[i].axis('off')
            axes[i].set_title(f'Sample {i+1}', fontsize=8)
        
        plt.suptitle('Outputs from Different Random Latent Vectors', fontsize=12)
        plt.tight_layout()
        plt.savefig('diagnosis_random_samples.png', dpi=150, bbox_inches='tight')
        print(f"Saved visualization to diagnosis_random_samples.png")
    
    # Test 2: Check KL divergence and latent statistics
    print("\n2. Analyzing Latent Space Statistics")
    print("-" * 80)
    
    num_test = 100
    indices = np.random.choice(len(dataset), min(num_test, len(dataset)), replace=False)
    
    all_mus = []
    all_logvars = []
    
    with torch.no_grad():
        for idx in indices:
            img = dataset[idx].unsqueeze(0).to(device)
            mu, logvar = model.encode(img)
            all_mus.append(mu.cpu().numpy())
            all_logvars.append(logvar.cpu().numpy())
    
    all_mus = np.array(all_mus).squeeze()
    all_logvars = np.array(all_logvars).squeeze()
    
    # Statistics
    mean_mu = np.mean(all_mus, axis=0)
    std_mu = np.std(all_mus, axis=0)
    mean_logvar = np.mean(all_logvars, axis=0)
    
    print(f"Mean of mu across samples: {np.mean(np.abs(mean_mu)):.6f}")
    print(f"Std of mu across samples: {np.mean(std_mu):.6f}")
    print(f"Mean of logvar: {np.mean(mean_logvar):.6f}")
    print(f"Std of logvar: {np.std(all_logvars):.6f}")
    
    # If std is very close to 1 and mean close to 0, it's collapsed to prior
    if np.mean(std_mu) < 0.1:
        print("⚠️  WARNING: Latent codes are too similar! Posterior collapsed to prior.")
    else:
        print("✓ Latent space shows good diversity")
    
    if np.mean(mean_logvar) < -2:
        print("⚠️  WARNING: Very low variance in latent space! Model is overconfident.")
    
    # Test 3: Check if different inputs produce different latent codes
    print("\n3. Testing Input Sensitivity")
    print("-" * 80)
    
    num_pairs = 10
    latent_distances = []
    pixel_distances = []
    
    with torch.no_grad():
        for _ in range(num_pairs):
            idx1, idx2 = np.random.choice(len(dataset), 2, replace=False)
            img1 = dataset[idx1].unsqueeze(0).to(device)
            img2 = dataset[idx2].unsqueeze(0).to(device)
            
            mu1, _ = model.encode(img1)
            mu2, _ = model.encode(img2)
            
            latent_dist = torch.dist(mu1, mu2).item()
            pixel_dist = torch.dist(img1, img2).item()
            
            latent_distances.append(latent_dist)
            pixel_distances.append(pixel_dist)
    
    mean_latent_dist = np.mean(latent_distances)
    mean_pixel_dist = np.mean(pixel_distances)
    
    print(f"Mean latent distance between different images: {mean_latent_dist:.6f}")
    print(f"Mean pixel distance between different images: {mean_pixel_dist:.6f}")
    
    if mean_latent_dist < 0.5:
        print("⚠️  WARNING: Different images map to very similar latent codes!")
    else:
        print("✓ Encoder is properly differentiating inputs")
    
    # Test 4: Reconstruction quality
    print("\n4. Testing Reconstruction Quality")
    print("-" * 80)
    
    num_recon = 10
    indices = np.random.choice(len(dataset), num_recon, replace=False)
    
    reconstruction_errors = []
    
    with torch.no_grad():
        for idx in indices:
            img = dataset[idx].unsqueeze(0).to(device)
            recon, mu, logvar = model(img)
            
            error = torch.mean((img - recon) ** 2).item()
            reconstruction_errors.append(error)
    
    mean_error = np.mean(reconstruction_errors)
    std_error = np.std(reconstruction_errors)
    
    print(f"Mean reconstruction error (MSE): {mean_error:.6f}")
    print(f"Std reconstruction error: {std_error:.6f}")
    
    # Test 5: Check if decoder uses BatchNorm in eval mode properly
    print("\n5. Checking BatchNorm Behavior")
    print("-" * 80)
    
    # Generate same z multiple times and see if output is identical
    with torch.no_grad():
        z_fixed = torch.randn(1, latent_dim).to(device)
        
        outputs_same_z = []
        for _ in range(5):
            output = model.decode(z_fixed)
            outputs_same_z.append(output.cpu().numpy())
        
        outputs_same_z = np.array(outputs_same_z)
        variance_same_z = np.var(outputs_same_z, axis=0).mean()
        
        print(f"Variance when decoding same z multiple times: {variance_same_z:.10f}")
        
        if variance_same_z > 1e-8:
            print("⚠️  WARNING: BatchNorm may be causing non-deterministic behavior")
        else:
            print("✓ Decoder produces consistent outputs for same input")
    
    print("\n" + "=" * 80)
    print("DIAGNOSIS SUMMARY")
    print("=" * 80)
    
    issues = []
    if mean_variance < 0.001:
        issues.append("Low diversity in generated samples")
    if np.mean(std_mu) < 0.1:
        issues.append("Posterior collapse (latent codes too similar)")
    if mean_latent_dist < 0.5:
        issues.append("Encoder not differentiating inputs well")
    
    if issues:
        print("\n⚠️  ISSUES DETECTED:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\nPossible fixes:")
        print("  - Reduce KL weight (beta) further (try 0.1-0.3)")
        print("  - Remove BatchNorm from decoder")
        print("  - Increase latent dimension")
        print("  - Use free bits for KL loss")
        print("  - Train longer with KL warmup")
    else:
        print("\n✓ Model appears healthy!")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Load dataset
    images = np.load('arc_agi_img_dataset.npy')
    dataset = ImageDataset(images)
    dataset.images = dataset.images.to(device)
    
    # Test both models
    for model_path in ['vae_model_improved.pth', 'vae_model_improved_best.pth']:
        try:
            diagnose_posterior_collapse(model_path, dataset, device)
            print("\n\n")
        except FileNotFoundError:
            print(f"Model {model_path} not found, skipping...")
