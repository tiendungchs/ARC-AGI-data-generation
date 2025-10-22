import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np


class ImageDataset(Dataset):
    def __init__(self, images):
        """
        images: numpy array of shape (N, 30, 30, C) or (N, C, 30, 30)
        Values should be in range [-1, 9]
        """
        self.images = torch.FloatTensor(images)
        # Ensure channel-first format (N, C, H, W)
        if self.images.shape[-1] in [1, 3]:
            self.images = self.images.permute(0, 3, 1, 2)
        self.normalize()

    def normalize(self):
        """Normalize images from [-1, 9] to [0, 1]."""
        self.images = (self.images + 1.0) / 10.0
        self.images = torch.clamp(self.images, 0, 1)

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx]


class ResidualBlock(nn.Module):
    """Residual block WITHOUT BatchNorm to avoid posterior collapse."""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        out += residual
        out = F.relu(out)
        return out


class ImprovedVAE(nn.Module):
    def __init__(self, input_channels=1, latent_dim=128, use_residual=True):
        super(ImprovedVAE, self).__init__()
        
        self.use_residual = use_residual
        
        # Encoder - NO BatchNorm to prevent posterior collapse
        self.enc_conv1 = nn.Conv2d(input_channels, 32, 3, stride=1, padding=1)  # 30x30
        self.enc_res1 = ResidualBlock(32) if use_residual else nn.Identity()
        
        self.enc_conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)  # 15x15
        self.enc_res2 = ResidualBlock(64) if use_residual else nn.Identity()
        
        self.enc_conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)  # 8x8
        self.enc_res3 = ResidualBlock(128) if use_residual else nn.Identity()
        
        self.enc_conv4 = nn.Conv2d(128, 256, 3, stride=2, padding=1)  # 4x4
        
        # Calculate flattened size: 256 * 4 * 4 = 4096
        self.flatten_size = 256 * 4 * 4
        
        # Latent space parameters - increased dimensionality
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
        # Decoder - NO BatchNorm
        self.decoder_input = nn.Linear(latent_dim, self.flatten_size)
        
        self.dec_conv1 = nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1)  # 4x4 -> 8x8
        self.dec_res1 = ResidualBlock(128) if use_residual else nn.Identity()
        
        self.dec_conv2 = nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=0)  # 8x8 -> 15x15
        self.dec_res2 = ResidualBlock(64) if use_residual else nn.Identity()
        
        self.dec_conv3 = nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1)  # 15x15 -> 30x30
        self.dec_res3 = ResidualBlock(32) if use_residual else nn.Identity()
        
        self.dec_conv4 = nn.Conv2d(32, input_channels, 3, stride=1, padding=1)  # 30x30
        
    def encode(self, x):
        h = F.relu(self.enc_conv1(x))
        h = self.enc_res1(h)
        h = F.relu(self.enc_conv2(h))
        h = self.enc_res2(h)
        h = F.relu(self.enc_conv3(h))
        h = self.enc_res3(h)
        h = F.relu(self.enc_conv4(h))
        h = h.view(h.size(0), -1)
        
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """The reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.decoder_input(z)
        h = h.view(h.size(0), 256, 4, 4)
        
        h = F.relu(self.dec_conv1(h))
        h = self.dec_res1(h)
        h = F.relu(self.dec_conv2(h))
        h = self.dec_res2(h)
        h = F.relu(self.dec_conv3(h))
        h = self.dec_res3(h)
        h = self.dec_conv4(h)
        
        return torch.sigmoid(h)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def edge_aware_loss(recon_x, x):
    """
    Compute edge-aware reconstruction loss that emphasizes preserving edges and shapes.
    Uses Sobel filters to compute gradients and penalizes edge differences more heavily.
    """
    # Standard reconstruction loss
    mse_loss = F.mse_loss(recon_x, x, reduction='none')
    
    # Sobel filters for edge detection
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(x.device)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(x.device)
    
    # Compute edges for original and reconstructed images
    edges_x_orig = F.conv2d(x, sobel_x, padding=1)
    edges_y_orig = F.conv2d(x, sobel_y, padding=1)
    edges_orig = torch.sqrt(edges_x_orig**2 + edges_y_orig**2 + 1e-8)
    
    edges_x_recon = F.conv2d(recon_x, sobel_x, padding=1)
    edges_y_recon = F.conv2d(recon_x, sobel_y, padding=1)
    edges_recon = torch.sqrt(edges_x_recon**2 + edges_y_recon**2 + 1e-8)
    
    # Edge preservation loss
    edge_loss = F.mse_loss(edges_recon, edges_orig, reduction='none')
    
    return mse_loss, edge_loss


def quantization_aware_loss(recon_x, x, num_colors=11):
    """
    Loss that encourages the reconstruction to be closer to discrete color values.
    This helps with the discrete nature of your data.
    """
    # Create color palette [0, 0.1, 0.2, ..., 1.0]
    colors = torch.linspace(0, 1, num_colors).to(x.device)
    
    # For each pixel, find distance to nearest color
    recon_x_expanded = recon_x.unsqueeze(-1)  # (B, C, H, W, 1)
    colors_expanded = colors.view(1, 1, 1, 1, -1)  # (1, 1, 1, 1, num_colors)
    
    # Distance to each color
    distances = torch.abs(recon_x_expanded - colors_expanded)
    
    # Distance to nearest color
    min_distances = torch.min(distances, dim=-1)[0]
    
    return min_distances.mean()


def free_bits_kl(mu, logvar, free_bits=2.0):
    """
    KL divergence with free bits.
    This allows each latent dimension to have at least 'free_bits' nats of information
    before being penalized, preventing posterior collapse.
    """
    # KL per dimension: -0.5 * (1 + logvar - mu^2 - exp(logvar))
    kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    
    # Apply free bits threshold
    kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
    
    return kl_per_dim.sum(dim=1).mean()


def improved_vae_loss(recon_x, x, mu, logvar, beta=1.0, edge_weight=2.0, 
                     quantization_weight=0.5, perceptual_weight=1.0, free_bits=2.0):
    """
    Improved VAE loss function with free bits KL to prevent posterior collapse.
    """
    # 1. Edge-aware reconstruction loss
    mse_loss, edge_loss = edge_aware_loss(recon_x, x)
    pixel_recon_loss = mse_loss.mean()
    edge_recon_loss = edge_loss.mean()
    
    # 2. Quantization-aware loss
    quant_loss = quantization_aware_loss(recon_x, x)
    
    # 3. Perceptual/Structural loss (SSIM-like)
    kernel_size = 3
    kernel = torch.ones(1, 1, kernel_size, kernel_size).to(x.device) / (kernel_size ** 2)
    
    mu_x = F.conv2d(x, kernel, padding=kernel_size // 2)
    mu_recon = F.conv2d(recon_x, kernel, padding=kernel_size // 2)
    
    sigma_x = F.conv2d(x ** 2, kernel, padding=kernel_size // 2) - mu_x ** 2
    sigma_recon = F.conv2d(recon_x ** 2, kernel, padding=kernel_size // 2) - mu_recon ** 2
    sigma_x_recon = F.conv2d(x * recon_x, kernel, padding=kernel_size // 2) - mu_x * mu_recon
    
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    
    ssim_map = ((2 * mu_x * mu_recon + c1) * (2 * sigma_x_recon + c2)) / \
               ((mu_x ** 2 + mu_recon ** 2 + c1) * (sigma_x + sigma_recon + c2))
    
    perceptual_loss = 1 - ssim_map.mean()
    
    # 4. KL Divergence with free bits
    kl_div = free_bits_kl(mu, logvar, free_bits=free_bits)
    
    # Combine all losses
    total_recon_loss = (pixel_recon_loss + 
                       edge_weight * edge_recon_loss + 
                       quantization_weight * quant_loss +
                       perceptual_weight * perceptual_loss)
    
    total_loss = total_recon_loss + beta * kl_div
    
    return total_loss, pixel_recon_loss, edge_recon_loss, quant_loss, perceptual_loss, kl_div


def train_vae_improved(model, dataloader, optimizer, scheduler, device, n, beta=1.0, 
                      edge_weight=2.0, quantization_weight=0.5, perceptual_weight=1.0,
                      free_bits=2.0):
    """Improved training function with better loss components."""
    model.train()
    total_loss = 0
    total_pixel = 0
    total_edge = 0
    total_quant = 0
    total_perceptual = 0
    total_kl = 0
    
    for batch_idx, data in enumerate(dataloader):
        data = data.to(device)
        optimizer.zero_grad()
        
        recon_batch, mu, logvar = model(data)
        loss, pixel_loss, edge_loss, quant_loss, perceptual_loss, kl_loss = improved_vae_loss(
            recon_batch, data, mu, logvar, beta, edge_weight, quantization_weight, 
            perceptual_weight, free_bits
        )
        
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Detach losses to avoid memory leak
        total_loss += loss.detach().item()
        total_pixel += pixel_loss.detach().item()
        total_edge += edge_loss.detach().item()
        total_quant += quant_loss.detach().item()
        total_perceptual += perceptual_loss.detach().item()
        total_kl += kl_loss.detach().item()
    
    # Step the scheduler after each epoch
    if scheduler is not None:
        scheduler.step()
    
    avg_loss = total_loss / len(dataloader)
    avg_pixel = total_pixel / len(dataloader)
    avg_edge = total_edge / len(dataloader)
    avg_quant = total_quant / len(dataloader)
    avg_perceptual = total_perceptual / len(dataloader)
    avg_kl = total_kl / len(dataloader)
    
    return avg_loss, avg_pixel, avg_edge, avg_quant, avg_perceptual, avg_kl


def train_model(dataset_path, model_save_path, config):
    """Train the improved VAE model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")
    
    # Load data
    images = np.load(dataset_path)
    n = images.shape[0]
    dataset = ImageDataset(images)
    dataset.images = dataset.images.to(device)
    dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)
    
    print(f"Dataset: {dataset_path}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Image shape: {dataset[0].shape}")
    
    # Initialize model
    model = ImprovedVAE(
        input_channels=config['input_channels'], 
        latent_dim=config['latent_dim'],
        use_residual=config['use_residual']
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    
    # Learning rate scheduler with warmup
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config['learning_rate'],
        epochs=config['num_epochs'],
        steps_per_epoch=len(dataloader),
        pct_start=0.1,  # 10% warmup
        anneal_strategy='cos'
    )
    
    # Training loop
    print(f"\nStarting training for {config['num_epochs']} epochs...")
    print("=" * 80)
    
    best_loss = float('inf')
    
    for epoch in range(config['num_epochs']):
        # KL warmup - gradually increase beta
        if config['kl_warmup_epochs'] > 0:
            beta = min(config['beta'], config['beta'] * epoch / config['kl_warmup_epochs'])
        else:
            beta = config['beta']
        
        avg_loss, avg_pixel, avg_edge, avg_quant, avg_perceptual, avg_kl = train_vae_improved(
            model, dataloader, optimizer, scheduler, device, n, 
            beta=beta,
            edge_weight=config['edge_weight'],
            quantization_weight=config['quantization_weight'],
            perceptual_weight=config['perceptual_weight'],
            free_bits=config['free_bits']
        )
        
        if (epoch + 1) % config['print_every'] == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{config['num_epochs']}")
            print(f"  Total Loss: {avg_loss:.4f}")
            print(f"  Pixel Loss: {avg_pixel:.6f}")
            print(f"  Edge Loss: {avg_edge:.6f}")
            print(f"  Quant Loss: {avg_quant:.6f}")
            print(f"  Perceptual Loss: {avg_perceptual:.6f}")
            print(f"  KL Loss: {avg_kl:.4f}")
            print(f"  Beta: {beta:.4f}")
            print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
            print("-" * 80)
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), model_save_path.replace('.pth', '_best.pth'))
    
    # Save final model
    torch.save(model.state_dict(), model_save_path)
    print(f"\nTraining completed!")
    print(f"Final model saved to: {model_save_path}")
    print(f"Best model saved to: {model_save_path.replace('.pth', '_best.pth')}")
    print(f"Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    # Configuration - KEY CHANGES TO PREVENT POSTERIOR COLLAPSE
    config = {
        'latent_dim': 128,  # INCREASED from 64 for better capacity
        'input_channels': 1,
        'batch_size': 128,
        'learning_rate': 5e-4,
        'weight_decay': 1e-5,
        'num_epochs': 200,
        'beta': 0.05,  # MUCH LOWER - was 0.5, now 0.05 to prevent collapse
        'kl_warmup_epochs': 50,  # LONGER warmup - was 20, now 50
        'free_bits': 2.0,  # NEW: Free bits per dimension to prevent collapse
        'edge_weight': 2.0,
        'quantization_weight': 0.5,
        'perceptual_weight': 1.0,
        'use_residual': True,
        'print_every': 5
    }
    
    print("=" * 80)
    print("IMPROVED VAE TRAINING (FIXED FOR POSTERIOR COLLAPSE)")
    print("=" * 80)
    print("\nKEY CHANGES:")
    print("  ✓ Removed ALL BatchNorm layers (major cause of collapse)")
    print("  ✓ Increased latent_dim: 64 -> 128")
    print("  ✓ Reduced beta: 0.5 -> 0.05 (10x lower)")
    print("  ✓ Longer KL warmup: 20 -> 50 epochs")
    print("  ✓ Added free bits: 2.0 nats per dimension")
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 80)
    
    # Train on original dataset
    print("\n\nTraining on ORIGINAL dataset...")
    print("=" * 80)
    train_model('arc_agi_img_dataset.npy', 'vae_model_improved_fixed.pth', config)
    
    # Train on augmented dataset
    print("\n\nTraining on AUGMENTED dataset...")
    print("=" * 80)
    train_model('arc_agi_augmented_img_dataset.npy', 'vae_model_improved_fixed_aug.pth', config)
    
    print("\n" + "=" * 80)
    print("ALL TRAINING COMPLETED!")
    print("=" * 80)
    print("\nRun diagnosis: python diagnose_vae_fixed.py")
