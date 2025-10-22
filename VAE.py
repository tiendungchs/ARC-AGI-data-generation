import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Custom Dataset (adapt this to your data source)
class ImageDataset(Dataset):
    def __init__(self, images):
        """
        images: numpy array of shape (N, 30, 30, C) or (N, C, 30, 30)
        Values should be normalized to [0, 1]
        """
        self.images = torch.FloatTensor(images)
        # Ensure channel-first format (N, C, H, W)
        if self.images.shape[-1] in [1, 3]:
            self.images = self.images.permute(0, 3, 1, 2)
        self.normalize()

    def normalize(self):
        """Normalize images to [0, 1]."""
        self.images = (self.images - self.images.min()) / (self.images.max() - self.images.min())
        

    def compute_single_channel_mean_std(self):
        """Compute mean and std for single channel images."""
        if self.images.shape[1] != 1:
            raise ValueError("Dataset does not contain single channel images.")
        mean = torch.mean(self.images)
        std = torch.std(self.images)
        return mean.item(), std.item()

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        return self.images[idx]


# VAE Model
class VAE(nn.Module):
    def __init__(self, input_channels=1, latent_dim=32):
        super(VAE, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, stride=2, padding=1),  # 30x30 -> 15x15
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 15x15 -> 8x8
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 8x8 -> 4x4
            nn.ReLU(),
            nn.Flatten()
        )
        
        # Calculate flattened size: 128 * 4 * 4 = 2048
        self.flatten_size = 128 * 4 * 4
        
        # Latent space parameters
        self.fc_mu = nn.Linear(self.flatten_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_size, latent_dim)
        
        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.flatten_size)
        
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),  # 4x4 -> 8x8
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=0),  # 8x8 -> 15x15
            nn.ReLU(),
            nn.ConvTranspose2d(32, input_channels, 3, stride=2, padding=1, output_padding=1),  # 15x15 -> 30x30
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def encode(self, x):
        h = self.encoder(x)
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
        return self.decoder(h)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


# Loss Function
def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    recon_x: reconstructed image
    x: original image
    mu: mean of latent distribution
    logvar: log variance of latent distribution
    beta: weight for KL divergence (beta-VAE)
    """
    # Reconstruction loss (Binary Cross Entropy)
    # Use MSE if you prefer: recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    recon_loss = nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL Divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_div, recon_loss, kl_div


# Training Function
def train_vae(model, dataloader, optimizer, scheduler, device, n, beta=1.0):
    model.train()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    
    for batch_idx, data in enumerate(dataloader):
        # # Data is already on device if dataset.images was moved to GPU
        # # But we ensure it's on the right device just in case
        # data = data.to(device)
        optimizer.zero_grad()
        recon_batch, mu, logvar = model(data)
        loss, recon_loss, kl_loss = vae_loss(recon_batch, data, mu, logvar, beta)
        
        loss.backward()
        optimizer.step()
        # detach losses to avoid memory leak
        loss = loss.detach()
        recon_loss = recon_loss.detach()
        kl_loss = kl_loss.detach()

        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_kl += kl_loss.item()
    
    # Step the scheduler after each epoch
    if scheduler is not None:
        scheduler.step()
    
    avg_loss = total_loss / n
    avg_recon = total_recon / n
    avg_kl = total_kl / n
    
    return avg_loss, avg_recon, avg_kl


# Example Training Script
if __name__ == "__main__":
    # Hyperparameters
    LATENT_DIM = 32
    BATCH_SIZE = 256
    LEARNING_RATE = 1e-3
    NUM_EPOCHS = 100
    BETA = 1.0  # Can use beta < 1 initially for stability
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load your data (example with random data)
    # Replace this with your actual image loading code
    # e.g., images = np.load('your_images.npy')
    images = np.load('arc_agi_img_dataset.npy')  # Assuming shape (N, 30, 30, C) or (N, C, 30, 30)
    # images = np.transpose(images, (0, 3, 1, 2))  # Change to (N, C, 30, 30)
    n = images.shape[0]
    dataset = ImageDataset(images)
    # Move entire dataset to GPU since it's small
    dataset.images = dataset.images.to(device)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Initialize model
    model = VAE(input_channels=1, latent_dim=LATENT_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Cosine Annealing with Warm Restarts
    # T_0: Number of epochs for the first restart
    # T_mult: Factor to increase T_i after each restart (T_i = T_0 * T_mult^i)
    # eta_min: Minimum learning rate
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=20,  # Restart every 20 epochs initially
        T_mult=1,  # Keep the same cycle length
        eta_min=1e-6  # Minimum learning rate
    )
    
    # Training loop
    print(f"Training VAE on {device}")
    print(f"Dataset size: {len(dataset)}, Latent dim: {LATENT_DIM}")
    for epoch in range(NUM_EPOCHS):
        # Optional: KL warmup - gradually increase beta
        # beta = min(1.0, epoch / 10)

        avg_loss, avg_recon, avg_kl = train_vae(model, dataloader, optimizer, scheduler, device, n, BETA)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
            print(f"  Total Loss: {avg_loss:.4f}")
            print(f"  Recon Loss: {avg_recon:.4f}")
            print(f"  KL Loss: {avg_kl:.4f}")
            print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
    
    # Save model
    torch.save(model.state_dict(), 'vae_model.pth')
    
    # Generate new images from random latent vectors
    model.eval()
    with torch.no_grad():
        z = torch.randn(16, LATENT_DIM).to(device)
        generated = model.decode(z)
        print(f"\nGenerated images shape: {generated.shape}")
    
    # Compress and decompress an image
    with torch.no_grad():
        test_img = dataset[0].unsqueeze(0).to(device)
        mu, logvar = model.encode(test_img)
        compressed = mu  # The compressed representation
        reconstructed = model.decode(compressed)
        print(f"Compressed representation shape: {compressed.shape}")
        print(f"Compression ratio: {test_img.numel() / compressed.numel():.2f}x")


    # Train on augmented dataset
    images = np.load('arc_agi_augmented_img_dataset.npy')  # Assuming shape (N, 30, 30, C) or (N, C, 30, 30)
    # images = np.transpose(images, (0, 3, 1, 2))  # Change to (N, C, 30, 30)
    n = images.shape[0]
    dataset = ImageDataset(images)
    # Move entire dataset to GPU since it's small
    dataset.images = dataset.images.to(device)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Initialize model
    model = VAE(input_channels=1, latent_dim=LATENT_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Cosine Annealing with Warm Restarts for augmented dataset
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=20,  # Restart every 20 epochs initially
        T_mult=1,  # Keep the same cycle length
        eta_min=1e-6  # Minimum learning rate
    )
    
    # Training loop
    print(f"Training VAE on {device}")
    print(f"Dataset size: {len(dataset)}, Latent dim: {LATENT_DIM}")
    
    for epoch in range(NUM_EPOCHS):
        # Optional: KL warmup - gradually increase beta
        # beta = min(1.0, epoch / 10)

        avg_loss, avg_recon, avg_kl = train_vae(model, dataloader, optimizer, scheduler, device, n, BETA)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
            print(f"  Total Loss: {avg_loss:.4f}")
            print(f"  Recon Loss: {avg_recon:.4f}")
            print(f"  KL Loss: {avg_kl:.4f}")
            print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
    
    # Save model
    torch.save(model.state_dict(), 'vae_model_aug.pth')
    
    # Generate new images from random latent vectors
    model.eval()
    with torch.no_grad():
        z = torch.randn(16, LATENT_DIM).to(device)
        generated = model.decode(z)
        print(f"\nGenerated images shape: {generated.shape}")
    
    # Compress and decompress an image
    with torch.no_grad():
        test_img = dataset[0].unsqueeze(0).to(device)
        mu, logvar = model.encode(test_img)
        compressed = mu  # The compressed representation
        reconstructed = model.decode(compressed)
        print(f"Compressed representation shape: {compressed.shape}")
        print(f"Compression ratio: {test_img.numel() / compressed.numel():.2f}x")