# VAE Improvements for 30x30 Discrete-Color Geometric Images

## Problem Analysis

Your original VAE was struggling to converge because:

1. **Discrete vs Continuous Data Mismatch**: Images have only 10 discrete colors [-1, 9], but the model treats them as continuous
2. **Generic Loss Function**: Binary Cross-Entropy/MSE treats all pixels equally, not prioritizing geometric shapes over noise
3. **Insufficient Architecture**: Basic CNN without mechanisms to preserve sharp edges and geometric features
4. **Small Image Size**: 30x30 is very small - losing spatial information easily through aggressive downsampling

## Key Improvements

### 1. **Edge-Aware Loss Function**
```python
def edge_aware_loss(recon_x, x):
```
- Uses **Sobel filters** to detect edges in both original and reconstructed images
- Penalizes edge differences MORE than flat regions
- **Why it helps**: Your data contains lines, blocks, and curves - edges are the most important features
- **Result**: Model learns to prioritize reconstructing shapes over noise

### 2. **Quantization-Aware Loss**
```python
def quantization_aware_loss(recon_x, x, num_colors=11):
```
- Encourages reconstructed pixels to be close to discrete color values [0, 0.1, 0.2, ..., 1.0]
- Computes distance to nearest discrete color and penalizes deviations
- **Why it helps**: Matches the discrete nature of your data
- **Result**: Reconstructions snap to valid colors instead of blurry interpolations

### 3. **Perceptual/Structural Loss (SSIM-based)**
```python
# Computes local mean and variance to measure structural similarity
```
- Based on Structural Similarity Index (SSIM)
- Compares local patterns rather than individual pixels
- **Why it helps**: Captures whether shapes LOOK right, not just pixel-perfect
- **Result**: Better preservation of geometric structures

### 4. **Residual Connections in Encoder/Decoder**
```python
class ResidualBlock(nn.Module):
```
- Adds skip connections within the network
- **Why it helps**: Prevents vanishing gradients, helps preserve fine details through deep network
- **Result**: Better gradient flow, easier training

### 5. **Improved Architecture**
- **Deeper network**: 4 conv layers instead of 3
- **Larger latent dimension**: 64 instead of 32 (more capacity for complex shapes)
- **BatchNorm**: Stabilizes training
- **More gradual downsampling**: Preserves spatial information better
- **No aggressive striding initially**: First conv layer keeps 30x30 resolution

### 6. **Better Training Strategy**

#### a) KL Warmup
```python
beta = min(config['beta'], epoch / config['kl_warmup_epochs'])
```
- Gradually increases KL divergence weight from 0 to target β over 20 epochs
- **Why it helps**: Allows model to learn good reconstructions first before enforcing latent regularization
- **Result**: Prevents "posterior collapse" where latent variables are ignored

#### b) Lower β (0.5 instead of 1.0)
- Puts MORE emphasis on reconstruction vs. regularization
- **Why it helps**: For compression tasks, reconstruction quality is more important
- **Result**: Better reconstructions at cost of slightly less smooth latent space

#### c) OneCycleLR Scheduler
```python
optim.lr_scheduler.OneCycleLR(...)
```
- Warm-up + cosine annealing learning rate
- **Why it helps**: Starts with large learning rate for fast initial learning, then fine-tunes with small LR
- **Result**: Faster convergence and better final performance

#### d) Gradient Clipping
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```
- Prevents exploding gradients
- **Why it helps**: Multiple loss components can cause unstable gradients
- **Result**: More stable training

#### e) AdamW with Weight Decay
```python
optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
```
- Better optimizer than Adam
- Weight decay acts as L2 regularization
- **Result**: Prevents overfitting, better generalization

### 7. **Loss Weighting**
```python
total_recon_loss = (pixel_recon_loss + 
                   edge_weight * 2.0 * edge_recon_loss + 
                   quantization_weight * 0.5 * quant_loss +
                   perceptual_weight * 1.0 * perceptual_loss)
```

**Weights Explained**:
- `edge_weight = 2.0`: Edges are 2x more important than pixels
- `quantization_weight = 0.5`: Gentle push toward discrete colors
- `perceptual_weight = 1.0`: Structural similarity equal to pixel loss
- This balance prioritizes: **Edges > Structure > Pixels > Color Discretization**

## Configuration Changes

| Parameter | Old Value | New Value | Reason |
|-----------|-----------|-----------|--------|
| `latent_dim` | 32 | 64 | More capacity for complex shapes |
| `learning_rate` | 1e-3 | 5e-4 | More stable training |
| `batch_size` | 256 | 128 | Better gradient estimates |
| `num_epochs` | 100 | 200 | More time to converge |
| `beta` (KL weight) | 1.0 | 0.5 → warmup | Focus on reconstruction |
| `optimizer` | Adam | AdamW | Better regularization |
| `scheduler` | CosineAnnealingWarmRestarts | OneCycleLR | Better convergence |

## How to Use

### Training
```bash
python VAE_improved.py
```

This will train two models:
- `vae_model_improved.pth` - on original dataset
- `vae_model_improved_aug.pth` - on augmented dataset
- `*_best.pth` - best model during training

### Testing
```bash
python test_vae_improved.py
```

This will:
1. Test reconstruction quality
2. Generate new samples
3. Test latent interpolation
4. Compute metrics (MSE, MAE)
5. Create comparison grids
6. **Compare old vs improved models side-by-side**

### Loading the Model
```python
from VAE_improved import ImprovedVAE

model = ImprovedVAE(input_channels=1, latent_dim=64, use_residual=True)
model.load_state_dict(torch.load('vae_model_improved_best.pth'))
model.eval()

# Encode image
mu, logvar = model.encode(image)
z = mu  # Use mean for deterministic encoding

# Decode
reconstructed = model.decode(z)
```

## Expected Results

You should see:

1. **Better Edge Preservation**: Lines, blocks, and curves are sharper and more accurate
2. **Reduced Noise**: Model learns to ignore salt & pepper noise since edges are prioritized
3. **Discrete Colors**: Reconstructed images will have colors closer to the original discrete palette
4. **Structural Coherence**: Shapes maintain their structure even if pixel-perfect accuracy isn't achieved
5. **Lower Reconstruction Error**: Especially on edge-rich regions
6. **Meaningful Latent Space**: Interpolation between images should show smooth transitions

## Monitoring Training

Good signs:
- Edge loss decreasing faster than pixel loss initially
- Quantization loss decreasing (colors becoming more discrete)
- KL loss stable and not too high (< 100)
- Reconstructions visible and recognizable by epoch 20-30

Bad signs:
- KL loss >> reconstruction losses (posterior collapse - lower beta)
- Edge loss not decreasing (architecture issue)
- All losses fluctuating wildly (reduce learning rate)

## Further Improvements (If Needed)

If results are still not good enough:

1. **Increase Edge Weight**: Try `edge_weight=3.0` or `4.0`
2. **Increase Latent Dimension**: Try `latent_dim=96` or `128`
3. **Add Skip Connections**: Connect encoder to decoder directly (U-Net style)
4. **Focal Loss**: Weight hard-to-reconstruct regions more
5. **Conditional VAE**: If you have shape labels, use them
6. **VQ-VAE**: Vector-Quantized VAE explicitly handles discrete nature
7. **Adversarial Loss**: Add discriminator to judge reconstruction quality

## Why These Changes Work Together

1. **Edge-aware + Quantization losses** → Focuses on shapes with discrete colors
2. **Residual connections + BatchNorm** → Stable training of deeper network
3. **KL warmup + low β** → Prioritizes learning good reconstructions first
4. **Perceptual loss + Edge loss** → Ensures both structure and details are preserved
5. **Larger latent dim + AdamW** → More capacity without overfitting
6. **OneCycleLR + gradient clipping** → Fast, stable convergence

The key insight: **Your data has structure (shapes) that's more important than pixel-level details. The losses and architecture should reflect this hierarchy.**

## Troubleshooting

**Q: Model still produces blurry results**
- Increase `edge_weight` to 3.0 or 4.0
- Decrease `beta` to 0.3
- Train longer (300-400 epochs)

**Q: Colors are wrong**
- Increase `quantization_weight` to 1.0
- Ensure input normalization is correct

**Q: Training is slow**
- Use smaller batch size (64) but train more epochs
- Use mixed precision training (add `torch.cuda.amp`)

**Q: Model overfits**
- Use augmented dataset
- Increase `weight_decay` to 1e-4
- Add dropout layers

**Q: Latent space is not smooth**
- Increase `beta` gradually (e.g., to 0.8)
- Train longer to let KL loss settle
