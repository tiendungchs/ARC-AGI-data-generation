# Shape Detection Model Improvements

## Problem Analysis

The original model struggled to converge properly, with both bounding box positions and class predictions being inaccurate most of the time. After analyzing the data characteristics and training approach, several key issues were identified:

### Data Characteristics
- **Small images**: Only 30×30 pixels
- **Limited color palette**: 10 discrete colors (values -1 to 9)
- **Simple shapes**: Basic geometric shapes (circles, squares, lines, etc.)
- **Possible overlaps**: Shapes can overlap with z-index ordering
- **Salt & pepper noise**: Random noise can be added to images
- **Padding**: Images padded to 30×30 with -1 values

### Original Model Issues

1. **Poor Input Normalization**
   - Converting -1 (padding) to 0 loses the padding signal
   - Treating discrete colors (0-9) as continuous values
   - Single-channel input doesn't preserve structural information

2. **Inappropriate Architecture for Small Images**
   - Too much downsampling (two MaxPool2d layers: 30→15→7)
   - Grid size of 6×6 too coarse for 30×30 images (5×5 pixel cells)
   - Loss of spatial resolution critical for small shapes

3. **Suboptimal Loss Function**
   - Standard MSE for bbox regression (sensitive to outliers)
   - No handling of class imbalance
   - Loss weights not tuned for small object detection

4. **Training Issues**
   - No warmup period for learning rate
   - Simple learning rate schedule
   - No gradient clipping
   - No data augmentation

---

## Implemented Improvements

### 1. Enhanced Input Preprocessing ✓

**Changes:**
```python
# OLD: Single channel with padding collapsed to 0
img = np.where(img == -1, 0, img / 9.0)  # (1, H, W)

# NEW: Two-channel input preserving padding information
padding_mask = (img != -1).astype(np.float32)
img_normalized = np.where(img == -1, 0.0, (img + 1) / 10.0)
img = np.stack([img_normalized, padding_mask], axis=0)  # (2, H, W)
```

**Benefits:**
- Padding signal preserved as separate channel
- Model can learn to ignore padded regions
- Better color normalization (0-9 → 0.1-1.0)
- Shape boundaries better defined

### 2. Optimized Architecture for Small Images ✓

**Key Changes:**

a) **Higher Grid Resolution**
   - Grid size: 6×6 → 15×15
   - Cell size: 5×5 → 2×2 pixels
   - Better spatial granularity for small shapes

b) **Reduced Downsampling**
   - Only ONE pooling layer (30×30 → 15×15)
   - Preserves spatial information
   - Final feature map matches grid size exactly

c) **Multi-Scale Feature Extraction**
```python
# Skip connections from different depths
f1 = self.conv1(x)       # 30x30, 32 channels
f1_pooled = pool(f1)     # 15x15, 32 channels
f2 = self.conv2(f1_pooled)  # 15x15, 64 channels
f3 = self.conv3(f2)      # 15x15, 128 channels

# Fuse features at 15x15 resolution
fused = concat([f3, skip1, skip2])  # 256 channels
```

**Architecture Comparison:**

| Component | Original | Improved |
|-----------|----------|----------|
| Input channels | 1 | 2 (color + mask) |
| Pooling layers | 2 (30→15→7) | 1 (30→15) |
| Grid size | 6×6 | 15×15 |
| Skip connections | None | Multi-scale fusion |
| Final features | 256 @ 7×7 | 256 @ 15×15 |
| Parameters | ~1.2M | ~1.8M |

### 3. Improved Loss Function ✓

**Changes:**

a) **Smooth L1 Loss for Bounding Boxes**
```python
# OLD: MSE Loss
box_loss = F.mse_loss(pred_boxes, target_boxes)

# NEW: Smooth L1 Loss (Huber loss)
box_loss = F.smooth_l1_loss(pred_boxes, target_boxes, beta=0.1)
```
- More robust to outliers
- Better for small bbox adjustments
- Faster convergence

b) **Focal Loss for Classes**
```python
# NEW: Focal Loss for class imbalance
ce_loss = F.cross_entropy(pred, target, reduction='none')
p_t = torch.exp(-ce_loss)
focal_loss = alpha * (1 - p_t) ** gamma * ce_loss
```
- Handles class imbalance (some shapes rarer than others)
- Focuses on hard examples
- α=0.25, γ=2.0

c) **Optimized Loss Weights**
```python
# OLD weights
lambda_coord = 5.0
lambda_noobj = 0.5

# NEW weights (emphasize bbox accuracy)
lambda_coord = 10.0  # Higher for small objects
lambda_noobj = 0.5
lambda_obj = 5.0     # Separate objectness weight
```

d) **Better Objectness Loss**
```python
# NEW: BCE with logits for numerical stability
obj_loss = F.binary_cross_entropy_with_logits(
    pred_objectness, target_objectness
)
```

### 4. Training Optimizations ✓

a) **Learning Rate Schedule with Warmup**
```python
# Warmup for 5 epochs, then cosine annealing
def warmup_cosine_schedule(epoch):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
```
- Prevents early divergence
- Smooth convergence to minimum
- Better final performance

b) **Gradient Clipping**
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm=1.0)
```
- Prevents gradient explosion
- More stable training
- Critical for small objects

c) **Data Augmentation**
```python
# Random horizontal and vertical flips
if self.augment:
    if np.random.rand() > 0.5:
        img = np.flip(img, axis=2).copy()
    if np.random.rand() > 0.5:
        img = np.flip(img, axis=1).copy()
```
- Increases effective dataset size
- Better generalization
- Maintains shape semantics

d) **Better Optimizer**
```python
# OLD: Adam
optimizer = optim.Adam(model.parameters(), lr=lr)

# NEW: AdamW with weight decay
optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
```
- Better regularization
- Reduces overfitting
- Improved convergence

---

## Expected Improvements

### Convergence
- **Faster convergence**: Warmup + better loss should show improvement within 10-20 epochs
- **More stable training**: Gradient clipping prevents spikes
- **Better final loss**: Focal loss and smooth L1 should achieve lower validation loss

### Bounding Box Accuracy
- **Higher spatial resolution**: 15×15 grid captures small shapes better
- **Better regression**: Smooth L1 less sensitive to outliers
- **Multi-scale features**: Captures shapes of varying sizes

### Classification Accuracy
- **Focal loss**: Handles rare classes better
- **Two-channel input**: Richer feature representation
- **Skip connections**: Better gradient flow

### Metrics to Track
1. **Loss components**:
   - Objectness loss (should stabilize quickly)
   - Box loss (should decrease steadily)
   - Class loss (should drop with focal loss)

2. **Detection metrics**:
   - Precision (correct predictions / total predictions)
   - Recall (detected objects / total objects)
   - IoU (bbox overlap accuracy)

---

## Usage

### Training
```bash
python shape_detection_train_improved.py
```

**Hyperparameters:**
- Epochs: 100 (increased from 13)
- Batch size: 256 (can adjust based on GPU memory)
- Learning rate: 0.001 with warmup and cosine decay
- Warmup: 5 epochs
- Grid size: 15×15

### Testing
```bash
python test_shape_detector_improved.py
```

**Outputs:**
- Visualization of predictions vs ground truth
- Precision, recall, and accuracy metrics
- Per-image detection statistics

---

## Expected Results

### Training Behavior

**Early Epochs (1-10):**
- Rapid objectness convergence (model learns where objects are)
- Gradual bbox refinement (positions get more accurate)
- Class loss decreases (shapes identified correctly)

**Mid Training (10-50):**
- Fine-tuning of bbox positions
- Better class discrimination for similar shapes
- Validation loss should track training loss closely

**Late Training (50-100):**
- Minimal improvements but more stable
- Potential slight overfitting (monitor val vs train loss)
- Best model saved based on validation loss

### Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| Precision | >0.80 | Correct predictions |
| Recall | >0.75 | Detection rate |
| mAP@0.5 | >0.70 | Overall accuracy |
| Class accuracy | >0.85 | For non-overlapping shapes |

---

## Troubleshooting

### If model still doesn't converge:

1. **Check data loading**: Verify preprocessing is correct
2. **Reduce batch size**: Try 128 or 64 if GPU memory is an issue
3. **Adjust learning rate**: Try 0.0005 if training is unstable
4. **Increase warmup**: Try 10 epochs if early training is erratic
5. **Check loss weights**: Adjust lambda_coord if bbox accuracy is poor

### If overfitting occurs:

1. **Increase weight decay**: Try 0.05 or 0.1
2. **Add dropout**: Currently at 0.1, can increase to 0.2
3. **More augmentation**: Add rotation or scaling
4. **Early stopping**: Stop if validation loss plateaus

---

## Architectural Rationale

### Why 15×15 Grid?
- 30×30 image with 1 pooling → 15×15 natural output
- 2×2 pixel cells can capture small shapes (minimum shape size ≥2 pixels)
- Fine enough for overlap detection
- Not too large for memory/computation

### Why Two-Channel Input?
- Preserves padding information (critical for variable-size images)
- Allows network to learn mask attention
- Better than simply zeroing padding (ambiguous with black shapes)

### Why Skip Connections?
- Small images need every bit of spatial information
- Early features have fine details (edges, corners)
- Late features have semantic meaning (shape identity)
- Combining both = better detection

### Why Focal Loss?
- Shape class distribution may be imbalanced
- Simple shapes (square, circle) may dominate
- Complex shapes (polygons) are harder and rarer
- Focal loss focuses training on hard examples

---

## Comparison Summary

| Aspect | Original | Improved | Impact |
|--------|----------|----------|--------|
| Grid Resolution | 6×6 | 15×15 | 🔥 Major |
| Input Channels | 1 | 2 | ⭐ Significant |
| Downsampling | 2× pool | 1× pool | 🔥 Major |
| Skip Connections | None | Multi-scale | ⭐ Significant |
| Bbox Loss | MSE | Smooth L1 | ⭐ Significant |
| Class Loss | Cross-entropy | Focal | ⭐ Significant |
| LR Schedule | ReduceLROnPlateau | Warmup+Cosine | ⭐ Significant |
| Augmentation | None | Flip | ✓ Minor |
| Gradient Clipping | None | Max norm 1.0 | ✓ Minor |
| Optimizer | Adam | AdamW | ✓ Minor |

**Legend:**
- 🔥 Major impact on convergence
- ⭐ Significant improvement expected
- ✓ Helpful but not critical

---

## Files

- `shape_detection_train_improved.py` - New training script
- `test_shape_detector_improved.py` - New testing script
- `SHAPE_DETECTION_IMPROVEMENTS.md` - This documentation

## Next Steps

1. Train the improved model for 100 epochs
2. Compare training curves with original model
3. Evaluate on test set and compare metrics
4. If needed, fine-tune hyperparameters based on results
