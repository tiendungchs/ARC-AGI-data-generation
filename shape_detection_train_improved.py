import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch.nn.functional as F

class ShapeDataset(Dataset):
    def __init__(self, data_dir, split='train', augment=False):
        self.images_dir = Path(data_dir) / split / 'images'
        self.labels_dir = Path(data_dir) / split / 'labels'
        self.samples = sorted(list(self.images_dir.glob('*.npy')))
        self.augment = augment
        
        with open(Path(data_dir) / 'classes.txt') as f:
            self.classes = [line.strip() for line in f]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path = self.samples[idx]
        label_path = self.labels_dir / f"{img_path.stem}.json"
        
        # Load image
        img = np.load(img_path).astype(np.float32)
        
        # IMPROVED NORMALIZATION
        # Create two channels: 
        # 1. Normalized color values (0-9 -> 0-1)
        # 2. Padding mask (1 where valid, 0 where padding)
        padding_mask = (img != -1).astype(np.float32)
        
        # Normalize colors: map -1 to 0, and 0-9 to 0.1-1.0
        # This keeps padding distinct
        img_normalized = np.where(img == -1, 0.0, (img + 1) / 10.0)
        
        # Stack channels: [color, padding_mask]
        img = np.stack([img_normalized, padding_mask], axis=0)  # (2, H, W)
        
        # Simple augmentation for training
        if self.augment:
            # Random horizontal flip
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=2).copy()
            # Random vertical flip
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=1).copy()
        
        # Load annotations
        with open(label_path) as f:
            annotations = json.load(f)
        
        # Convert to tensors for detection
        boxes = []
        labels = []
        
        for shape in annotations['shapes']:
            # Use normalized bbox (values between 0 and 1)
            bbox = shape['bbox_normalized']
            # Convert from [x_center, y_center, width, height] to [x1, y1, x2, y2]
            x_center, y_center, w, h = bbox
            x1 = x_center - w / 2
            y1 = y_center - h / 2
            x2 = x_center + w / 2
            y2 = y_center + h / 2
            
            boxes.append([x1, y1, x2, y2])
            labels.append(self.class_to_idx[shape['class']])
        
        boxes = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)
        
        return torch.tensor(img), boxes, labels


class ImprovedShapeDetector(nn.Module):
    """Improved detection model optimized for 30x30 images with specific characteristics"""
    def __init__(self, num_classes=14, grid_size=15, num_anchors=3):
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.num_anchors = num_anchors
        
        # IMPROVED BACKBONE - Less aggressive pooling, more spatial preservation
        # Input: 2 channels (color + padding mask)
        self.conv1 = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )  # 30x30
        
        self.pool1 = nn.MaxPool2d(2, 2)  # 15x15
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )  # 15x15
        
        # NO MORE POOLING - Keep 15x15 resolution for grid_size=15
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )  # 15x15
        
        # Multi-scale features with skip connections
        # Upsample early features to match 15x15
        self.skip_conv1 = nn.Sequential(
            nn.Conv2d(32, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        self.skip_conv2 = nn.Sequential(
            nn.Conv2d(64, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        
        # Combine features: 128 + 64 + 64 = 256
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Detection head: predicts objectness, bbox, and class per anchor
        # Output: (grid_size, grid_size, num_anchors * (5 + num_classes))
        self.detection_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_anchors * (5 + num_classes), 1)
        )
        
        # Ensure correct grid size (should naturally be 15x15 now)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        
    def forward(self, x):
        # Extract features at different scales
        f1 = self.conv1(x)  # 30x30, 32 channels
        f1_pooled = self.pool1(f1)  # 15x15, 32 channels
        
        f2 = self.conv2(f1_pooled)  # 15x15, 64 channels
        
        f3 = self.conv3(f2)  # 15x15, 128 channels
        
        # Skip connections - already at 15x15, just reduce channels
        skip1 = self.skip_conv1(f1_pooled)  # 15x15, 64 channels
        skip2 = self.skip_conv2(f2)  # 15x15, 64 channels
        
        # Concatenate multi-scale features
        fused = torch.cat([f3, skip1, skip2], dim=1)  # 15x15, 256 channels
        
        # Fuse features
        features = self.feature_fusion(fused)
        
        # Ensure correct size
        features = self.adaptive_pool(features)
        
        # Detection head
        output = self.detection_head(features)
        
        batch_size = x.size(0)
        # Reshape to (batch, grid, grid, anchors, 5+num_classes)
        output = output.view(batch_size, self.num_anchors, 
                            5 + self.num_classes, 
                            self.grid_size, self.grid_size)
        output = output.permute(0, 3, 4, 1, 2).contiguous()
        
        return output


class ImprovedDetectionLoss(nn.Module):
    """Improved loss with focal loss for classes and smooth L1 for boxes"""
    def __init__(self, num_classes, grid_size, lambda_coord=10.0, lambda_noobj=0.5, 
                 lambda_obj=5.0, focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.lambda_obj = lambda_obj
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
    def focal_loss(self, pred, target):
        """Focal loss for handling class imbalance"""
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = self.focal_alpha * (1 - p_t) ** self.focal_gamma * ce_loss
        return focal_loss.mean()
    
    def smooth_l1_loss(self, pred, target):
        """Smooth L1 loss for bbox regression"""
        return F.smooth_l1_loss(pred, target, reduction='mean', beta=0.1)
    
    def forward(self, predictions, targets_boxes, targets_labels):
        batch_size = predictions.size(0)
        device = predictions.device
        
        # Parse predictions
        pred_objectness = predictions[..., 0]
        pred_boxes = predictions[..., 1:5]
        pred_classes = predictions[..., 5:]
        
        total_loss = 0
        obj_loss_total = 0
        box_loss_total = 0
        cls_loss_total = 0
        num_objects = 0
        
        for b in range(batch_size):
            boxes = targets_boxes[b]
            labels = targets_labels[b]
            
            if len(boxes) == 0:
                # No objects, penalize objectness predictions
                noobj_loss = self.lambda_noobj * F.binary_cross_entropy_with_logits(
                    pred_objectness[b], 
                    torch.zeros_like(pred_objectness[b]),
                    reduction='mean'
                )
                total_loss += noobj_loss
                obj_loss_total += noobj_loss.item()
                continue
            
            num_objects += len(boxes)
            
            # Create target grid
            target_obj = torch.zeros_like(pred_objectness[b])
            target_boxes_grid = torch.zeros_like(pred_boxes[b])
            target_classes_list = []
            pred_classes_list = []
            responsible_mask = torch.zeros_like(pred_objectness[b], dtype=torch.bool)
            
            for box, label in zip(boxes, labels):
                x1, y1, x2, y2 = box
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2
                
                # Find responsible grid cell
                grid_x = int(x_center * self.grid_size)
                grid_y = int(y_center * self.grid_size)
                grid_x = min(grid_x, self.grid_size - 1)
                grid_y = min(grid_y, self.grid_size - 1)
                
                # Assign to first anchor (simplified - could use IoU-based assignment)
                anchor_idx = 0
                target_obj[grid_y, grid_x, anchor_idx] = 1
                target_boxes_grid[grid_y, grid_x, anchor_idx] = box
                target_classes_list.append(label)
                pred_classes_list.append(pred_classes[b, grid_y, grid_x, anchor_idx])
                responsible_mask[grid_y, grid_x, anchor_idx] = True
            
            # Objectness loss
            obj_mask = target_obj > 0
            noobj_mask = target_obj == 0
            
            # Use BCE with logits for stability
            obj_loss = self.lambda_obj * F.binary_cross_entropy_with_logits(
                pred_objectness[b][obj_mask],
                target_obj[obj_mask],
                reduction='sum'
            )
            
            noobj_loss = self.lambda_noobj * F.binary_cross_entropy_with_logits(
                pred_objectness[b][noobj_mask],
                target_obj[noobj_mask],
                reduction='sum'
            )
            
            # Box loss (only for cells with objects) - use smooth L1
            box_loss = 0
            if obj_mask.any():
                # Apply sigmoid to predicted boxes
                pred_boxes_sigmoid = torch.sigmoid(pred_boxes[b][obj_mask])
                box_loss = self.lambda_coord * self.smooth_l1_loss(
                    pred_boxes_sigmoid,
                    target_boxes_grid[obj_mask]
                )
            
            # Class loss with focal loss
            cls_loss = 0
            if len(pred_classes_list) > 0:
                pred_classes_tensor = torch.stack(pred_classes_list)
                target_classes_tensor = torch.stack(target_classes_list)
                cls_loss = self.focal_loss(pred_classes_tensor, target_classes_tensor)
            
            total_loss += obj_loss + noobj_loss + box_loss + cls_loss
            obj_loss_total += (obj_loss + noobj_loss).item()
            box_loss_total += box_loss.item() if isinstance(box_loss, torch.Tensor) else 0
            cls_loss_total += cls_loss.item() if isinstance(cls_loss, torch.Tensor) else 0
        
        # Normalize by batch size
        return total_loss / batch_size, obj_loss_total / batch_size, box_loss_total / batch_size, cls_loss_total / batch_size


def train_model(data_dir='shape_detection_dataset_single', 
                epochs=100, 
                batch_size=32, 
                lr=0.001,
                warmup_epochs=5,
                device='cuda' if torch.cuda.is_available() else 'cpu'):
    
    # Load datasets with augmentation
    train_dataset = ShapeDataset(data_dir, 'train', augment=True)
    val_dataset = ShapeDataset(data_dir, 'val', augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=4, collate_fn=collate_fn,
                             pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=4, collate_fn=collate_fn,
                           pin_memory=True)
    
    # Initialize model with higher grid resolution
    model = ImprovedShapeDetector(num_classes=len(train_dataset.classes), grid_size=15)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss and optimizer with improved settings
    criterion = ImprovedDetectionLoss(
        num_classes=len(train_dataset.classes), 
        grid_size=15,
        lambda_coord=10.0,  # Higher weight for bbox accuracy
        lambda_noobj=0.5,
        lambda_obj=5.0,
        focal_alpha=0.25,
        focal_gamma=2.0
    )
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Warmup + Cosine annealing schedule
    def warmup_cosine_schedule(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / (epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_cosine_schedule)
    
    # Gradient clipping
    max_grad_norm = 1.0
    
    # Training history
    history = {
        'train_loss': [], 
        'val_loss': [],
        'train_obj_loss': [],
        'train_box_loss': [],
        'train_cls_loss': [],
        'lr': []
    }
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_obj_loss = 0
        train_box_loss = 0
        train_cls_loss = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for imgs, boxes, labels in pbar:
            imgs = imgs.to(device)
            boxes = [b.to(device) for b in boxes]
            labels = [l.to(device) for l in labels]
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss, obj_l, box_l, cls_l = criterion(outputs, boxes, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            optimizer.step()
            
            train_loss += loss.item()
            train_obj_loss += obj_l
            train_box_loss += box_l
            train_cls_loss += cls_l
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        avg_train_loss = train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        history['train_obj_loss'].append(train_obj_loss / len(train_loader))
        history['train_box_loss'].append(train_box_loss / len(train_loader))
        history['train_cls_loss'].append(train_cls_loss / len(train_loader))
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        # Validation
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for imgs, boxes, labels in val_loader:
                imgs = imgs.to(device)
                boxes = [b.to(device) for b in boxes]
                labels = [l.to(device) for l in labels]
                
                outputs = model(imgs)
                loss, _, _, _ = criterion(outputs, boxes, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        history['val_loss'].append(avg_val_loss)
        
        # Update learning rate
        scheduler.step()
        
        print(f'\nEpoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')
        print(f'  Obj: {history["train_obj_loss"][-1]:.4f} | '
              f'Box: {history["train_box_loss"][-1]:.4f} | '
              f'Cls: {history["train_cls_loss"][-1]:.4f}')
        print(f'  LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'grid_size': 15,
            }, 'best_shape_detector_improved.pth')
            print(f'  ✓ Saved best model!')
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'history': history,
            }, f'checkpoint_epoch_{epoch+1}.pth')
    
    # Plot training history
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Overall Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Component losses
    axes[0, 1].plot(history['train_obj_loss'], label='Objectness Loss', linewidth=2)
    axes[0, 1].plot(history['train_box_loss'], label='Box Loss', linewidth=2)
    axes[0, 1].plot(history['train_cls_loss'], label='Class Loss', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Loss Components')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1, 0].plot(history['lr'], linewidth=2, color='green')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Loss ratio
    axes[1, 1].plot(history['train_loss'], label='Train', linewidth=2)
    axes[1, 1].plot(history['val_loss'], label='Val', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss (log scale)')
    axes[1, 1].set_title('Loss (Log Scale)')
    axes[1, 1].set_yscale('log')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history_improved.png', dpi=150)
    plt.close()
    
    return model, history


def collate_fn(batch):
    imgs = torch.stack([item[0] for item in batch])
    boxes = [item[1] for item in batch]
    labels = [item[2] for item in batch]
    return imgs, boxes, labels


if __name__ == '__main__':
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    print("\n" + "="*60)
    print("IMPROVED SHAPE DETECTOR TRAINING")
    print("="*60)
    print("\nKey improvements:")
    print("  ✓ Two-channel input (color + padding mask)")
    print("  ✓ Higher grid resolution (15x15 vs 6x6)")
    print("  ✓ Multi-scale feature extraction")
    print("  ✓ Focal loss for class imbalance")
    print("  ✓ Smooth L1 for bbox regression")
    print("  ✓ Better loss weighting for small objects")
    print("  ✓ Warmup + cosine annealing schedule")
    print("  ✓ Gradient clipping")
    print("  ✓ Data augmentation")
    print("="*60 + "\n")
    
    model, history = train_model(
        data_dir='shape_detection_dataset_single',
        epochs=100,
        batch_size=256,
        lr=0.001,
        warmup_epochs=5
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Best validation loss: {min(history['val_loss']):.4f}")
    print("Model saved as 'best_shape_detector_improved.pth'")
    print("Training plot saved as 'training_history_improved.png'")
    print("="*60)
