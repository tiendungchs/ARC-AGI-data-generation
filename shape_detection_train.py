import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

class ShapeDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        self.images_dir = Path(data_dir) / split / 'images'
        self.labels_dir = Path(data_dir) / split / 'labels'
        self.samples = sorted(list(self.images_dir.glob('*.npy')))
        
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
        
        # Normalize: handle padding (-1) and regular values (0-9)
        img = np.where(img == -1, 0, img / 9.0)
        
        # Add channel dimension
        img = img[np.newaxis, ...]  # (1, H, W)
        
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


class SmallShapeDetector(nn.Module):
    """Lightweight detection model for 30x30 images"""
    def __init__(self, num_classes=14, grid_size=6, num_anchors=3):
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.num_anchors = num_anchors
        
        # Feature extraction backbone
        self.backbone = nn.Sequential(
            # 30x30 -> 28x28
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 7x7
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        
        # Detection head: predicts class scores and bbox for each grid cell
        # Output: (grid_size, grid_size, num_anchors * (5 + num_classes))
        # 5 = objectness + 4 bbox coords
        self.detection_head = nn.Sequential(
            nn.Conv2d(256, 128, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_anchors * (5 + num_classes), 1)
        )
        
        # Adaptive pooling to ensure correct grid size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((grid_size, grid_size))
        
    def forward(self, x):
        features = self.backbone(x)
        features = self.adaptive_pool(features)
        output = self.detection_head(features)
        
        batch_size = x.size(0)
        # Reshape to (batch, grid, grid, anchors, 5+num_classes)
        output = output.view(batch_size, self.num_anchors, 
                            5 + self.num_classes, 
                            self.grid_size, self.grid_size)
        output = output.permute(0, 3, 4, 1, 2).contiguous()
        
        return output


class DetectionLoss(nn.Module):
    def __init__(self, num_classes, grid_size, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.grid_size = grid_size
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        
    def forward(self, predictions, targets_boxes, targets_labels):
        batch_size = predictions.size(0)
        device = predictions.device
        
        # Parse predictions
        pred_objectness = torch.sigmoid(predictions[..., 0])
        pred_boxes = torch.sigmoid(predictions[..., 1:5])
        pred_classes = predictions[..., 5:]
        
        total_loss = 0
        obj_loss_total = 0
        box_loss_total = 0
        cls_loss_total = 0
        
        for b in range(batch_size):
            boxes = targets_boxes[b]
            labels = targets_labels[b]
            
            if len(boxes) == 0:
                # No objects, penalize objectness predictions
                noobj_loss = self.lambda_noobj * (pred_objectness[b] ** 2).mean()
                total_loss += noobj_loss
                continue
            
            # Create target grid
            target_obj = torch.zeros_like(pred_objectness[b])
            target_boxes_grid = torch.zeros_like(pred_boxes[b])
            target_classes_grid = torch.zeros(self.grid_size, self.grid_size, 
                                             pred_classes.size(-2), self.num_classes, 
                                             device=device)
            
            for box, label in zip(boxes, labels):
                x1, y1, x2, y2 = box
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2
                
                # Find responsible grid cell
                grid_x = int(x_center * self.grid_size)
                grid_y = int(y_center * self.grid_size)
                grid_x = min(grid_x, self.grid_size - 1)
                grid_y = min(grid_y, self.grid_size - 1)
                
                # Assign to first anchor (simplified)
                target_obj[grid_y, grid_x, 0] = 1
                target_boxes_grid[grid_y, grid_x, 0] = box
                target_classes_grid[grid_y, grid_x, 0, label] = 1
            
            # Objectness loss
            obj_mask = target_obj > 0
            noobj_mask = target_obj == 0
            
            obj_loss = ((pred_objectness[b][obj_mask] - target_obj[obj_mask]) ** 2).sum()
            noobj_loss = self.lambda_noobj * ((pred_objectness[b][noobj_mask]) ** 2).sum()
            
            # Box loss (only for cells with objects)
            box_loss = 0
            if obj_mask.any():
                box_loss = self.lambda_coord * nn.functional.mse_loss(
                    pred_boxes[b][obj_mask], 
                    target_boxes_grid[obj_mask],
                    reduction='sum'
                )
            
            # Class loss
            cls_loss = 0
            if obj_mask.any():
                cls_loss = nn.functional.cross_entropy(
                    pred_classes[b][obj_mask].view(-1, self.num_classes),
                    target_classes_grid[obj_mask].argmax(dim=-1).view(-1),
                    reduction='sum'
                )
            
            total_loss += obj_loss + noobj_loss + box_loss + cls_loss
            obj_loss_total += (obj_loss + noobj_loss).item()
            box_loss_total += box_loss.item() if isinstance(box_loss, torch.Tensor) else 0
            cls_loss_total += cls_loss.item() if isinstance(cls_loss, torch.Tensor) else 0
        
        return total_loss / batch_size, obj_loss_total, box_loss_total, cls_loss_total


def train_model(data_dir='shape_detection_dataset', 
                epochs=50, 
                batch_size=32, 
                lr=0.001,
                device= 'cuda' if torch.cuda.is_available() else 'cpu'):
    
    # Load datasets
    train_dataset = ShapeDataset(data_dir, 'train')
    val_dataset = ShapeDataset(data_dir, 'val')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=4, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=4, collate_fn=collate_fn)
    
    # Initialize model
    model = SmallShapeDetector(num_classes=len(train_dataset.classes))
    model = model.to(device)
    
    # Loss and optimizer
    criterion = DetectionLoss(num_classes=len(train_dataset.classes), grid_size=6)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                     factor=0.5, patience=5)
    
    # Training history
    history = {'train_loss': [], 'val_loss': []}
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
            optimizer.step()
            
            train_loss += loss.item()
            train_obj_loss += obj_l
            train_box_loss += box_l
            train_cls_loss += cls_l
            
            pbar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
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
        
        scheduler.step(avg_val_loss)
        
        print(f'Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}')
        print(f'  Obj: {train_obj_loss/len(train_loader):.4f}, '
              f'Box: {train_box_loss/len(train_loader):.4f}, '
              f'Cls: {train_cls_loss/len(train_loader):.4f}')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
            }, 'best_shape_detector.pth')
            print(f'  Saved best model!')
    
    # Plot training history
    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training History')
    plt.savefig('training_history.png')
    plt.close()
    
    return model, history


def collate_fn(batch):
    imgs = torch.stack([item[0] for item in batch])
    boxes = [item[1] for item in batch]
    labels = [item[2] for item in batch]
    return imgs, boxes, labels


if __name__ == '__main__':
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    model, history = train_model(
        data_dir='shape_detection_dataset_single',
        epochs=13,
        batch_size=512,
        lr=0.001
    )
    
    print("\nTraining complete!")
    print(f"Best validation loss: {min(history['val_loss']):.4f}")
    print("Model saved as 'best_shape_detector_test.pth'")
    print("Training plot saved as 'training_history.png'")