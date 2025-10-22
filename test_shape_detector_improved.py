import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
import shutil

# Import the improved model
from shape_detection_train_improved import ImprovedShapeDetector


def load_model(model_path, num_classes=14, device='cpu'):
    """Load the trained model"""
    checkpoint = torch.load(model_path, map_location=device)
    grid_size = checkpoint.get('grid_size', 15)  # Default to 15 if not specified
    
    model = ImprovedShapeDetector(num_classes=num_classes, grid_size=grid_size)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model, grid_size


def decode_predictions(predictions, confidence_threshold=0.5, iou_threshold=0.5):
    """
    Decode model predictions to bounding boxes
    
    Args:
        predictions: Model output (batch, grid_h, grid_w, anchors, 5+num_classes)
        confidence_threshold: Minimum confidence score
        iou_threshold: IoU threshold for NMS
    
    Returns:
        List of detections per image: [(boxes, scores, classes), ...]
    """
    batch_size, grid_h, grid_w, num_anchors, _ = predictions.shape
    num_classes = predictions.shape[-1] - 5
    
    detections = []
    
    for b in range(batch_size):
        pred = predictions[b]
        
        # Parse predictions
        objectness = torch.sigmoid(pred[..., 0])
        boxes_raw = torch.sigmoid(pred[..., 1:5])
        class_scores = torch.softmax(pred[..., 5:], dim=-1)
        
        # Find confident predictions
        mask = objectness > confidence_threshold
        
        if not mask.any():
            detections.append((torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0, dtype=torch.long)))
            continue
        
        # Get coordinates of confident predictions
        grid_y, grid_x, anchor_idx = torch.where(mask)
        
        # Extract boxes, scores, and classes
        conf_scores = objectness[mask]
        pred_boxes = boxes_raw[mask]
        pred_classes = class_scores[mask]
        
        # Get class with highest score
        class_conf, class_idx = pred_classes.max(dim=-1)
        
        # Combine objectness and class confidence
        final_scores = conf_scores * class_conf
        
        # Apply NMS
        keep_indices = nms(pred_boxes, final_scores, iou_threshold)
        
        final_boxes = pred_boxes[keep_indices]
        final_scores = final_scores[keep_indices]
        final_classes = class_idx[keep_indices]
        
        detections.append((final_boxes, final_scores, final_classes))
    
    return detections


def nms(boxes, scores, iou_threshold):
    """
    Non-Maximum Suppression
    
    Args:
        boxes: Tensor of shape (N, 4) in format [x1, y1, x2, y2]
        scores: Tensor of shape (N,)
        iou_threshold: IoU threshold
    
    Returns:
        List of indices to keep
    """
    if len(boxes) == 0:
        return []
    
    # Sort by score
    sorted_indices = torch.argsort(scores, descending=True)
    
    keep = []
    while len(sorted_indices) > 0:
        # Take the box with highest score
        current = sorted_indices[0]
        keep.append(current.item())
        
        if len(sorted_indices) == 1:
            break
        
        # Calculate IoU with remaining boxes
        current_box = boxes[current].unsqueeze(0)
        remaining_boxes = boxes[sorted_indices[1:]]
        
        ious = calculate_iou(current_box, remaining_boxes)
        
        # Keep boxes with IoU below threshold
        sorted_indices = sorted_indices[1:][ious[0] < iou_threshold]
    
    return keep


def calculate_iou(box1, box2):
    """
    Calculate IoU between boxes
    
    Args:
        box1: Tensor of shape (1, 4) or (N, 4)
        box2: Tensor of shape (M, 4)
    
    Returns:
        IoU tensor of shape (N, M) or (1, M)
    """
    # Expand dimensions for broadcasting
    b1_x1, b1_y1, b1_x2, b1_y2 = box1[:, 0:1], box1[:, 1:2], box1[:, 2:3], box1[:, 3:4]
    b2_x1, b2_y1, b2_x2, b2_y2 = box2[:, 0:1].T, box2[:, 1:2].T, box2[:, 2:3].T, box2[:, 3:4].T
    
    # Intersection area
    inter_x1 = torch.maximum(b1_x1, b2_x1)
    inter_y1 = torch.maximum(b1_y1, b2_y1)
    inter_x2 = torch.minimum(b1_x2, b2_x2)
    inter_y2 = torch.minimum(b1_y2, b2_y2)
    
    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    
    # Union area
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union_area = b1_area + b2_area.T - inter_area
    
    # IoU
    iou = inter_area / (union_area + 1e-6)
    
    return iou


def visualize_detections(image, gt_boxes, gt_labels, pred_boxes, pred_scores, pred_labels, 
                        classes, save_path=None, show=False):
    """
    Visualize ground truth and predicted bounding boxes
    
    Args:
        image: numpy array (H, W) or (C, H, W) - first channel is color
        gt_boxes: Ground truth boxes (N, 4) in normalized coords
        gt_labels: Ground truth labels (N,)
        pred_boxes: Predicted boxes (M, 4) in normalized coords
        pred_scores: Prediction scores (M,)
        pred_labels: Predicted labels (M,)
        classes: List of class names
        save_path: Path to save the visualization
        show: Whether to show the plot
    """
    # Prepare image - use only color channel
    if image.ndim == 3:
        image = image[0]  # Take color channel
    
    h, w = image.shape
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    
    # Ground truth
    ax = axes[0]
    ax.imshow(image, cmap='tab10', vmin=0, vmax=1)
    ax.set_title('Ground Truth', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    for box, label in zip(gt_boxes, gt_labels):
        x1, y1, x2, y2 = box * np.array([w, h, w, h])
        width = x2 - x1
        height = y2 - y1
        offset = -0.5
        rect = patches.Rectangle((x1 + offset, y1 + offset), width, height, 
                                 linewidth=2, edgecolor='green', 
                                 facecolor='none', linestyle='-')
        ax.add_patch(rect)
        
        # Add label
        class_name = classes[label] if label < len(classes) else f'Class {label}'
        ax.text(x1 + offset, y1 + offset - 2, class_name, 
               color='green', fontsize=9, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    # Predictions
    ax = axes[1]
    ax.imshow(image, cmap='tab10', vmin=0, vmax=1)
    ax.set_title('Predictions', fontsize=14, fontweight='bold')
    ax.axis('off')
    
    for box, score, label in zip(pred_boxes, pred_scores, pred_labels):
        x1, y1, x2, y2 = box * np.array([w, h, w, h])
        width = x2 - x1
        height = y2 - y1
        
        rect = patches.Rectangle((x1, y1), width, height, 
                                 linewidth=2, edgecolor='red', 
                                 facecolor='none', linestyle='-')
        ax.add_patch(rect)
        
        # Add label with confidence
        class_name = classes[label] if label < len(classes) else f'Class {label}'
        label_text = f'{class_name}: {score:.2f}'
        ax.text(x1, y1 - 2, label_text, 
               color='red', fontsize=9, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


def calculate_metrics(pred_boxes, pred_labels, gt_boxes, gt_labels, iou_threshold=0.5):
    """
    Calculate precision, recall, and accuracy metrics
    """
    if len(gt_boxes) == 0:
        return {'precision': 0, 'recall': 0, 'accuracy': 0}
    
    if len(pred_boxes) == 0:
        return {'precision': 0, 'recall': 0, 'accuracy': 0}
    
    # Calculate IoU matrix
    iou_matrix = calculate_iou(
        torch.tensor(pred_boxes),
        torch.tensor(gt_boxes)
    ).numpy()
    
    # Match predictions to ground truth
    matched_gt = set()
    correct_predictions = 0
    
    for i in range(len(pred_boxes)):
        max_iou_idx = iou_matrix[i].argmax()
        max_iou = iou_matrix[i, max_iou_idx]
        
        if max_iou >= iou_threshold and max_iou_idx not in matched_gt:
            matched_gt.add(max_iou_idx)
            if pred_labels[i] == gt_labels[max_iou_idx]:
                correct_predictions += 1
    
    precision = correct_predictions / len(pred_boxes) if len(pred_boxes) > 0 else 0
    recall = correct_predictions / len(gt_boxes) if len(gt_boxes) > 0 else 0
    accuracy = correct_predictions / max(len(pred_boxes), len(gt_boxes))
    
    return {'precision': precision, 'recall': recall, 'accuracy': accuracy}


def test_model(model_path='best_shape_detector_improved.pth',
               data_dir='shape_detection_dataset_single',
               output_dir='test_results_improved',
               num_samples=50,
               confidence_threshold=0.3,
               iou_threshold=0.5,
               device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Test the trained model and save visualizations
    
    Args:
        model_path: Path to the saved model
        data_dir: Path to the dataset directory
        output_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        confidence_threshold: Minimum confidence for detections
        iou_threshold: IoU threshold for NMS
        device: Device to run inference on
    """
    print(f"Using device: {device}")
    
    # Create output directory
    output_path = Path(output_dir)
    if output_path.exists():
        shutil.rmtree(output_path)
    output_path.mkdir(exist_ok=True)
    
    # Load classes
    classes_path = Path(data_dir) / 'classes.txt'
    with open(classes_path) as f:
        classes = [line.strip() for line in f]
    
    print(f"Classes: {classes}")
    print(f"Number of classes: {len(classes)}")
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    model, grid_size = load_model(model_path, num_classes=len(classes), device=device)
    print(f"Model loaded successfully! Grid size: {grid_size}")
    
    # Load validation data
    val_images_dir = Path(data_dir) / 'val' / 'images'
    val_labels_dir = Path(data_dir) / 'val' / 'labels'
    
    image_files = sorted(list(val_images_dir.glob('*.npy')))[:num_samples]
    print(f"\nTesting on {len(image_files)} samples...")
    
    # Track metrics
    total_gt_objects = 0
    total_pred_objects = 0
    total_precision = 0
    total_recall = 0
    total_accuracy = 0
    
    # Process each image
    for idx, img_path in enumerate(tqdm(image_files, desc="Processing images")):
        # Load image
        img = np.load(img_path).astype(np.float32)
        
        # Apply same preprocessing as training
        padding_mask = (img != -1).astype(np.float32)
        img_normalized = np.where(img == -1, 0.0, (img + 1) / 10.0)
        img_input = np.stack([img_normalized, padding_mask], axis=0)  # (2, H, W)
        
        img_tensor = torch.tensor(img_input[np.newaxis, ...]).to(device)
        
        # Load ground truth
        label_path = val_labels_dir / f"{img_path.stem}.json"
        with open(label_path) as f:
            annotations = json.load(f)
        
        gt_boxes = []
        gt_labels = []
        
        for shape in annotations['shapes']:
            bbox = shape['bbox_normalized']
            x_center, y_center, w, h = bbox
            x1 = x_center - w / 2
            y1 = y_center - h / 2
            x2 = x_center + w / 2
            y2 = y_center + h / 2
            
            gt_boxes.append([x1, y1, x2, y2])
            gt_labels.append(classes.index(shape['class']))
        
        gt_boxes = np.array(gt_boxes) if gt_boxes else np.zeros((0, 4))
        gt_labels = np.array(gt_labels) if gt_labels else np.zeros((0,), dtype=int)
        
        # Run inference
        with torch.no_grad():
            predictions = model(img_tensor)
        
        # Decode predictions
        detections = decode_predictions(predictions, 
                                       confidence_threshold=confidence_threshold,
                                       iou_threshold=iou_threshold)
        pred_boxes, pred_scores, pred_labels = detections[0]
        
        # Convert to numpy
        pred_boxes = pred_boxes.cpu().numpy()
        pred_scores = pred_scores.cpu().numpy()
        pred_labels = pred_labels.cpu().numpy()
        
        # Calculate metrics
        if len(gt_boxes) > 0:
            metrics = calculate_metrics(pred_boxes, pred_labels, gt_boxes, gt_labels)
            total_precision += metrics['precision']
            total_recall += metrics['recall']
            total_accuracy += metrics['accuracy']
        
        # Update metrics
        total_gt_objects += len(gt_boxes)
        total_pred_objects += len(pred_boxes)
        
        # Visualize
        save_path = output_path / f"test_{idx:04d}.png"
        visualize_detections(img_input, gt_boxes, gt_labels, 
                           pred_boxes, pred_scores, pred_labels,
                           classes, save_path=save_path, show=False)
    
    # Calculate average metrics
    avg_precision = total_precision / len(image_files)
    avg_recall = total_recall / len(image_files)
    avg_accuracy = total_accuracy / len(image_files)
    
    # Print summary
    print("\n" + "="*60)
    print("TESTING SUMMARY")
    print("="*60)
    print(f"Total samples processed: {len(image_files)}")
    print(f"Total ground truth objects: {total_gt_objects}")
    print(f"Total predicted objects: {total_pred_objects}")
    print(f"Average GT objects per image: {total_gt_objects / len(image_files):.2f}")
    print(f"Average predicted objects per image: {total_pred_objects / len(image_files):.2f}")
    print(f"\nMetrics:")
    print(f"  Average Precision: {avg_precision:.3f}")
    print(f"  Average Recall: {avg_recall:.3f}")
    print(f"  Average Accuracy: {avg_accuracy:.3f}")
    print(f"\nResults saved to: {output_path.absolute()}")
    print("="*60)


if __name__ == '__main__':
    # Test the model
    test_model(
        model_path='best_shape_detector_improved.pth',
        data_dir='shape_detection_dataset_single',
        output_dir='test_results_improved',
        num_samples=50,  # Number of samples to visualize
        confidence_threshold=0.3,  # Lower threshold to see more predictions
        iou_threshold=0.5,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
