"""
Quick comparison script to visualize the architectural differences
and verify the improved model works correctly.
"""

import torch
from shape_detection_train import SmallShapeDetector
from shape_detection_train_improved import ImprovedShapeDetector

def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def test_forward_pass(model, input_tensor, name):
    """Test forward pass and print output shape"""
    print(f"\n{name}:")
    print(f"  Input shape: {input_tensor.shape}")
    
    try:
        with torch.no_grad():
            output = model(input_tensor)
        print(f"  Output shape: {output.shape}")
        print(f"  ✓ Forward pass successful")
        return True
    except Exception as e:
        print(f"  ✗ Forward pass failed: {e}")
        return False

def analyze_model_architecture():
    """Compare original vs improved models"""
    
    print("="*70)
    print("MODEL ARCHITECTURE COMPARISON")
    print("="*70)
    
    # Create models
    original_model = SmallShapeDetector(num_classes=14, grid_size=6)
    improved_model = ImprovedShapeDetector(num_classes=14, grid_size=15)
    
    # Count parameters
    orig_total, orig_trainable = count_parameters(original_model)
    imp_total, imp_trainable = count_parameters(improved_model)
    
    print("\n" + "─"*70)
    print("PARAMETER COUNTS")
    print("─"*70)
    
    print(f"\nOriginal Model:")
    print(f"  Total parameters: {orig_total:,}")
    print(f"  Trainable parameters: {orig_trainable:,}")
    
    print(f"\nImproved Model:")
    print(f"  Total parameters: {imp_total:,}")
    print(f"  Trainable parameters: {imp_trainable:,}")
    
    print(f"\nDifference:")
    print(f"  Additional parameters: {imp_total - orig_total:,} ({((imp_total/orig_total)-1)*100:.1f}% increase)")
    
    # Test forward passes
    print("\n" + "─"*70)
    print("FORWARD PASS TESTS")
    print("─"*70)
    
    # Original model: 1 channel input
    batch_size = 4
    original_input = torch.randn(batch_size, 1, 30, 30)
    test_forward_pass(original_model, original_input, "Original Model")
    
    # Improved model: 2 channel input
    improved_input = torch.randn(batch_size, 2, 30, 30)
    test_forward_pass(improved_model, improved_input, "Improved Model")
    
    # Grid size comparison
    print("\n" + "─"*70)
    print("GRID COMPARISON")
    print("─"*70)
    
    print(f"\nOriginal Model:")
    print(f"  Grid size: 6x6")
    print(f"  Cell size: ~5x5 pixels")
    print(f"  Total grid cells: 36")
    print(f"  Anchors per cell: 3")
    print(f"  Total anchors: 108")
    
    print(f"\nImproved Model:")
    print(f"  Grid size: 15x15")
    print(f"  Cell size: 2x2 pixels")
    print(f"  Total grid cells: 225")
    print(f"  Anchors per cell: 3")
    print(f"  Total anchors: 675")
    
    print(f"\nDifference:")
    print(f"  Grid cells increase: {225/36:.1f}x more cells")
    print(f"  Total anchors increase: {675/108:.1f}x more anchors")
    print(f"  Spatial resolution: {2.5:.1f}x finer")
    
    # Architecture details
    print("\n" + "─"*70)
    print("ARCHITECTURE DETAILS")
    print("─"*70)
    
    print("\nOriginal Model:")
    print("  Input: 1 channel (30x30)")
    print("  ├─ Conv + Pool: 30x30 → 14x14")
    print("  ├─ Conv + Pool: 14x14 → 7x7")
    print("  ├─ Conv layers: 7x7 (stays)")
    print("  ├─ Adaptive Pool: 7x7 → 6x6")
    print("  └─ Detection Head: 6x6 → predictions")
    print("  Features: Single scale")
    print("  Skip connections: None")
    
    print("\nImproved Model:")
    print("  Input: 2 channels (30x30)")
    print("  ├─ Conv blocks: 30x30 (stays)")
    print("  ├─ Pool: 30x30 → 15x15")
    print("  ├─ Conv blocks: 15x15 (stays)")
    print("  ├─ Feature fusion: Multi-scale at 15x15")
    print("  ├─ Adaptive Pool: 15x15 → 15x15 (identity)")
    print("  └─ Detection Head: 15x15 → predictions")
    print("  Features: Multi-scale (32+64+128 channels)")
    print("  Skip connections: Yes (3 levels)")
    
    # Loss function comparison
    print("\n" + "─"*70)
    print("LOSS FUNCTION COMPARISON")
    print("─"*70)
    
    print("\nOriginal Loss:")
    print("  Objectness: MSE")
    print("  Bounding Box: MSE")
    print("  Classification: Cross-entropy")
    print("  Weights: λ_coord=5.0, λ_noobj=0.5")
    
    print("\nImproved Loss:")
    print("  Objectness: BCE with logits")
    print("  Bounding Box: Smooth L1 (β=0.1)")
    print("  Classification: Focal loss (α=0.25, γ=2.0)")
    print("  Weights: λ_coord=10.0, λ_obj=5.0, λ_noobj=0.5")
    
    # Training improvements
    print("\n" + "─"*70)
    print("TRAINING IMPROVEMENTS")
    print("─"*70)
    
    print("\nOriginal Training:")
    print("  Optimizer: Adam")
    print("  LR Schedule: ReduceLROnPlateau")
    print("  Initial LR: 0.001")
    print("  Augmentation: None")
    print("  Gradient clipping: None")
    print("  Weight decay: None")
    
    print("\nImproved Training:")
    print("  Optimizer: AdamW")
    print("  LR Schedule: Warmup (5 epochs) + Cosine annealing")
    print("  Initial LR: 0.001")
    print("  Augmentation: Horizontal & vertical flips")
    print("  Gradient clipping: Max norm 1.0")
    print("  Weight decay: 0.01")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    improvements = [
        ("Input channels", "1", "2 (color + padding mask)"),
        ("Grid resolution", "6x6", "15x15 (2.5x finer)"),
        ("Downsampling", "2 pools", "1 pool (less info loss)"),
        ("Skip connections", "None", "Multi-scale fusion"),
        ("Bbox loss", "MSE", "Smooth L1 (more robust)"),
        ("Class loss", "CE", "Focal (handles imbalance)"),
        ("LR schedule", "Plateau", "Warmup + Cosine"),
        ("Augmentation", "None", "Flips"),
        ("Parameters", f"{orig_total:,}", f"{imp_total:,} (+{((imp_total/orig_total)-1)*100:.0f}%)"),
    ]
    
    print(f"\n{'Aspect':<20} {'Original':<25} {'Improved':<30}")
    print("─"*70)
    for aspect, orig, imp in improvements:
        print(f"{aspect:<20} {orig:<25} {imp:<30}")
    
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
1. 🔥 Much finer spatial resolution (15x15 vs 6x6 grid)
   → Better localization for small shapes

2. 🔥 Reduced downsampling (1 vs 2 pools)
   → Preserves crucial spatial information

3. ⭐ Multi-scale features with skip connections
   → Captures both fine details and semantic meaning

4. ⭐ Better loss functions (Smooth L1 + Focal)
   → More robust training and handles class imbalance

5. ⭐ Improved training strategy
   → Warmup, cosine decay, augmentation, clipping

6. ✓ Two-channel input preserves padding signal
   → Model can learn to focus on valid regions

Legend: 🔥 = Critical improvement, ⭐ = Significant, ✓ = Helpful
""")
    
    print("="*70)

if __name__ == "__main__":
    analyze_model_architecture()
