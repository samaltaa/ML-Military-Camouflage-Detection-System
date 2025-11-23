import numpy as np
import cv2
import os
from pathlib import Path
import matplotlib.pyplot as plt
from collections import Counter

def validate_dataset(data_dir):
    """
    Comprehensive validation of image dataset
    Returns True if data is valid, False otherwise
    """
    print("="*60)
    print("DATASET VALIDATION SCRIPT")
    print("="*60)
    
    # Check if directory exists
    if not os.path.exists(data_dir):
        print(f"❌ ERROR: Directory does not exist: {data_dir}")
        return False
    
    print(f"\n✓ Directory found: {data_dir}")
    
    # Get class directories
    class_dirs = sorted([d for d in Path(data_dir).iterdir() if d.is_dir()])
    
    if len(class_dirs) == 0:
        print("❌ ERROR: No class directories found!")
        return False
    
    print(f"\n✓ Found {len(class_dirs)} classes:")
    for i, d in enumerate(class_dirs):
        print(f"  [{i}] {d.name}")
    
    # Validate each class
    all_images = []
    all_labels = []
    all_sizes = []
    all_aspect_ratios = []
    corrupted_count = 0
    
    print("\n" + "="*60)
    print("CHECKING EACH CLASS...")
    print("="*60)
    
    for class_idx, class_dir in enumerate(class_dirs):
        class_name = class_dir.name
        
        # Get all images
        exts = ("*.png", "*.jpg", "*.jpeg")
        image_files = []
        for ext in exts:
            image_files.extend(list(class_dir.glob(ext)))
        
        print(f"\nClass: {class_name}")
        print(f"  Images found: {len(image_files)}")
        
        if len(image_files) == 0:
            print(f"  ⚠️  WARNING: No images in class '{class_name}'")
            continue
        
        # Check each image
        valid_images = 0
        sizes = []
        
        for img_path in image_files:
            try:
                # Try to load image
                img = cv2.imread(str(img_path))
                
                if img is None:
                    print(f"  ❌ Corrupted: {img_path.name}")
                    corrupted_count += 1
                    continue
                
                h, w = img.shape[:2]
                sizes.append((w, h))
                all_sizes.append((w, h))
                all_aspect_ratios.append(w/h if h > 0 else 0)
                
                all_images.append(str(img_path))
                all_labels.append(class_idx)
                valid_images += 1
                
            except Exception as e:
                print(f"  ❌ Error loading {img_path.name}: {e}")
                corrupted_count += 1
        
        # Stats for this class
        if sizes:
            widths = [s[0] for s in sizes]
            heights = [s[1] for s in sizes]
            
            print(f"  Valid images: {valid_images}")
            print(f"  Width range: {min(widths)} - {max(widths)} px")
            print(f"  Height range: {min(heights)} - {max(heights)} px")
            print(f"  Average size: {int(np.mean(widths))}x{int(np.mean(heights))} px")
            
            # Check for tiny images
            tiny_images = sum(1 for w, h in sizes if w < 100 or h < 100)
            if tiny_images > 0:
                print(f"  ⚠️  {tiny_images} images smaller than 100x100")
    
    # Overall statistics
    print("\n" + "="*60)
    print("OVERALL STATISTICS")
    print("="*60)
    
    total_images = len(all_images)
    print(f"\nTotal valid images: {total_images}")
    print(f"Total corrupted: {corrupted_count}")
    
    if total_images == 0:
        print("❌ ERROR: No valid images found!")
        return False
    
    # Label distribution
    print("\nLabel Distribution:")
    label_counts = Counter(all_labels)
    for class_idx, count in sorted(label_counts.items()):
        class_name = class_dirs[class_idx].name
        percentage = (count / total_images) * 100
        print(f"  Class {class_idx} ({class_name}): {count} images ({percentage:.1f}%)")
    
    # Check balance
    max_count = max(label_counts.values())
    min_count = min(label_counts.values())
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    if imbalance_ratio > 1.5:
        print(f"  ⚠️  WARNING: Class imbalance ratio is {imbalance_ratio:.2f}:1")
    else:
        print(f"  ✓ Classes are balanced (ratio {imbalance_ratio:.2f}:1)")
    
    # Size statistics
    print("\nImage Size Statistics:")
    widths = [s[0] for s in all_sizes]
    heights = [s[1] for s in all_sizes]
    
    print(f"  Smallest image: {min(widths)}x{min(heights)}")
    print(f"  Largest image: {max(widths)}x{max(heights)}")
    print(f"  Average size: {int(np.mean(widths))}x{int(np.mean(heights))}")
    print(f"  Median size: {int(np.median(widths))}x{int(np.median(heights))}")
    
    # Aspect ratio check
    print("\nAspect Ratio Statistics:")
    print(f"  Min aspect ratio: {min(all_aspect_ratios):.2f}")
    print(f"  Max aspect ratio: {max(all_aspect_ratios):.2f}")
    print(f"  Mean aspect ratio: {np.mean(all_aspect_ratios):.2f}")
    
    extreme_aspect = sum(1 for ar in all_aspect_ratios if ar > 3.0 or ar < 0.33)
    if extreme_aspect > 0:
        print(f"  ⚠️  {extreme_aspect} images have extreme aspect ratios (>3:1 or <1:3)")
    
    # Load and check actual pixel values
    print("\n" + "="*60)
    print("PIXEL VALUE VALIDATION")
    print("="*60)
    
    print("\nChecking pixel values on sample images...")
    sample_size = min(50, total_images)
    sample_indices = np.random.choice(total_images, sample_size, replace=False)
    
    pixel_mins = []
    pixel_maxs = []
    pixel_means = []
    
    for idx in sample_indices:
        img = cv2.imread(all_images[idx])
        if img is not None:
            pixel_mins.append(img.min())
            pixel_maxs.append(img.max())
            pixel_means.append(img.mean())
    
    print(f"  Pixel value range: {min(pixel_mins)} - {max(pixel_maxs)}")
    print(f"  Average pixel value: {np.mean(pixel_means):.1f}")
    
    if max(pixel_maxs) <= 1.0:
        print("  ⚠️  WARNING: Images appear to be normalized (max=1.0)")
        print("     Make sure you're not double-normalizing!")
    elif min(pixel_mins) >= 0 and max(pixel_maxs) <= 255:
        print("  ✓ Pixel values in normal range [0-255]")
    else:
        print("  ⚠️  WARNING: Unusual pixel value range!")
    
    # Final verdict
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    issues = []
    
    if corrupted_count > 0:
        issues.append(f"{corrupted_count} corrupted images")
    
    if total_images < 500:
        issues.append(f"Only {total_images} images (recommended: 1000+)")
    
    if imbalance_ratio > 2.0:
        issues.append(f"Severe class imbalance ({imbalance_ratio:.1f}:1)")
    
    if min(widths) < 100 or min(heights) < 100:
        issues.append("Some images smaller than 100x100")
    
    if issues:
        print("\n⚠️  ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nDataset is USABLE but has issues.")
        return True
    else:
        print("\n✓ DATASET LOOKS GOOD!")
        print("  No major issues detected.")
        return True


def visualize_samples(data_dir, num_samples=9):
    """
    Show sample images from each class
    """
    print("\n" + "="*60)
    print("VISUALIZING SAMPLE IMAGES")
    print("="*60)
    
    class_dirs = sorted([d for d in Path(data_dir).iterdir() if d.is_dir()])
    
    for class_dir in class_dirs:
        class_name = class_dir.name
        
        # Get images
        exts = ("*.png", "*.jpg", "*.jpeg")
        image_files = []
        for ext in exts:
            image_files.extend(list(class_dir.glob(ext)))
        
        if len(image_files) == 0:
            continue
        
        # Sample random images
        num_to_show = min(num_samples, len(image_files))
        samples = np.random.choice(image_files, num_to_show, replace=False)
        
        # Create plot
        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        fig.suptitle(f'Class: {class_name}', fontsize=16)
        
        for idx, (ax, img_path) in enumerate(zip(axes.flat, samples)):
            img = cv2.imread(str(img_path))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                ax.set_title(f'{img.shape[1]}x{img.shape[0]}', fontsize=8)
                ax.axis('off')
            else:
                ax.text(0.5, 0.5, 'Error', ha='center', va='center')
                ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(f'samples_{class_name}.png', dpi=100, bbox_inches='tight')
        print(f"✓ Saved visualization: samples_{class_name}.png")
        plt.close()


if __name__ == "__main__":
    # CHANGE THIS TO YOUR DATASET PATH
    data_dir = r"C:\Users\Grace\.cache\kagglehub\datasets\doloressamantha\camouflaged-soldier-dataset\versions\1\ssoldier dataset"
    
    # Or use command line argument
    import sys
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    
    print(f"Validating dataset at: {data_dir}\n")
    
    # Run validation
    is_valid = validate_dataset(data_dir)
    
    # Visualize samples
    try:
        visualize_samples(data_dir)
        print("\n✓ Sample images saved to current directory")
    except Exception as e:
        print(f"\n⚠️  Could not create visualizations: {e}")
    
    print("\n" + "="*60)
    if is_valid:
        print("✓ VALIDATION COMPLETE - Dataset is ready to use")
    else:
        print("❌ VALIDATION FAILED - Fix issues before training")
    print("="*60)