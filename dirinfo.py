import os
from pathlib import Path
import numpy as np
from PIL import Image

def load_data(data_dir, img_size=(100, 100)):
    """
    Load images from the dataset directory.
    Expects structure: data_dir/class_name/*.png
    """
    data_dir = Path(data_dir)
    
    # Handle the actual Kaggle dataset structure
    if not data_dir.exists():
        # Try to find the actual data directory
        parent = data_dir.parent
        if parent.exists():
            contents = list(parent.iterdir())
            print(f"Parent directory exists. Contents: {[c.name for c in contents]}")
            if contents:
                data_dir = contents[0]  # Use first subdirectory
                print(f"Using directory: {data_dir}")
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    print(f"Loading data from: {data_dir}")
    
    # Get class directories (camouflage, non-camouflage, etc.)
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    
    if not class_dirs:
        print(f"No class directories found in {data_dir}")
        print(f"Directory contents: {list(data_dir.iterdir())}")
        raise ValueError("No class directories found")
    
    print(f"Found classes: {[d.name for d in class_dirs]}")
    
    images = []
    labels = []
    class_mapping = {class_dir.name: idx for idx, class_dir in enumerate(class_dirs)}
    
    for class_dir in class_dirs:
        class_name = class_dir.name
        class_label = class_mapping[class_name]
        
        # Get all image files
        image_files = list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg'))
        
        print(f"Loading {len(image_files)} images from class '{class_name}'...")
        
        for img_path in image_files:
            try:
                # Load and resize image
                img = Image.open(img_path).convert('RGB')
                img = img.resize(img_size)
                img_array = np.array(img) / 255.0  # Normalize to [0, 1]
                
                images.append(img_array)
                labels.append(class_label)
                
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                continue
    
    print(f"Loaded {len(images)} images total")
    print(f"Class mapping: {class_mapping}")
    
    return np.array(images), np.array(labels), class_mapping


# Fixed main.py section
def main():
    import kagglehub
    
    # Download dataset
    print("Downloading dataset...")
    dataset_dir = kagglehub.dataset_download("doloressamantha/camouflaged-soldier-dataset")
    print(f"Dataset downloaded to: {dataset_dir}")
    
    # Check what's actually in the directory
    contents = os.listdir(dataset_dir)
    print(f"Contents: {contents}")
    
    # FIX: Don't assume 'train/train' structure
    # The actual structure is likely: dataset_dir/ssoldier dataset/camouflage, non-camouflage
    
    # Find the actual data directory
    if 'ssoldier dataset' in contents:
        actual_data_dir = os.path.join(dataset_dir, 'ssoldier dataset')
    elif 'train' in contents:
        actual_data_dir = os.path.join(dataset_dir, 'train')
    else:
        # Use the first directory found
        actual_data_dir = os.path.join(dataset_dir, contents[0])
    
    print(f"Using data directory: {actual_data_dir}")
    print(f"Contents: {os.listdir(actual_data_dir)}")
    
    # Load data
    print("Loading data...")
    images, labels, class_mapping = load_data(actual_data_dir, img_size=(100, 100))
    
    print(f"Dataset loaded: {len(images)} images")
    print(f"Classes: {class_mapping}")
    
    # Continue with your model training...


if __name__ == "__main__":
    main()