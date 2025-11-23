import tensorflow as tf
import numpy as np
from pathlib import Path
import kagglehub

# Load model
model = tf.keras.models.load_model('best_gestures_model.keras')
num_classes_in_model = model.output_shape[-1]

# Get dataset classes
data_dir = kagglehub.dataset_download("aryarishabh/hand-gesture-recognition-dataset")
train_dir = Path(data_dir) / "train"

# Get the classes from INSIDE the train folder
classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

print(f"MODEL OUTPUT: {num_classes_in_model} classes")
print(f"DATASET HAS: {len(classes)} classes")
print(f"\nCLASSES:")
for i, cls in enumerate(classes):
    print(f"  {i}: {cls}")