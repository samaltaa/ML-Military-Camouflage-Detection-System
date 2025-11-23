import tensorflow as tf 
import numpy as np
from pathlib import Path
import cv2
import os 
import kagglehub
from sklearn.model_selection import train_test_split

def load_data(data_dir, img_size=(150, 150)):  
    images = []
    labels = []

    class_dirs = sorted([data for data in Path(data_dir).iterdir() if data.is_dir()])
    class_to_idx = {data.name: idx for idx, data in enumerate(class_dirs)}

    exts = ("*.png", "*.jpg", "*.jpeg")

    for class_dir in class_dirs:
        class_idx = class_to_idx[class_dir.name]

        for ext in exts:
            for img_path in class_dir.glob(ext):
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                img = cv2.resize(img, img_size)
                images.append(img)
                labels.append(class_idx)

    return np.array(images), np.array(labels), class_to_idx

def preprocess_data(images):
    images = images.astype(np.float32) / 255.0
    return images

def create_simple_model(input_shape, num_classes):
    
    model = tf.keras.Sequential([
        # First conv block
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.2),
        
        # Second conv block
        tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.3),
        
        # Third conv block
        tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.3),
        
        # Dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def create_transfer_model(input_shape, num_classes):
    
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling='avg'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    return model, base_model

def setup_training(model, initial_lr=3e-4): 
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=initial_lr
    )

    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model 

def train_model(model, train_data, val_data, epochs=100):
    x_train, y_train = train_data
    x_val, y_val = val_data

    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',  
        factor=0.5,
        patience=7,
        min_lr=1e-7,
        verbose=1
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',  
            patience=20,
            restore_best_weights=True,
            verbose=1,
            mode='min'
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'best_model.keras',
            save_best_only=True,
            monitor='val_loss',
            verbose=1,
            mode='min'
        ), 
        lr_scheduler
    ]

    # LIGHTER augmentation to start
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    datagen.fit(x_train)

    history = model.fit(
         datagen.flow(x_train, y_train, batch_size=16, shuffle=True),  
         epochs=epochs,
         validation_data=(x_val, y_val),
         callbacks=callbacks,
         verbose=1
    )

    return history

def main():
    np.random.seed(42)
    tf.random.set_seed(42)

    data_dir = kagglehub.dataset_download("doloressamantha/camouflaged-soldier-dataset")
    actual_data_dir = os.path.join(data_dir, 'ssoldier dataset')

    print("\nLoading data at 150x150...")
    images, labels, class_mapping = load_data(actual_data_dir, img_size=(150, 150))
    print(f"Loaded {len(images)} images")
    print(f"Classes: {class_mapping}")

    # Preprocess
    images = preprocess_data(images)
    
    # Split data
    x_temp, x_test, y_temp, y_test = train_test_split(
        images, labels, test_size=0.15, random_state=42, stratify=labels
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
    )

    print(f"\nTrain: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}")

    num_classes = len(class_mapping)

    # TRY TRANSFER LEARNING FIRST
    print("\n" + "="*60)
    print("OPTION 1: TRANSFER LEARNING (RECOMMENDED)")
    print("="*60)
    
    model, base_model = create_transfer_model((150, 150, 3), num_classes)
    model.summary()
    
    model = setup_training(model, initial_lr=1e-3)
    
    print("\nTraining with transfer learning...")
    history = train_model(
        model,
        (x_train, y_train),
        (x_val, y_val),
        epochs=50
    )

    # Evaluate
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTransfer Learning Results:")
    print(f"  Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"  Best Val Accuracy: {max(history.history['val_accuracy'])*100:.2f}%")
    
    # If transfer learning didn't work, try from scratch
    if test_accuracy < 0.65:
        print("\n" + "="*60)
        print("Transfer learning didn't work well. Trying from scratch...")
        print("="*60)
        
        model2 = create_simple_model((150, 150, 3), num_classes)
        model2 = setup_training(model2, initial_lr=3e-4)
        
        history2 = train_model(
            model2,
            (x_train, y_train),
            (x_val, y_val),
            epochs=100
        )
        
        test_loss2, test_accuracy2 = model2.evaluate(x_test, y_test, verbose=0)
        print(f"\nFrom-Scratch Results:")
        print(f"  Test Accuracy: {test_accuracy2*100:.2f}%")
        
        if test_accuracy2 > test_accuracy:
            print("\n✓ From-scratch model performed better!")
            model = model2
            history = history2
            test_accuracy = test_accuracy2
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Test Accuracy: {test_accuracy*100:.2f}%")
    
    if test_accuracy < 0.6:
        print("\n❌ MODEL FAILED TO LEARN")
        print("Possible reasons:")
        print("  1. Images are too similar between classes")
        print("  2. Dataset has labeling errors")
        print("  3. Task is too difficult for this data")
        print("\nNext steps:")
        print("  - Manually verify labels are correct")
        print("  - Check if images actually show camouflage")
        print("  - Consider collecting more/better data")
    elif test_accuracy < 0.75:
        print("\n⚠️  MODERATE PERFORMANCE")
        print("  - Model learned something but not great")
        print("  - Consider collecting more data")
    else:
        print("\n✓ GOOD PERFORMANCE for a prototype!")

    return model, history, class_mapping

if __name__ == '__main__':
    model, history, class_mapping = main()