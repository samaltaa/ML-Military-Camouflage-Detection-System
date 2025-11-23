import tensorflow as tf 
import numpy as np
from pathlib import Path
import cv2
import os 
import kagglehub

model_name = "best_soldier_detection_model.keras" 

def load_data(data_dir, img_size=(100, 100)):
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

def create_data_splits(images, labels, train_ratio=0.7, val_ratio=0.15):
    n_samples = len(images)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    indices = np.random.permutation(n_samples)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return (images[train_idx], labels[train_idx],
            images[val_idx], labels[val_idx],
            images[test_idx], labels[test_idx])

def create_model(input_shape, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    return model

def setup_training(model, initial_lr=1e-4):

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=initial_lr,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-7

    )

    model.compile(
        optimizer=optimizer,
        loss = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=False
        ),
        metrics=['accuracy']
    )

    return model 

def train_model(model, train_data, val_data, epochs=100):
    x_train, y_train = train_data
    x_val, y_val = val_data

    lr_scheduler = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_accuracy',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_name,
            save_best_only=True,
            monitor='val_accuracy',
            verbose=1
        ), lr_scheduler
    ]

    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=20, #was 5 but its 20 now due to limited nature of dataset
        width_shift_range=0.2, #was 0.05
        height_shift_range=0.2, #was 0.05
        shear_range=0.15, #was 0.05
        zoom_range=0.05,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )

    datagen.fit(x_train)

    history = model.fit(
         datagen.flow(x_train, y_train, batch_size=32, shuffle=True),
         epochs=epochs,
         validation_data=(x_val, y_val),
         callbacks=callbacks,
         verbose=1
    )

    return history

def predict_class(model, img, class_names, img_size=(100, 100)):

    img_resized = cv2.resize(img, img_size)
    img_norm = img_resized.astype(np.float32) / 255.0
    logits = model.predict(np.expand_dims(img_norm, 0), verbose=0)
    class_idx = tf.argmax(logits[0]).numpy()

    return class_names[class_idx]

def decision(data_name):
    if data_name == 'camouflage':
        print("Cammo")
    else: 
        print('non-cammo')

def main():

    np.random.seed(42)
    tf.random.set_seed(42)

    data_dir = kagglehub.dataset_download("doloressamantha/camouflaged-soldier-dataset")

    print(f"Dataset downloaded to: {data_dir}")
    print(f"Contents: {os.listdir(data_dir)}")

    print("Loading data...")
    train_dir = os.path.join(data_dir, 'ssoldier dataset')
    print(f"Train dir: {train_dir}")
    print(f"Train dir exists: {os.path.exists(train_dir)}")
    if os.path.exists(train_dir):
        print(f"Train dir contents: {os.listdir(train_dir)}")
    
    images, labels, class_mapping = load_data(train_dir, img_size=(100, 100))
    print(f"Loaded {len(images)} images with {len(class_mapping)} classes")
    print(f"Classes: {list(class_mapping.keys())}")

    images = preprocess_data(images)

    x_train, y_train, x_val, y_val, x_test, y_test = create_data_splits(images, labels)
    print(f"Train: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}")

    num_classes = len(class_mapping)

    print("Creating model...")
    model = create_model((100, 100, 3), num_classes)
    model.summary()

    model = setup_training(model, initial_lr=1e-3)

    print("Training model...")
    history = train_model(
        model,
        (x_train, y_train),
        (x_val, y_val),
        epochs=100
    )

    #evaluate
    print("\n Evaluation on test set...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    #example inference
    sample_img = x_test[0]
    predicted_class = predict_class(model, sample_img, list(class_mapping.keys()))
    print(f"\n Sample prediction: {predicted_class}")
    decision(predicted_class)

    return model, history, class_mapping

if __name__ == '__main__':
    main()