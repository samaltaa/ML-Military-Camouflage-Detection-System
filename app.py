from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import FileResponse
import tensorflow as tf
import numpy as np
import cv2
import os
import io 

app = FastAPI()
os.makedirs("predictions", exist_ok=True)

model = tf.keras.models.load_model('trained model here')

class_names = []

@app.post("/predict")
async def upload(file: UploadFile = File(...)):

    try:
        file_path = f"temp_{file.filename}"

        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        img = cv2.imread(file_path, cv2.IMREAD_COLOR)
        img_resized = cv2.resize(img, (128, 128))
        img_norm = img_resized.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_norm, axis=0)

        predictions = model.predict(img_batch, verbose=0)
        class_idx = int(tf.argmax(predictions[0]).numpy())
        predicted_class = class_names[class_idx]
        confidence = float(predictions[0][class_idx])

        os.remove(file_path)

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "all_probabilities": {
                name: float(prob)
                for name, prob in zip(class_names, predictions[0])
            }
        }
    except Exception as e:
        # Clean up file if it exists
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f'Something went wrong: {str(e)}')

    