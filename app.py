from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.responses import FileResponse
import tensorflow as tf
import numpy as np
import cv2
import os
import io 
from PIL import Image, ImageDraw, ImageFont 


app = FastAPI()
os.makedirs("predictions", exist_ok=True)

model = tf.keras.models.load_model('best_model.keras')

class_names = ['camouflage', 'no-camouflage']

@app.post("/predict")
async def upload(file: UploadFile = File(...)):

    try:
        file_path = f"temp_{file.filename}"

        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        img = cv2.imread(file_path, cv2.IMREAD_COLOR)
        img_resized = cv2.resize(img, (150, 150))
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

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    file_path = None
    output_path = None
    
    try:
        file_path = f"temp_{file.filename}"
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        img = cv2.imread(file_path, cv2.IMREAD_COLOR)
        original = img.copy()
        
        img_resized = cv2.resize(img, (150, 150))
        img_norm = img_resized.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_norm, axis=0)

        predictions = model.predict(img_batch, verbose=0)
        class_idx = int(tf.argmax(predictions[0]).numpy())
        predicted_class = class_names[class_idx]
        confidence = float(predictions[0][class_idx])

        # Only draw if camouflage detected
        if predicted_class == 'camouflage':
            from PIL import Image, ImageDraw, ImageFont
            
            h, w = original.shape[:2]
            center_x, center_y = w // 2, h // 2
            radius = min(w, h) // 3
            
            # Green color for military aesthetic
            color = (0, 255, 0)  # BGR for OpenCV
            
            # Draw target circles
            cv2.circle(original, (center_x, center_y), radius, color, 3)
            cv2.circle(original, (center_x, center_y), radius + 20, color, 2)
            cv2.circle(original, (center_x, center_y), 5, color, -1)
            
            # Draw crosshair
            cv2.line(original, (center_x - 30, center_y), (center_x - 10, center_y), color, 2)
            cv2.line(original, (center_x + 10, center_y), (center_x + 30, center_y), color, 2)
            cv2.line(original, (center_x, center_y - 30), (center_x, center_y - 10), color, 2)
            cv2.line(original, (center_x, center_y + 10), (center_x, center_y + 30), color, 2)
            
            # Convert to PIL for better text rendering (supports Unicode)
            pil_img = Image.fromarray(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            
            # Try to use a font that supports Chinese, fallback to default
            try:
                font = ImageFont.truetype("arial.ttf", 24)
            except:
                font = ImageFont.load_default()
            
            color_rgb = (0, 255, 0)  # RGB for PIL
            
            # Position text around circle
            # Top - English
            draw.text((center_x - 80, center_y - radius - 40), "TARGET DETECTED", 
                     fill=color_rgb, font=font)
            
            # Left - Spanish
            draw.text((center_x - radius - 180, center_y - 15), "OBJETIVO DETECTADO", 
                     fill=color_rgb, font=font)
            
            # Right - Chinese
            draw.text((center_x + radius + 20, center_y - 15), "目标检测", 
                     fill=color_rgb, font=font)
            
            # Convert back to OpenCV
            original = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        output_path = f"predictions/detected_{file.filename}"
        cv2.imwrite(output_path, original)
        
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        
        return FileResponse(output_path, media_type="image/jpeg")
        
    except Exception as e:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        if output_path and os.path.exists(output_path):
            os.remove(output_path)
        raise HTTPException(status_code=500, detail=f'Detection failed: {str(e)}')
