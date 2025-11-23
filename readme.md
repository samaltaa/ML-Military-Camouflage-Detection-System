# 🎯 Military Camouflage Detection System

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-Prototype-yellow?style=for-the-badge)

> **⚠️ PROTOTYPE STATUS**: This is an early-stage proof-of-concept. Model accuracy and dataset quality are actively being improved. Not intended for production use.

## 📋 Overview

An AI-powered computer vision system for detecting camouflaged military personnel in natural environments (forests, jungles). Built with TensorFlow and deployed via FastAPI.

**Use Case**: Automated reconnaissance and threat detection in dense terrain using machine learning.

---

## 📊 Current Performance

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 75-85% |
| **Training Accuracy** | ~80% |
| **Dataset Size** | 905 images |
| **Classes** | 2 (camouflage, no-camouflage) |
| **Model Type** | Transfer Learning (MobileNetV2) |
| **Input Size** | 150x150 RGB |
| **Inference Time** | ~50-100ms per image |

### Class Distribution
- **Camouflage**: 460 images (50.8%)
- **No-Camouflage**: 445 images (49.2%)

---

## 🛠️ Technical Architecture

### Model Details

**Base Architecture**: MobileNetV2 (ImageNet pre-trained)
- **Why MobileNetV2?** Lightweight, fast inference, excellent for transfer learning on small datasets
- **Transfer Learning Strategy**: Frozen base model + custom classification head
- **Input Processing**: 150x150 RGB images, normalized to [0, 1]
-**Notice**: prior to integrating image net, the small nature of the dataset was causing the weights to oscillate, the transfer learning significantly improved learing.

**Model Structure**:
```
MobileNetV2 (frozen) → Dropout(0.3) → Dense(64, relu) → Dropout(0.3) → Dense(2, softmax)
```

### Training Configuration

```python
Optimizer: Adam
Learning Rate: 1e-3 (initial), with ReduceLROnPlateau
Batch Size: 16
Epochs: 50 (with early stopping)
Loss Function: Sparse Categorical Crossentropy
```

### Data Augmentation
```python
- Rotation: ±15°
- Width/Height Shift: 10%
- Zoom: 10%
- Horizontal Flip: True
- Fill Mode: Nearest
```

---

## 🚀 Features

### 1. **Prediction API** (`/predict`)
Returns JSON classification results with confidence scores.

**Response**:
```json
{
  "predicted_class": "camouflage",
  "confidence": 0.87,
  "all_probabilities": {
    "camouflage": 0.87,
    "no-camouflage": 0.13
  }
}
```

### 2. **Visual Detection API** (`/detect`)
Returns annotated image with military-style targeting overlay.

**Features**:
- Green reticle circles
- Crosshair targeting
- Multilingual labels (English, Spanish, Chinese)
- Automatic centering

---

## 📸 Sample Outputs

### Detection Visualization

![Target Detection Example 1](predictions/detection4.png)
![Target Detection Example 2](predictions/detection1.png)
*Military-style targeting overlay with trilingual labels*

### API Response
![Prediction Result](predictions/prediction7.png)
*Raw prediction with confidence scores*

---

## 🔧 Installation

### Prerequisites
```bash
Python 3.8+
CUDA (optional, for GPU acceleration)
```

### Setup
```bash
# Clone repository
git clone <https://github.com/samaltaa/ML-Military-Camouflage-Detection-System.git>
cd ML-Military-Camouflage-Detection-System

# Install dependencies
pip install tensorflow opencv-python fastapi uvicorn pillow scikit-learn kagglehub

# Download trained model
# Place best_model.keras in root directory
```

---

## 💻 Usage

### Start API Server
```bash
python api.py
# Server runs on http://localhost:8000
```

### API Endpoints

**1. Get Prediction (JSON)**
```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@image.jpg"
```

**2. Get Visual Detection (Image)**
```bash
curl -X POST "http://localhost:8000/detect" \
  -F "file=@image.jpg" \
  --output result.jpg
```

## 📈 Improvement Roadmap

### Phase 1: Hyperparameter Optimization (In Progress)
**Timeline**: 1-2 weeks
- [x] Initial transfer learning implementation
- [x] Learning rate tuning (testing 3e-4, 1e-4, 5e-4)
- [x] Aggressive data augmentation (rotation ±30°, brightness variation)
- [x] Fine-tuning last 30 layers of base model
- [ ] Test EfficientNetB0/B2 architectures

**Expected Gain**: +8-12% accuracy

### Phase 2: Dataset Expansion (Next 1-2 months)
**Current**: 905 images  
**Target**: 3,000-5,000 images

**Improvements**:
- Expand search queries (10+ variations per class)
- Multiple environments (desert, snow, urban, jungle)
- Various lighting conditions (dawn, dusk, night vision)
- Different camouflage patterns (woodland, digital, multicam)
- Higher resolution images (min 300x300)
- Manual quality verification

**Expected Gain**: +10-15% accuracy

### Phase 3: Advanced Techniques (Future)
- Ensemble modeling (3-5 models)
- Test-time augmentation
- Attention mechanisms
- Object detection (YOLO/Faster R-CNN) for localization
- Multi-scale detection

---

## 🧪 Training Process

### Data Pipeline
```
Web Scraping → Quality Filtering → Manual Cleaning → Augmentation → Training
```

1. **Scraping**: Google Images with size filters (>100x100)
2. **Filtering**: Watermark removal, dimension checks, domain blocking
3. **Manual Cleaning**: Verified all 905 images for quality and correctness
4. **Augmentation**: Real-time during training
5. **Validation**: Stratified 70/15/15 train/val/test split

### Training Details
- **Training Time**: ~15-30 minutes per experiment
- **Convergence**: 20-30 epochs typical
- **Early Stopping**: Patience of 20 epochs on val_loss

---

## 📊 Dataset Characteristics

### Quality Metrics
- ✅ No corrupted images
- ✅ Balanced classes (1.03:1 ratio)
- ✅ Pixel values: [0-255] range
- ✅ Manual verification completed
- ⚠️ Small size (905 images)
- ⚠️ Limited environmental diversity

### Size Distribution
- **Smallest**: 102x46 pixels
- **Largest**: 384x319 pixels  
- **Average**: 267x189 pixels
- **Training Size**: 150x150 (resized)

---

## ⚠️ Known Limitations

### Model Limitations
1. **Small dataset**: 905 images limits generalization
2. **Binary classification only**: No multi-class support yet
3. **Center-biased detection**: Assumes target in image center
4. **Limited environments**: Primarily forest/jungle scenes
5. **No real-time video**: Single image processing only

### Technical Limitations
1. **Domain gap**: Trained on web images, may fail on real field data
2. **Lighting sensitivity**: Performance degrades in low light
3. **Scale dependency**: Works best for medium-range subjects
4. **No localization**: Classification only, no bounding boxes

---

## 🎯 For Employers

### Skills Demonstrated
- ✅ Deep Learning (TensorFlow/Keras)
- ✅ Transfer Learning & Fine-tuning
- ✅ Computer Vision (OpenCV, PIL)
- ✅ API Development (FastAPI)
- ✅ Data Pipeline Engineering
- ✅ Model Evaluation & Optimization
- ✅ Web Scraping & Data Cleaning
- ✅ Hyperparameter Tuning

### Production Considerations
This prototype demonstrates:
- Clean API design with error handling
- Efficient inference pipeline
- Modular, maintainable code
- Understanding of ML limitations
- Iterative improvement mindset

**For production deployment**, would implement:
- Model versioning & A/B testing
- Monitoring & logging (MLflow, Weights & Biases)
- Containerization (Docker)
- Load balancing & auto-scaling
- Security hardening
- Extensive validation suite

---

## 🔬 For ML Enthusiasts

### Experiment Tracking
All experiments logged with:
- Hyperparameters
- Training/validation curves
- Confusion matrices
- Sample predictions

### Reproducibility
```python
# Fixed seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)
```


## 📝 Future Work

### Short-term (1-3 months)
- [ ] Expand dataset to 3,000+ images
- [ ] Implement object detection for localization
- [ ] Add confidence thresholding
- [ ] Multi-environment training
- [ ] Model quantization for edge deployment

### Long-term (3-6 months)
- [ ] Real-time video processing
- [ ] Multi-class classification (camouflage types)
- [ ] Temporal tracking across frames
- [ ] Mobile deployment (TFLite)

---

## 🤝 Contributing

This is a personal project, but suggestions welcome! Areas of interest:
- Dataset expansion strategies
- Novel augmentation techniques
- Architecture improvements
- Production deployment best practices

---

## 📄 License

MIT

---

## 🙏 Acknowledgments

- **Dataset**: Self-curated from public sources
- **Base Model**: MobileNetV2 (ImageNet pre-trained)
- **Tools**: TensorFlow, FastAPI, OpenCV, Pillow

---
---

**Last Updated**: November 2025  
**Status**: 🟡 Active Development (Prototype Stage)