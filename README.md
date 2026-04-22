# 🧠 ASD Detection using YOLOv11 Classification

A deep learning web application that detects **Autism Spectrum Disorder (ASD)** from facial/MRI images using a fine-tuned **YOLOv11 classification model**, deployed via a Flask web interface.

---

## 🎯 Results

| Epoch | Train Loss | Top-1 Accuracy | Val Loss |
|-------|-----------|----------------|----------|
| 1     | 0.4889    | 91.20%         | 0.2323   |
| 5     | 0.1386    | 99.37%         | 0.0361   |
| 10    | 0.0348    | 99.58%         | 0.0258   |
| **20**| **0.0054**| **99.89%**     | **0.0157**|

> ✅ Best Top-1 Accuracy: **99.89%** 

---

## 🏗️ Model Architecture

- **Base Model:** YOLOv11n-cls (nano classification variant)
- **Task:** Multi-class image classification
- **Classes:** `AUTISTIC`, `NORMAL`, `NO_MRI`, `NO_SCAN`
- **Input Size:** 640×640
- **Training:** 20 epochs, batch size 16, pretrained weights fine-tuned
- **Optimizer:** Auto (AdamW), LR: 0.01 → 0.01 cosine
- **Augmentation:** RandAugment, horizontal flip, HSV jitter, erasing

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/asd-detection-yolov11.git
cd asd-detection-yolov11
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Flask app
```bash
python app.py
```

### 4. Open in browser
```
http://127.0.0.1:5000
```

> Upload a MRI image and get an instant ASD prediction with confidence score.

---

## 📂 Project Structure

```
asd-detection-yolov11/
│
├── app.py                        # Flask web application
├── new.pt                        # Trained YOLOv11 model weights
├── requirements.txt
│
├── static/
│   ├── ACC.png                   # Training accuracy curve
│   ├── CONF.png                  # Confusion matrix
│   ├── css/                      # Stylesheets
│   ├── js/                       # Scripts
│   └── test/                     # Sample test images
│
├── performance_v11_new/
│   ├── results.csv               # Training metrics per epoch
│   ├── args.yaml                 # Training config
│   ├── ACC.png                   # Accuracy plot
│   ├── CONF.png                  # Confidence plot
│   ├── confusion_matrix_normalized.png
│   └── weights/
│       ├── best.pt               # Best checkpoint
│       └── last.pt               # Final checkpoint
│
└── templates/
    ├── index.html                # Main prediction page
    └── graph.html                # Performance graphs page
```

---

## 🖥️ Web Application

The Flask app provides:
- 📤 **Image upload** interface for ASD prediction
- 📊 **Confidence score** displayed for each prediction
- 📈 **Performance graphs** page showing training metrics

**Prediction Classes:**
| Label | Meaning |
|-------|---------|
| `AUTISTIC` | ASD detected |
| `NORMAL` | No ASD detected |
| `NO_MRI` | No MRI image detected |
| `NO_SCAN` | Not a valid scan |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| YOLOv11 (Ultralytics) | Classification model |
| TensorFlow / Keras | Image preprocessing |
| Flask | Web framework |
| OpenCV | Image handling |
| PyTorch | Model inference |
| HTML/CSS/JS | Frontend UI |

---

## 📊 Training Visualizations

<p float="left">
  <img src="static/ACC.png" width="45%" alt="Accuracy Curve"/>
  <img src="static/CONF.png" width="45%" alt="Confusion Matrix"/>
</p>

---

## 📋 Requirements

See `requirements.txt`. Key dependencies:
```
flask
ultralytics
tensorflow
opencv-python
torch
numpy
```

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics)
- Dataset: MRI image dataset for ASD classification
