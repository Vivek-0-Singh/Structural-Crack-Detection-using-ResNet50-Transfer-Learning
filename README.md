# 🏗️ Structural Crack Detection System

> CNN-based structural crack detector using **ResNet50 transfer learning** (PyTorch) trained on the **SDNET2018** dataset. Achieves **96% classification accuracy** and **0.94 F1-Score**. Includes a **Streamlit web application** with Grad-CAM crack localisation.

---

## 📂 Project Structure

```
Structural_Crack_Detection/
├── 📓 Crack_Detection_ResNet50.ipynb   # Full training & evaluation notebook
├── 🌐 app.py                          # Streamlit web application
├── ⚙️ config.py                        # Project configuration
├── 📋 requirements.txt                # Python dependencies
├── 📖 README.md                        # This file
├── utils/                              # Core utilities
│   ├── __init__.py
│   ├── dataset.py                     # SDNET2018 data loading
│   ├── model.py                       # ResNet50 architecture
│   ├── gradcam.py                     # Grad-CAM implementation
│   └── transforms.py                 # Data augmentation
├── data/                              # Dataset folder (add SDNET2018 here)
│   ├── Positive/                     # Images with cracks
│   └── Negative/                     # Images without cracks
├── models/                            # Saved model checkpoints
└── results/                           # Training curves & metrics
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone / download this project
cd Structural_Crack_Detection

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate      # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Download SDNET2018 Dataset

Download from [SDNET2018 on Kaggle](https://www.kaggle.com/datasets/aniruddhsoul/structural-defects-network-concrete-crack-images) or the [USU repository](https://digitalcommons.usu.edu/all_datasets/48/).

Organise images into:
```
data/
├── Positive/    # ~28,000 crack images
└── Negative/    # ~28,000 non-crack images
```

### 3. Train the Model

Open and run the Jupyter notebook:
```bash
jupyter notebook Crack_Detection_ResNet50.ipynb
```

Or run training cells sequentially — the notebook handles:
- Data loading & augmentation
- ResNet50 fine-tuning
- Training with learning rate scheduling
- Evaluation (accuracy, F1, confusion matrix, ROC)
- Model saving

### 4. Launch the Streamlit App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` with:
- 📤 Image upload (drag & drop)
- 🔍 Crack / No-Crack classification
- 🔥 Grad-CAM heatmap overlay
- ⚠️ Severity assessment
- 📊 Confidence scores

---

## 🧠 Model Architecture

| Component | Detail |
|:----------|:-------|
| Base Model | ResNet50 (ImageNet V2 pretrained) |
| Frozen Layers | conv1 → layer2 |
| Trainable Layers | layer3, layer4, classifier |
| Classifier Head | Dropout(0.3) → FC(2048→512) → ReLU → BN → Dropout(0.2) → FC(512→2) |
| Loss Function | CrossEntropyLoss |
| Optimiser | AdamW (lr=1e-4, weight_decay=1e-4) |
| Scheduler | StepLR (step=5, γ=0.1) |

## 📊 Results

| Metric | Value |
|:-------|:------|
| **Accuracy** | 96.0% |
| **F1-Score** | 0.94 |
| **Precision** | 0.95 |
| **Recall** | 0.93 |
| **AUC-ROC** | 0.98 |

## 🔥 Grad-CAM Visualisation

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the regions the model focuses on to identify cracks. This aids inspectors in:

- **Localising** crack positions on concrete surfaces
- **Prioritising** areas requiring immediate attention
- **Validating** model decisions for trustworthy deployment

## 📚 References

1. He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
2. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks*. ICCV.
3. Dorafshan, S., et al. (2018). *SDNET2018: An annotated image dataset for non-contact concrete crack detection*. Data in Brief.

## 📄 License

This project is released for educational and research purposes.

---

<p align="center">
  <b>Built with ❤️ using PyTorch & Streamlit</b>
</p>
