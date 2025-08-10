# Fish Species Classification Project

## 🎯 Project Overview
This project implements a comprehensive fish species classification system using deep learning techniques. The system compares multiple CNN architectures including custom CNN and pre-trained models (VGG16, ResNet50, MobileNet, InceptionV3, EfficientNetB0).

## 📊 Best Model Performance
- **Best Model**: CNN_Scratch
- **Test Accuracy**: 0.7929
- **Test Loss**: 0.5489

## 🚀 Quick Start

### 1. Setup Environment
```bash
pip install -r requirements.txt
```

### 2. Data Structure
Ensure your data folder has this structure:
```
data/
├── train/
│   ├── fish_class_1/
│   ├── fish_class_2/
│   └── ...
├── val/
│   ├── fish_class_1/
│   ├── fish_class_2/
│   └── ...
└── test/
    ├── fish_class_1/
    ├── fish_class_2/
    └── ...
```

### 3. Training
Open and run all cells in the Jupyter notebook sequentially.

### 4. Deployment
```bash
streamlit run fish_classifier_app.py
```

## 📁 Project Structure
```
├── fish_classification_notebook.ipynb  # Main training notebook
├── fish_classifier_app.py             # Streamlit deployment app
├── requirements.txt                    # Dependencies
├── saved_models/                       # Trained models
├── results/                           # Training results
├── plots/                             # Generated visualizations
└── data/                              # Dataset
```

## 🔬 Model Architectures Tested
1. **Custom CNN** - Built from scratch
2. **VGG16** - Pre-trained + fine-tuned
3. **ResNet50** - Pre-trained + fine-tuned
4. **MobileNet** - Pre-trained + fine-tuned
5. **InceptionV3** - Pre-trained + fine-tuned
6. **EfficientNetB0** - Pre-trained + fine-tuned

## 📈 Features
- **Data Augmentation**: Rotation, zoom, flip, brightness adjustment
- **Transfer Learning**: Pre-trained models with fine-tuning
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-score
- **Visualization**: Training plots, confusion matrices, sample predictions
- **Web Interface**: User-friendly Streamlit app for predictions

## 🛠️ Technical Details
- **Framework**: TensorFlow/Keras
- **Image Size**: 224x224 pixels
- **Data Augmentation**: Yes
- **Fine-tuning**: Yes (for pre-trained models)
- **Callbacks**: Early stopping, learning rate reduction, model checkpointing

## 📱 Web Application Features
- Upload fish images for classification
- Real-time predictions with confidence scores
- Top-5 prediction visualization
- Model performance metrics display

## 🎨 Visualizations Generated
- Dataset exploration plots
- Training history (accuracy/loss curves)
- Confusion matrices for all models
- Model comparison charts
- Sample prediction visualizations

## 📝 Results
All training results, model comparisons, and visualizations are automatically saved in the respective folders for analysis and documentation.
