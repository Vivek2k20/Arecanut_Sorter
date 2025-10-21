# Arecanut Color Classification System

A comprehensive computer vision system for sorting arecanuts by color on Raspberry Pi 5, featuring both traditional color-based classification (V1.0) and advanced machine learning approaches (V2.0).

## 🚀 **Dual Classification Approaches**

### **Version 1.0 - Color-Based Classification**
Traditional HSV color space analysis for fast, real-time classification.

### **Version 2.0 - Machine Learning Classification** 
Advanced ML-powered classification using comprehensive feature extraction with KNN, SVM, and Random Forest algorithms.

## 📋 **Classification Categories**

Both versions classify arecanuts into three categories based on their drying stage:

- **Green**: Fresh arecanuts
- **Red**: Semi-dried arecanuts  
- **Brown**: Fully dried arecanuts

## ⭐ **Version 2.0 Features (NEW)**

- **🧠 Machine Learning Models**: KNN, SVM, Random Forest classifiers
- **🔍 Comprehensive Feature Extraction**: 
  - Color histograms (RGB, HSV, LAB)
  - Texture features (LBP, GLCM, Gabor filters)
  - Shape descriptors (Hu moments, geometric properties)
  - Statistical color moments
- **🎯 Training Pipeline**: Automated model training with hyperparameter optimization
- **📊 Model Evaluation**: Cross-validation, confusion matrices, learning curves
- **💾 Model Persistence**: Save/load trained models
- **🔄 Data Augmentation**: Automatic training data enhancement
- **📈 Performance Visualization**: Training results and feature importance plots

## 📁 **Project Structure**

```
Arecanut Sorter/
├── main.py                    # Version 2.0 - ML-based classifier
├── main_v1_color_based.py     # Version 1.0 - Color-based classifier
├── ml_classifier.py           # ML classifiers (KNN, SVM, RF)
├── feature_extractor.py       # Comprehensive feature extraction
├── training_utils.py          # Training data management and augmentation
├── camera_capture.py          # Camera interface for Raspberry Pi
├── demo_v2.py                 # Comprehensive demo (both versions)
├── demo.py                    # Version 1.0 demo
├── test_setup.py              # Setup verification script
├── config.ini                 # Configuration file
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── input/                     # Place arecanut images here
├── training_data/             # Training images for ML models
│   ├── Green/                 # Green arecanut training images
│   ├── Red/                   # Red arecanut training images
│   └── Brown/                 # Brown arecanut training images
├── models/                    # Saved ML models
└── output/
    ├── Green/                 # Classified green arecanuts
    ├── Red/                   # Classified red arecanuts
    └── Brown/                 # Classified brown arecanuts
```

## 🚀 **Quick Start**

### **Installation**

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python test_setup.py
   ```

### **Version 1.0 (Color-based) - Quick Classification**

1. **Place images in `input/` folder**
2. **Run classifier:**
   ```bash
   python main_v1_color_based.py
   ```

### **Version 2.0 (ML-based) - Advanced Classification**

1. **Add training images to `training_data/` folders:**
   ```
   training_data/Green/    # Add green arecanut images
   training_data/Red/      # Add red arecanut images  
   training_data/Brown/    # Add brown arecanut images
   ```

2. **Train a model:**
   ```bash
   python main.py --train --model svm
   ```

3. **Classify images:**
   ```bash
   python main.py --classify --model svm
   ```

### **Try the Demo**
```bash
python demo_v2.py  # Comprehensive demo (both versions)
python demo.py     # Version 1.0 only
```

## 📖 **Detailed Usage**

### **Version 2.0 Command Line Options**

```bash
# Train different models
python main.py --train --model knn      # K-Nearest Neighbors
python main.py --train --model svm      # Support Vector Machine  
python main.py --train --model rf       # Random Forest

# Load and use existing model
python main.py --load arecanut_svm_v2 --classify

# Classify single image
python main.py --image path/to/image.jpg --model svm

# Compare all models
python main.py --compare

# Interactive mode
python main.py
```

### **Training Data Management**

```bash
# Create synthetic training data (for testing)
python training_utils.py

# Analyze training dataset
python training_utils.py  # Choose option 1

# Augment training data
python training_utils.py  # Choose option 3
```

## 🔬 **Algorithm Details**

### **Version 1.0 - Color-Based Classification**

1. **Image Preprocessing**: Gaussian blur and bilateral filtering
2. **ROI Extraction**: Central 70% focus to avoid background
3. **HSV Conversion**: Robust color space for varying lighting
4. **Color Range Detection**:
   - **Green**: HSV(35-85, 40-255, 40-255)
   - **Red**: HSV(0-20, 50-255, 50-255) + HSV(160-180, 50-255, 50-255)
   - **Brown**: HSV(10-25, 50-200, 20-200)
5. **Classification Logic**: Confidence thresholds and edge case handling

### **Version 2.0 - ML-Based Classification**

1. **Feature Extraction** (400+ features):
   - **Color Features**: RGB/HSV/LAB histograms, color moments, dominant colors
   - **Texture Features**: Local Binary Patterns, GLCM properties, Gabor filters
   - **Shape Features**: Hu moments, circularity, aspect ratio, solidity

2. **Machine Learning Models**:
   - **KNN**: Distance-based classification with optimized k-value
   - **SVM**: Support Vector Machine with RBF/linear kernels
   - **Random Forest**: Ensemble method with feature importance

3. **Training Pipeline**:
   - Data preprocessing and scaling
   - Hyperparameter optimization with GridSearch
   - Cross-validation for robust evaluation
   - Model persistence for deployment

## 🎯 **Performance Comparison**

| Feature | Version 1.0 | Version 2.0 |
|---------|-------------|-------------|
| **Speed** | ⚡ Very Fast | 🐢 Moderate |
| **Accuracy** | 📊 Good | 🎯 Excellent |
| **Training Required** | ❌ No | ✅ Yes |
| **Features Used** | 🎨 Color only | 🔍 Color + Texture + Shape |
| **Lighting Sensitivity** | ⚠️ Medium | ✅ Low |
| **Setup Complexity** | 🟢 Simple | 🟡 Moderate |
| **Best Use Case** | Quick prototyping | Production deployment |

## ⚙️ **Configuration**

### **Version 1.0 Tuning**
Edit HSV ranges in `main_v1_color_based.py`:
```python
self.color_ranges = {
    'Green': {
        'lower': np.array([35, 40, 40]),
        'upper': np.array([85, 255, 255])
    }
    # ... adjust as needed
}
```

### **Version 2.0 Tuning**
Adjust parameters in `config.ini` or modify hyperparameters in `ml_classifier.py`.

## 🎥 **Camera Integration**

```bash
python camera_capture.py  # Live capture for Raspberry Pi
```

**Camera Controls:**
- **SPACE**: Capture image
- **Q**: Quit
- **Batch mode**: Automatic timed capture

## 📊 **Model Evaluation**

Version 2.0 provides comprehensive evaluation:
- **Confusion matrices**
- **Cross-validation scores** 
- **Learning curves**
- **Feature importance plots**
- **Misclassification analysis**

## 🛠️ **Hardware Requirements**

- **Raspberry Pi 5** (recommended) or Pi 4
- **Camera**: Pi Camera module or USB camera
- **Storage**: MicroSD card (32GB+ recommended)
- **Memory**: 4GB+ RAM for ML models

## 📦 **Software Requirements**

- **Python 3.7+**
- **OpenCV** (computer vision)
- **scikit-learn** (machine learning)
- **NumPy, Pandas** (data processing)
- **Matplotlib, Seaborn** (visualization)

## 🔧 **Troubleshooting**

### **Common Issues**

1. **No images found**: Ensure images are in correct folders with supported formats
2. **Poor V1 classification**: Adjust HSV color ranges or improve lighting
3. **V2 training fails**: Add more training images (minimum 10 per class)
4. **Memory errors**: Use smaller image sizes or batch processing
5. **Import errors**: Verify all dependencies with `python test_setup.py`

### **Performance Tips**

- **For V1**: Ensure consistent lighting, clean arecanut surfaces
- **For V2**: Provide diverse training images, use data augmentation
- **General**: Use good quality images, remove background clutter

## 🔮 **Future Enhancements**

- **Real-time video classification**
- **Mobile app integration**
- **Size-based classification**
- **Quality assessment (defects, cracks)**
- **Integration with sorting machinery**
- **Cloud-based model training**
- **Multi-variety arecanut support**

## 📄 **File Structure Summary**

| File | Description | Version |
|------|-------------|---------|
| `main.py` | ML-based classifier | 2.0 |
| `main_v1_color_based.py` | Color-based classifier | 1.0 |
| `ml_classifier.py` | ML models implementation | 2.0 |
| `feature_extractor.py` | Feature extraction | 2.0 |
| `training_utils.py` | Training utilities | 2.0 |
| `camera_capture.py` | Camera interface | Both |
| `demo_v2.py` | Comprehensive demo | Both |
| `test_setup.py` | Setup verification | Both |

## 📜 **License**

This project is open source and available under the MIT License.

## 👨‍💻 **Author**

Created for Raspberry Pi 5 arecanut sorting system using advanced computer vision and machine learning techniques.

---

**🎯 Choose Your Version:**
- **Quick Start**: Use Version 1.0 for immediate color-based sorting
- **Advanced Users**: Use Version 2.0 for ML-powered classification with training data
- **Best of Both**: Run the comprehensive demo to compare both approaches!