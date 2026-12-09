# skin-lesion-classification Using Hybrid ConvNeXt-Tiny and ResNet50

## Project Overview

This project focuses on developing a deep learning-based skin lesion classification system using dermoscopic images from the HAM10000 (Skin Cancer MNIST) dataset.

A hybrid deep learning architecture combining ConvNeXt-Tiny and ResNet50 is implemented to classify skin lesions into seven diagnostic categories.

The model uses transfer learning and feature fusion to leverage the complementary strengths of modern convolutional architectures and residual networks. A two-stage training strategy is applied, followed by class imbalance handling techniques to improve learning across underrepresented lesion categories.

The project aims to explore automated skin lesion image classification using advanced computer vision and deep learning techniques.

**Note:** This is an academic research project and is not intended to provide medical diagnoses or replace professional clinical evaluation.

## Project Objectives

- Develop a deep learning model for classifying dermoscopic skin lesion images into seven categories.
- Combine ConvNeXt-Tiny and ResNet50 using feature-level fusion.
- Apply transfer learning using pretrained CNN architectures.
- Address severe class imbalance using WeightedRandomSampler and weighted CrossEntropyLoss.
- Implement two-stage model training and fine-tuning.
- Evaluate model performance using classification metrics.

## Dataset

**Dataset:** HAM10000 (Human Against Machine with 10,000 training images)

The dataset contains 10,015 dermoscopic images representing seven categories of pigmented skin lesions.

### Classification Categories

| Label | Lesion Category |
|---|---|
| akiec | Actinic Keratoses and Intraepithelial Carcinoma |
| bcc | Basal Cell Carcinoma |
| bkl | Benign Keratosis-like Lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic Nevi |
| vasc | Vascular Lesions |

### Dataset Characteristics

- Total Images: 10,015
- Number of Classes: 7
- Image Type: Dermoscopic Images
- Dataset: Highly imbalanced across diagnostic categories.

### Dataset Splitting

A stratified dataset split was performed using the metadata CSV to preserve class distribution.

| Split | Percentage | Images |
|---|---:|---:|
| Training | 70% | 7,010 |
| Validation | 15% | 1,502 |
| Testing | 15% | 1,503 |

Images from both HAM10000 image folders were organized into class-labeled directories for PyTorch ImageFolder compatibility.

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming |
| PyTorch | Deep Learning |
| Torchvision | Image transformations and pretrained models |
| timm | ConvNeXt-Tiny architecture |
| ResNet50 | Feature extraction |
| Pandas | Dataset metadata processing |
| NumPy | Numerical operations |
| PIL | Image processing |
| Scikit-learn | Data splitting and evaluation |
| Matplotlib | Visualization |
| Kaggle | GPU-based model training |

## Model Architecture

### Hybrid ConvNeXt-Tiny + ResNet50

The project implements a dual-branch feature fusion architecture.

**Branch 1: ConvNeXt-Tiny**
- Pretrained ConvNeXt-Tiny backbone.
- Extracts 768-dimensional image features.
- Uses modern convolutional design principles.

**Branch 2: ResNet50**
- Pretrained ResNet50 backbone.
- Extracts 2,048-dimensional image features.
- Uses residual connections for deep feature learning.

### Feature Fusion

Features extracted from both backbones are concatenated:

- ConvNeXt-Tiny: 768 features
- ResNet50: 2,048 features
- Combined Feature Dimension: 2,816

The combined representation is passed through a classification head consisting of:

- Layer Normalization
- Dropout (0.2)
- Fully Connected Linear Layer

The final classifier produces predictions across seven skin lesion categories.

## Handling Class Imbalance

The HAM10000 dataset contains a significant imbalance between lesion categories.

Two complementary techniques were implemented:

**1. Weighted Random Sampler**

- Assigns sample weights inversely proportional to class frequency.
- Increases the sampling probability of minority classes.
- Helps reduce majority-class dominance during training.

**2. Weighted Cross-Entropy Loss**

- Applies class-dependent weights during loss calculation.
- Penalizes classification errors on underrepresented classes more heavily.
- Encourages balanced learning across all seven categories.

## Image Preprocessing and Augmentation

All images were resized to 224 × 224 pixels.

Image normalization used ImageNet statistics:

- Mean: [0.485, 0.456, 0.406]
- Standard Deviation: [0.229, 0.224, 0.225]

### Training Augmentations

- Random Horizontal Flip
- Random Vertical Flip
- Random Rotation (±15°)
- ColorJitter
- Image Normalization

Validation and testing images used resizing and normalization without random training augmentations.

## Training Methodology

Training was performed using a Tesla T4 GPU on Kaggle.

A two-stage training strategy was implemented.

### Stage 1: Classifier Head Training

- Both pretrained backbones were frozen.
- Only the classification head was trained.
- A relatively higher learning rate was used.

**Duration:** 5 epochs

### Stage 2: Full Model Fine-Tuning

- Both backbones were unfrozen.
- All model layers were fine-tuned.
- A very low learning rate was used for controlled optimization.

**Duration:** 30 epochs

### Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | AdamW |
| Loss Function | Weighted CrossEntropyLoss |
| Scheduler | CosineAnnealingLR |
| Batch Size | 32 |
| Stage 1 Epochs | 5 |
| Stage 2 Epochs | 30 |
| Mixed Precision | FP16 |
| Gradient Scaling | GradScaler |
| Device | CUDA (Tesla T4) |

The best model checkpoint was saved based on validation accuracy.

## Project Workflow

1. Load HAM10000 metadata and images.
2. Perform stratified 70/15/15 dataset splitting.
3. Organize images into class-labeled directories.
4. Apply image preprocessing and augmentation.
5. Initialize pretrained ConvNeXt-Tiny and ResNet50.
6. Implement dual-branch feature extraction and concatenation.
7. Apply class imbalance handling techniques.
8. Train the classification head.
9. Fine-tune the complete hybrid architecture.
10. Save the best model checkpoint.
11. Evaluate classification performance.

## Repository Contents

- `Skin_Lesion_Classification.ipynb` – Dataset preparation, model architecture, training, fine-tuning, and evaluation.
- `Project_Report.pdf` – Detailed project documentation, methodology, and results.

*File names should be adjusted to match the actual uploaded files.*

## Conclusion

This project explores a hybrid deep learning approach for automated skin lesion image classification using the HAM10000 dataset.

By combining ConvNeXt-Tiny and ResNet50, the architecture integrates complementary image representations through feature-level fusion.

The implementation also demonstrates transfer learning, two-stage fine-tuning, mixed-precision training, and class imbalance handling.

Overall, the project provides an academic exploration of advanced computer vision techniques for dermoscopic image classification.

**Project Domain:** Deep Learning | Computer Vision | Medical Image Analysis | Transfer Learning
