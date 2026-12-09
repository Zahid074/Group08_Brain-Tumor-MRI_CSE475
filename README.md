# Brain Tumor MRI Classification Using Deep Learning

**Course:** CSE475 – Neural Networks  
**Group:** 08  
**Project:** Brain Tumor MRI Classification  
**Task:** Multi-Class Brain Tumor Detection and Classification from MRI Images

---

## 1. Group Information

### Group 08

This project is developed by Group 08 as part of the CSE475 – Neural Networks course. The primary objective is to explore, develop, train, and evaluate deep learning models for multi-class brain tumor classification using Magnetic Resonance Imaging (MRI) scans.

The project follows a structured experimental approach, starting with Exploratory Data Analysis (EDA), followed by baseline model development, proposed attention-based architecture, model improvement, ablation studies, and explainability analysis.

---

## 2. Project Overview

Brain tumors are abnormal growths of cells within the brain. MRI scans are widely used in medical imaging to examine brain structures and identify abnormalities.

This project investigates the application of Convolutional Neural Networks (CNNs) and transfer learning techniques to classify brain MRI images into four categories:

1. **Glioma** – A tumor originating from glial cells in the brain.
2. **Meningioma** – A tumor that develops in the meninges surrounding the brain and spinal cord.
3. **No Tumor** – MRI images without a detected brain tumor.
4. **Pituitary** – A tumor associated with the pituitary gland.

The project explores different deep learning architectures and attention mechanisms to understand their effectiveness, computational costs, and limitations.

### Project Objectives

- Perform comprehensive Exploratory Data Analysis (EDA) on the MRI dataset.
- Investigate image quality, dimensions, color modes, duplicate images, and class distributions.
- Establish traditional machine learning and deep learning baselines.
- Evaluate multiple pretrained CNN architectures using transfer learning.
- Develop a proposed EfficientNet-B0 + CBAM attention model.
- Investigate the effects of attention mechanisms and graph-based components.
- Improve model performance through controlled experiments and ablation studies.
- Analyze model performance using accuracy, precision, recall, macro-F1, and ROC-AUC.
- Investigate data leakage, distribution shifts, and class-specific prediction errors.
- Apply Grad-CAM and LIME for model explainability.

---

## 3. Dataset Information

### Dataset Source

The project uses the publicly available Brain Tumor MRI Dataset.

**Dataset Name:** Brain Tumor MRI Dataset  
**Dataset Author:** Masoud Nickparvar  
**Platform:** Kaggle

**Dataset Link:**  
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

### Dataset Structure

The original dataset contains two main directories:

```text
Brain Tumor MRI Dataset/
│
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

### Original Dataset Distribution

| Dataset Split | Number of Images |
|---|---:|
| Training | 5,600 |
| Testing | 1,600 |
| **Total** | **7,200** |

Each class originally contains:

| Class | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma | 1,400 | 400 | 1,800 |
| Meningioma | 1,400 | 400 | 1,800 |
| No Tumor | 1,400 | 400 | 1,800 |
| Pituitary | 1,400 | 400 | 1,800 |
| **Total** | **5,600** | **1,600** | **7,200** |

### Data Cleaning and Preprocessing

During the Exploratory Data Analysis, several dataset quality issues were investigated.

The following operations were performed:

- Identification of exact duplicate images using MD5 hashing.
- Detection of near-duplicate images using perceptual hashing (pHash).
- Examination of corrupted images and inconsistent image dimensions.
- Analysis of image color modes, including RGB, grayscale, and other formats.
- Investigation of image brightness, blur, and other visual characteristics.
- Removal of exact duplicates from the Training dataset while keeping the original Testing dataset unchanged.
- Conversion and resizing of images for consistent model input.
- Stratified splitting of the cleaned Training dataset into training and validation subsets.

After removing 171 exact duplicate images from the original Training directory, the cleaned dataset contains:

| Dataset Split | Number of Images |
|---|---:|
| Training | 5,429 |
| Testing | 1,600 |
| **Total** | **7,029** |

The frozen model-development split used in the later experiments contains:

| Subset | Number of Images |
|---|---:|
| Training | 4,614 |
| Validation | 815 |
| Testing | 1,600 |
| **Total** | **7,029** |

The training and validation subsets are generated using stratified sampling with a fixed random seed to maintain reproducibility.

**Important Dataset Observation:**

The EDA identified substantial near-duplicate overlap between the Training and Testing datasets. In particular, 714 of the 1,600 test images have a near-duplicate within the training pool at a pHash distance of four or less.

This issue is considered when interpreting the model evaluation results.

---

## 4. Project Tracks and Experimental Workflow

The project is divided into three major experimental tracks.

### Track 1: Exploratory Data Analysis (EDA)

**Objective:** Understand the dataset, investigate data quality, identify possible biases, and establish appropriate preprocessing strategies.

Major activities:

- Dataset overview and class distribution analysis.
- Image dimension and color-mode investigation.
- Visual inspection of MRI images.
- Pixel intensity and normalization analysis.
- Exact duplicate and near-duplicate detection.
- Brightness and blur analysis.
- Training and Testing distribution comparison.
- Handcrafted feature extraction.
- PCA, t-SNE, and UMAP dimensionality reduction.
- Final dataset cleaning and frozen train-validation-test splitting.

**Key Findings:**

- The original dataset contains 7,200 MRI images.
- Four classes are equally represented in the original dataset.
- 171 exact duplicate images were identified within the Training dataset.
- Near-duplicate overlap exists between Training and Testing.
- Image size, color mode, brightness, and blur show class-related differences.
- Simple two-dimensional projections do not clearly separate all four classes.

### Track 2: Baseline Models and Proposed Model

**Objective:** Establish strong baseline performance and investigate whether attention mechanisms improve brain tumor classification.

#### 2.1 Traditional Machine Learning Baselines

The following reference approaches were evaluated:

- Majority Class Classifier.
- Histogram of Oriented Gradients (HOG) with Support Vector Machine (SVM).

The HOG + SVM model achieved approximately 91.4% accuracy and 0.912 macro-F1.

#### 2.2 Deep Learning Baseline Models

The following architectures were investigated:

- Custom CNN
- VGG16
- ResNet50
- DenseNet121
- EfficientNet-B0
- MobileNetV2

The pretrained architectures were evaluated using transfer learning and three random seeds: 42, 43, and 44.

**Selected Baseline: EfficientNet-B0**

EfficientNet-B0 was selected as the primary reference baseline because it achieved competitive classification performance with relatively low computational cost.

#### 2.3 Proposed Model: EfficientNet-B0 + CBAM

The proposed architecture combines:

- ImageNet-pretrained EfficientNet-B0 backbone.
- Convolutional Block Attention Module (CBAM).
- Channel Attention.
- Spatial Attention.
- Global Average Pooling.
- Dropout regularization.
- Fully connected classification layer.

**Architecture Workflow:**

```text
Input MRI Image (224 × 224)
          |
          v
EfficientNet-B0 Backbone
          |
          v
Feature Maps (1280 × 7 × 7)
          |
          v
CBAM Attention Module
          |
          v
Global Average Pooling
          |
          v
Dropout (0.2)
          |
          v
Fully Connected Layer
          |
          v
4-Class Classification
```

CBAM sequentially applies channel attention and spatial attention to emphasize informative feature channels and spatial regions.

The proposed model is compared with the plain EfficientNet-B0 baseline using the same dataset split and random seeds.

### Track 3: Model Improvement, Ablation and Explainability

**Objective:** Investigate model improvements, compare architectural variations, and understand the behavior of the final model.

Major experiments include:

- EfficientNet-B0 attention variations.
- CNN architectures trained from scratch.
- Squeeze-and-Excitation (SE) attention.
- Channel attention and spatial attention.
- CBAM attention.
- Different convolutional depths and kernel sizes.
- Batch normalization and dropout experiments.
- Data augmentation experiments.
- Backbone fine-tuning strategies.
- Optimizer and learning-rate experiments.
- Model efficiency and computational complexity analysis.
- Multi-seed ablation studies.
- Grad-CAM visualization.
- LIME-based explanations.

The final pretrained model selected in this track is EfficientNet-B0 with SE attention.

**Final Model Configuration:**

| Parameter | Configuration |
|---|---|
| Backbone | EfficientNet-B0 |
| Attention | SE Attention |
| Input Size | 224 × 224 |
| Dropout | 0.2 |
| Optimizer | AdamW |
| Learning Rate | 0.0001 |
| Weight Decay | 0.0001 |
| Maximum Epochs | 15 |
| Early Stopping Patience | 4 |
| Loss Function | Class-weighted Cross Entropy |
| Fine-tuning | Full Backbone |

---

## 5. How to Run the Project

The experiments are designed to run in Google Colab or Kaggle Notebook environments with the required dataset and notebook dependencies.

Google Colab or Kaggle with GPU acceleration is recommended for deep learning experiments.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Zahid074/Group08_Brain-Tumor-MRI_CSE475.git
```

Navigate into the project directory:

```bash
cd Group08_Brain-Tumor-MRI_CSE475
```

### Step 2: Download the Dataset

Download the Brain Tumor MRI Dataset from Kaggle:

https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Extract the dataset and ensure that the `Training` and `Testing` directories are available.

### Step 3: Prepare the Notebook Environment

Open the project notebooks in Kaggle or Google Colab.

For Kaggle:

1. Open Kaggle.
2. Create a new Notebook.
3. Select GPU acceleration if available.
4. Add the Brain Tumor MRI Dataset using **Add Input → Datasets**.
5. Attach the required outputs from the previous project notebooks using **Add Input → Notebooks** where applicable.

### Step 4: Run the Notebooks in Order

The recommended execution sequence is:

**Notebook 1 – Exploratory Data Analysis**

- Load the dataset.
- Perform data quality analysis.
- Remove exact duplicates from Training.
- Extract image features.
- Generate EDA visualizations.
- Prepare the cleaned dataset and split information.
- Save the required EDA output files.

**Notebook 2 – Baseline Model Experiments**

- Attach the outputs of Notebook 1.
- Load the cleaned dataset and frozen split.
- Train and evaluate baseline models.
- Compare pretrained CNN architectures.
- Investigate model errors and dataset shortcuts.
- Evaluate attention and graph-based model variants.
- Save the experimental results for the next notebook.

**Notebook 2 – Proposed Model (EfficientNet-B0 + CBAM)**

- Load the baseline experiment outputs.
- Reuse the frozen train-validation-test split.
- Construct the proposed attention-based architecture.
- Compare EfficientNet-B0 against EfficientNet-B0 + CBAM.
- Perform paired statistical comparisons.
- Evaluate computational complexity and model efficiency.

**Notebook 3 – Improvement, Ablation and Explainability**

- Load the previous experimental results.
- Configure and evaluate the final model.
- Perform attention and CNN architecture ablation studies.
- Investigate the effects of model configurations.
- Generate Grad-CAM and LIME visualizations.
- Analyze the final model's strengths and limitations.

**Note:** Notebook 3 includes a reusable five-fold cross-validation engine, but the complete five-fold evaluation and all associated statistical comparisons are not yet completed in the current experimental results.

### Step 5: Required Python Libraries

The notebooks use the following major libraries and frameworks:

```bash
pip install numpy pandas matplotlib seaborn
pip install scikit-learn scipy
pip install pillow opencv-python
pip install torch torchvision
pip install timm
pip install imagehash umap-learn
pip install plotly
pip install lime
pip install thop
```

Additional dependencies may be required depending on the notebook and runtime environment.

### Step 6: Evaluate the Results

After completing the experiments, review the generated evaluation metrics, classification reports, confusion matrices, model comparison tables, and explainability visualizations.

The notebooks also save intermediate experimental artifacts required by subsequent stages.

---

## 6. Experimental Results

The project evaluates models using multiple metrics rather than relying exclusively on accuracy.

The primary evaluation metrics are:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Per-Class Precision and Recall
- ROC-AUC
- Confusion Matrix
- Model Parameters
- GFLOPs
- Inference Latency
- Training Time
- GPU Memory Usage

### 6.1 Traditional and Deep Learning Baselines

The majority classifier and HOG + SVM provide reference points for evaluating deep learning models.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority Class Classifier | 0.250 | 0.100 |
| HOG + SVM | 0.914 | 0.912 |
| EfficientNet-B0 | 0.9546 ± 0.0024 | 0.9535 ± 0.0025 |

The EfficientNet-B0 baseline achieved strong performance while maintaining a relatively small model size.

### 6.2 Proposed Model Performance

The proposed EfficientNet-B0 + CBAM model was evaluated using three random seeds.

| Metric | EfficientNet-B0 | EfficientNet-B0 + CBAM |
|---|---:|---:|
| Accuracy | 0.9546 ± 0.0024 | **0.9556 ± 0.0027** |
| Macro-F1 | 0.9535 ± 0.0025 | **0.9547 ± 0.0029** |
| Glioma Recall | 0.828 ± 0.013 | **0.832 ± 0.013** |
| ROC-AUC | 0.9925 ± 0.0010 | **0.9929 ± 0.0016** |

The proposed model achieved a slightly higher mean accuracy and macro-F1 than the plain EfficientNet-B0 baseline.

However, the performance improvement is small and is not consistently statistically significant across all three seeds.

### 6.3 Model Complexity Comparison

The computational cost of the proposed architecture was also investigated.

| Metric | EfficientNet-B0 | EfficientNet-B0 + CBAM |
|---|---:|---:|
| Parameters | 4.01 M | 4.22 M |
| Model Size | 15.5 MB | 16.2 MB |
| GFLOPs | 0.77 | 0.77 |
| Inference Latency | 7.75 ms | 8.30 ms |
| Training Peak GPU Memory | 1464 MB | 1488 MB |

The CBAM module increases the parameter count by approximately 5%, while the overall computational complexity remains almost unchanged.

### 6.4 Final Model Results – Improvement Track

The final pretrained model configuration investigated in the improvement notebook is EfficientNet-B0 with SE attention.

The recorded fold-0 experimental result is:

| Evaluation Metric | Result |
|---|---:|
| Validation Macro-F1 | **0.9866** |
| Test Macro-F1 | **0.9562** |
| Leakage-Free Test Macro-F1 | **0.8958** |
| Training Time | 191 seconds |

The leakage-free test subset contains 886 images after excluding test images with near-duplicates in the training pool.

This result is based on one recorded fold and should not be interpreted as a completed five-fold cross-validation result.

### 6.5 Pretrained Model Ablation Study

The following results represent the mean and standard deviation over three random seeds on fold 0.

| Configuration | Test Macro-F1 |
|---|---:|
| Final Pretrained Model (SE) | **0.9555 ± 0.0011** |
| No Attention | 0.9494 ± 0.0050 |
| Channel Attention | 0.9514 ± 0.0072 |
| Spatial Attention | 0.9424 ± 0.0109 |
| CBAM | 0.9523 ± 0.0040 |
| Dropout OFF | 0.9503 ± 0.0055 |
| Augmentation OFF | 0.9446 ± 0.0017 |
| Frozen Backbone | 0.8501 ± 0.0054 |
| Last Blocks Only | 0.9421 ± 0.0115 |

**Observations:**

- Full backbone fine-tuning performed better than freezing the pretrained backbone.
- Data augmentation improved the pretrained model's generalization.
- Attention mechanisms produced relatively small performance differences.
- The SE-based final configuration achieved the strongest average result in this ablation experiment.
- The leakage-free test results indicate that full-test performance is optimistic.

### 6.6 CNN from Scratch Ablation Study

A separate experiment investigated CNN architectures trained without pretrained weights.

| Configuration | Test Macro-F1 |
|---|---:|
| Light Scratch CNN | **0.9324 ± 0.0058** |
| No Attention | 0.8918 ± 0.0189 |
| SE Only | 0.8402 ± 0.0839 |
| Channel Attention | 0.8466 ± 0.1055 |
| Spatial Attention | 0.8553 ± 0.0750 |
| Batch Normalization OFF | 0.9003 ± 0.0048 |
| Dropout ON (0.4) | 0.8521 ± 0.0190 |
| 2 Convolution Blocks | 0.6175 ± 0.0317 |
| 3 Convolution Blocks | 0.7827 ± 0.0299 |
| 4 Convolution Blocks | 0.9142 ± 0.0036 |

These results indicate that model depth and architectural configuration have a considerable effect on scratch CNN performance.

**Experimental Note:** The scratch CNN ablation used two seeds, so the reported standard deviations and comparisons should be interpreted cautiously.

---

## 7. Important Findings and Limitations

Although the models achieve strong overall classification performance, the experiments reveal several important limitations.

### 7.1 Near-Duplicate Data Leakage

The EDA identified substantial near-duplicate overlap between the training and testing images.

A total of 714 test images have a near-duplicate within the training pool at a pHash distance of four or less.

Consequently, evaluation on the complete test set can overestimate the model's ability to generalize to genuinely different MRI images.

### 7.2 Glioma Classification Challenge

Glioma is the most challenging class across the evaluated pretrained models.

The models achieve relatively high recall on standard 512 × 512 glioma images but perform poorly on 76 other-size glioma images in the test set.

This issue is associated with differences in image dimensions and color modes between the training and testing distributions.

### 7.3 Attention Mechanism Limitations

Although CBAM and SE attention provide architectural alternatives, their improvements over plain EfficientNet-B0 are relatively small.

The experiments do not establish a consistent, statistically significant advantage for CBAM.

### 7.4 Generalization Limitations

The difference between full-test macro-F1 and leakage-free test macro-F1 indicates that the models still face generalization challenges.

Additional validation on independent datasets would be necessary before making claims about real-world clinical performance.

### 7.5 Explainability Limitations

Grad-CAM and LIME were used to visualize model predictions.

These methods help identify image regions associated with model decisions, but they do not establish that the model has learned clinically meaningful tumor characteristics.

The explainability experiments include only selected correct and incorrect examples.

---

## 8. Project Directory Structure

The repository is organized into three main experimental stages.

```text
Group08_Brain-Tumor-MRI_CSE475/
│
├── code/
│   │
│   ├── task 1/
│   │   └── Exploratory Data Analysis Notebook
│   │
│   ├── task 2/
│   │   ├── Baseline Model Notebook
│   │   └── Proposed Model Notebook
│   │
│   └── task 3/
│       └── Model Improvement and Ablation Notebook
│
├── models/
│   └── Saved Model Files and Checkpoints
│
├── related_work/
│   ├── Related Work Summary
│   └── papers/
│       └── Research Papers
│
├── report/
│   ├── task 1/
│   ├── task 2/
│   └── task 3/
│
└── README.md
```

The actual notebook and report filenames are maintained inside their respective task directories.

---

## 9. Technologies and Tools

The project uses the following technologies and tools:

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision | OpenCV, Pillow |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Deep Learning Architectures | CNN, EfficientNet, ResNet, VGG, DenseNet, MobileNet |
| Attention Mechanisms | CBAM, SE |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dimensionality Reduction | PCA, t-SNE, UMAP |
| Explainability | Grad-CAM, LIME |
| Experiment Environment | Kaggle Notebooks, Google Colab |
| Version Control | Git, GitHub |

---

## 10. Future Work

Several improvements can be explored in future research:

1. Evaluate the models on independent brain MRI datasets to measure generalization performance.
2. Investigate methods to reduce dataset bias and image-format shortcuts.
3. Improve classification performance for the glioma class, especially images with different dimensions and color characteristics.
4. Explore additional attention mechanisms and lightweight CNN architectures.
5. Complete five-fold cross-validation for the baseline, proposed, and final models.
6. Perform comprehensive statistical significance testing across all model comparisons.
7. Investigate stronger data augmentation and domain generalization techniques.
8. Explore explainable AI methods to improve the interpretation of model predictions.
9. Evaluate model robustness using external data and controlled distribution-shift experiments.
10. Investigate the possibility of extending the classification system into a more comprehensive medical imaging research framework.

---

## 11. Conclusion

This project presents an experimental study of deep learning-based brain tumor classification using MRI images.

The workflow begins with extensive dataset analysis and cleaning, followed by traditional machine learning baselines, pretrained CNN architectures, attention-based model development, architectural improvement, ablation studies, and explainability analysis.

EfficientNet-B0 achieved strong baseline performance with relatively low computational requirements. The proposed EfficientNet-B0 + CBAM model achieved a slightly higher mean macro-F1, while the improvement experiments further investigated SE attention, CNN depth, fine-tuning strategies, and data augmentation.

The experiments also demonstrate that high test accuracy does not necessarily guarantee reliable generalization. Near-duplicate overlap, image-format differences, and class-specific distribution shifts remain important challenges.

Overall, the project highlights the importance of not only developing high-performing deep learning architectures but also conducting careful data analysis, controlled experimentation, fair evaluation, and model interpretation.

**Group 08 – CSE475 Neural Networks**

*Brain Tumor MRI Classification Using Deep Learning*

---

## 12. References

1. Masoud Nickparvar, Brain Tumor MRI Dataset, Kaggle.  
   https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

2. Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.

3. Woo, S., Park, J., Lee, J. Y., and Kweon, I. S. (2018). CBAM: Convolutional Block Attention Module.

4. Hu, J., Shen, L., and Sun, G. (2018). Squeeze-and-Excitation Networks.

5. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.

6. Ribeiro, M. T., Singh, S., and Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier.

---

**Disclaimer:** This project is developed for academic and research purposes as part of the CSE475 course. The experimental models are not intended for independent clinical diagnosis or medical decision-making.
