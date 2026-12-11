
# Pneumonia Detection using Deep Learning and Transfer Learning

A deep learning-based medical image classification system designed to detect pneumonia from chest X-ray images using Convolutional Neural Networks (CNNs) and transfer learning with VGG16, ResNet50, and DenseNet121 architectures.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-CNN-blue?style=flat-square)

---

## Project Overview

Pneumonia is a respiratory infection that affects the lungs and can be identified through medical imaging techniques such as chest X-rays.

This project explores an automated deep learning approach to classify chest X-ray images into two categories: Normal and Pneumonia.

The system utilizes pre-trained Convolutional Neural Network architectures and transfer learning techniques to extract relevant image features and perform binary image classification.

Three different architectures, VGG16, ResNet50, and DenseNet121, are explored and compared to understand their effectiveness in medical image classification.

The project focuses on improving classification performance through fine-tuning, data augmentation, regularization, and learning rate optimization.

## Project Objectives

- Develop a deep learning-based pneumonia classification system.
- Classify chest X-ray images into Normal and Pneumonia categories.
- Implement transfer learning using pre-trained CNN architectures.
- Compare the performance of VGG16, ResNet50, and DenseNet121.
- Evaluate feature extraction and fine-tuning approaches.
- Improve model generalization through data augmentation.
- Reduce overfitting using regularization techniques.
- Explore the potential of artificial intelligence in medical image analysis.

## Key Features

- Binary classification of chest X-ray images.
- Implementation of three pre-trained CNN architectures.
- Transfer learning and feature extraction.
- Fine-tuning of pre-trained neural networks.
- Image preprocessing and normalization.
- Data augmentation for improved generalization.
- Batch normalization and dropout regularization.
- Learning rate optimization.
- Comparative model performance analysis.
- Evaluation using classification accuracy and recall.
- Jupyter Notebook-based experimentation.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network development and training |
| NumPy | Numerical computations and array operations |
| Matplotlib | Performance visualization |
| Jupyter Notebook | Model development and experimentation |
| Kaggle | Medical imaging dataset source |
| CNN | Image feature extraction and classification |
| Transfer Learning | Utilization of pre-trained neural networks |

## Dataset

The project uses a chest X-ray pneumonia dataset available on Kaggle.

The dataset contains chest X-ray images categorized into two classes:

| Class | Description |
|---|---|
| Normal | Chest X-ray images labeled as normal |
| Pneumonia | Chest X-ray images labeled as pneumonia |

The dataset is used for training, validation, and evaluation of the deep learning models.

### Data Preprocessing

The preprocessing methodology includes:

- Loading chest X-ray images.
- Resizing images to the required model input dimensions.
- Preparing image pixel values for model input.
- Organizing images according to their respective classes.
- Preparing training and validation data.
- Applying data augmentation to improve generalization.

The dataset is not included in this repository and must be obtained separately.

## Deep Learning Concepts

### Convolutional Neural Network (CNN)

A Convolutional Neural Network is a deep learning architecture primarily used for image processing and classification tasks.

CNNs automatically extract spatial features from images through convolutional operations.

The fundamental components of a CNN include:

- Convolutional layers for feature extraction.
- Activation functions for introducing non-linearity.
- Pooling layers for dimensionality reduction.
- Fully connected layers for classification.
- Output layers for generating predictions.

In this project, CNN architectures are used to learn relevant visual patterns from chest X-ray images.

### Transfer Learning

Transfer learning is a technique in which a model trained on an existing dataset is adapted to solve a new classification problem.

Instead of training a neural network entirely from scratch, pre-trained CNN architectures are utilized and adapted for pneumonia classification.

Advantages of transfer learning include:

- Reduced training time.
- Lower computational requirements.
- Effective feature extraction.
- Improved learning with limited training data.
- Reuse of previously learned visual representations.

### Feature Extraction

Feature extraction involves utilizing the pre-trained convolutional layers of a neural network while keeping their learned weights frozen.

New classification layers are trained to perform the target classification task.

### Fine-Tuning

Fine-tuning involves selectively unfreezing pre-trained model layers and updating their weights using the target dataset.

This allows the model to adapt its learned features to chest X-ray images.

## Model Architectures

### 1. VGG16

VGG16 is a convolutional neural network architecture consisting of 16 trainable layers in its original design.

It utilizes small convolutional filters and a sequential architecture to extract hierarchical image features.

**Key Characteristics:**

- Simple and uniform network architecture.
- Small convolutional filters.
- Hierarchical feature extraction.
- Pre-trained weights suitable for transfer learning.

**Role in the Project:**

VGG16 is used as a feature extraction model to establish an initial classification baseline.

### 2. ResNet50

ResNet50 is a 50-layer residual neural network architecture that introduces skip connections to improve the training of deep neural networks.

Residual connections help reduce the vanishing gradient problem by allowing information to flow across network layers.

**Key Characteristics:**

- Residual learning architecture.
- Skip connections.
- Improved gradient propagation.
- Deep hierarchical feature extraction.

**Role in the Project:**

ResNet50 is evaluated using fine-tuning to investigate its effectiveness in pneumonia classification.

### 3. DenseNet121

DenseNet121 is a densely connected convolutional neural network in which layers receive feature maps from preceding layers within dense blocks.

This architecture promotes feature reuse and improves information flow throughout the network.

**Key Characteristics:**

- Dense connections between layers.
- Efficient feature reuse.
- Improved gradient propagation.
- Effective extraction of complex image features.

**Role in the Project:**

DenseNet121 is evaluated through fine-tuning and demonstrates strong robustness during the reported experiments.

## System Architecture

```mermaid
flowchart TD
    A[Chest X-Ray Dataset] --> B[Image Preprocessing]
    B --> C[Data Preparation]
    C --> D[Data Augmentation]
    D --> E[Pre-trained CNN Models]
    E --> F[VGG16]
    E --> G[ResNet50]
    E --> H[DenseNet121]
    F --> I[Feature Extraction]
    G --> J[Fine-Tuning]
    H --> J
    I --> K[Model Training]
    J --> K
    K --> L[Model Evaluation]
    L --> M[Performance Comparison]
    M --> N[Model Selection]
    N --> O[Image Classification]
    O --> P[Normal]
    O --> Q[Pneumonia]
```

## Project Methodology

### Step 1: Dataset Collection

Collect labeled chest X-ray images from the pneumonia dataset available on Kaggle.

### Step 2: Image Preprocessing

Prepare the images by resizing them and processing their pixel values according to the requirements of the selected CNN architecture.

### Step 3: Data Augmentation

Apply transformations to training images to increase data diversity and improve model generalization.

### Step 4: Model Initialization

Load the pre-trained VGG16, ResNet50, and DenseNet121 architectures.

### Step 5: Transfer Learning

Utilize previously learned image features and adapt the architectures for binary classification.

### Step 6: Fine-Tuning

Selectively update pre-trained model weights to improve their ability to recognize relevant patterns in chest X-ray images.

### Step 7: Model Optimization

Apply regularization techniques, batch normalization, dropout, and learning rate tuning to improve training stability and reduce overfitting.

### Step 8: Model Evaluation

Evaluate classification performance using validation accuracy and recall.

### Step 9: Model Comparison

Compare the performance of different CNN architectures and training approaches.

## Model Optimization Techniques

| Technique | Purpose |
|---|---|
| Transfer Learning | Reuses previously learned image features |
| Fine-Tuning | Adapts pre-trained weights to medical images |
| Data Augmentation | Improves training data diversity |
| Dropout | Helps reduce overfitting |
| Batch Normalization | Improves training stability |
| Learning Rate Tuning | Controls the magnitude of model weight updates |
| Feature Extraction | Utilizes learned visual representations |

## Performance Evaluation Metrics

### Accuracy

Accuracy represents the proportion of correctly classified images among all evaluated images.

Accuracy = (TP + TN) / (TP + TN + FP + FN)

### Recall

Recall, also known as sensitivity, measures the proportion of actual positive cases that are correctly identified.

Recall = TP / (TP + FN)

Recall is particularly important in medical image classification because false-negative predictions may result in missed positive cases.

### Precision

Precision measures the proportion of predicted positive cases that are actually positive.

Precision = TP / (TP + FP)

### F1-Score

The F1-score represents the harmonic mean of precision and recall.

F1-Score = 2 × (Precision × Recall) / (Precision + Recall)

Where:

- TP: True Positive
- TN: True Negative
- FP: False Positive
- FN: False Negative

Precision and F1-score are included as relevant evaluation concepts; their numerical results are not reported in the original project documentation.

## Initial Model Performance Comparison

| Model | Training Approach | Reported Accuracy |
|---|---|---|
| VGG16 | Feature Extraction | Approximately 85% |
| DenseNet121 | Fine-Tuning | Approximately 85% |
| ResNet50 | Fine-Tuning | Approximately 63% |

These values represent the initial experimental results reported in the original project documentation.

## Final Model Performance

Following the reported model optimization experiments, the project achieved the following results:

| Evaluation Metric | Reported Performance |
|---|---|
| Validation Accuracy | 96.5% |
| Recall | Approximately 99% |

The reported recall indicates high sensitivity on the evaluated data.

These results represent academic experiments and should not be interpreted as evidence of clinical diagnostic reliability.

The final model architecture and independent test-set performance are not explicitly specified in the original README.

## Key Findings

- Transfer learning provides an effective starting point for medical image classification.
- Fine-tuning improved performance compared with static feature extraction in the reported experiments.
- Learning rate optimization helped reduce training instability.
- Data augmentation improved model generalization.
- Batch normalization and dropout were used as regularization techniques.
- DenseNet121 demonstrated strong robustness during experimentation.
- Recall is an important consideration when evaluating medical image classification models.

## Project Structure

```text
Pneumonia-Detection/
│
├── Densenet121_pneumonia.ipynb
├── resnet50_new_pneumonia .ipynb
├── VGG16_pneumonia.ipynb
├── README.md
└── .gitignore
```

### File Description

| File | Description |
|---|---|
| Densenet121_pneumonia.ipynb | DenseNet121 model development and experimentation |
| resnet50_new_pneumonia .ipynb | ResNet50 model development and experimentation |
| VGG16_pneumonia.ipynb | VGG16 model development and experimentation |
| README.md | Project documentation |
| .gitignore | Excludes unnecessary files from version control |

## Installation and Setup

### Prerequisites

- Python
- pip package manager
- Jupyter Notebook or Visual Studio Code
- TensorFlow and Keras
- Chest X-ray pneumonia dataset

### Step 1: Clone the Repository

```bash
git clone https://github.com/ishadas-edu/Pneumonia-Detection.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Pneumonia-Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install tensorflow numpy matplotlib jupyter
```

Additional dependencies may be required depending on the notebook and execution environment.

### Step 5: Download the Dataset

Download the chest X-ray pneumonia dataset from Kaggle and configure the dataset paths in the notebooks according to your local directory structure.

### Step 6: Launch Jupyter Notebook

```bash
jupyter notebook
```

Alternatively, open the notebooks using Visual Studio Code with the Python and Jupyter extensions installed.

### Step 7: Execute the Notebook

Open the notebook corresponding to the desired model architecture and execute the code cells sequentially.

## Potential Applications

- Medical image classification research.
- Computer-aided diagnostic research.
- Healthcare artificial intelligence experimentation.
- Chest X-ray image analysis.
- Academic research in deep learning.
- Comparative analysis of CNN architectures.
- Transfer learning experimentation.

## Limitations

- Model performance depends on dataset quality and diversity.
- Class imbalance may affect classification performance.
- The models require computational resources for training.
- Generalization across different hospitals and imaging equipment has not been established.
- External clinical validation is not documented.
- Explainable AI techniques are not currently included.
- A deployed web application is not available.
- Training datasets and trained model weights are not included in the repository.
- The system is intended for academic and research purposes and is not a substitute for professional medical diagnosis.

## Future Scope

- Integration of EfficientNet architectures.
- Development of ensemble learning models.
- Implementation of Grad-CAM for model explainability.
- Evaluation using larger and more diverse medical imaging datasets.
- Hyperparameter optimization.
- Improved handling of class imbalance.
- Independent test-set evaluation.
- Development of a user-friendly web application.
- Integration of confidence scores and visual explanations.
- External validation across different medical imaging environments.

## References

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Documentation](https://keras.io/)
- [Kaggle Datasets](https://www.kaggle.com/datasets)
- [VGG16 Research Paper](https://arxiv.org/abs/1409.1556)
- [ResNet Research Paper](https://arxiv.org/abs/1512.03385)
- [DenseNet Research Paper](https://arxiv.org/abs/1608.06993)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)

## Contributors

Developed as an academic project focusing on deep learning, transfer learning, computer vision, and medical image classification.

## Acknowledgements

This project explores the application of artificial intelligence and deep learning techniques in medical image analysis, with an emphasis on comparing CNN architectures and improving pneumonia classification performance through transfer learning.
