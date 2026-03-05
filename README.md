# 🧠 Speech-Based Stroke Severity Detection using Deep Learning

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
![Librosa](https://img.shields.io/badge/Librosa-Audio%20Processing-purple)
![ScikitLearn](https://img.shields.io/badge/Scikit--Learn-ML-yellow?logo=scikit-learn)
![Research](https://img.shields.io/badge/Research-AI%20Speech%20Processing-green)
![Status](https://img.shields.io/badge/Project-Active-brightgreen)

---

## 📌 Project Overview

Stroke patients frequently experience **speech motor disorders such as Dysarthria and Aphasia**. Clinical evaluation normally requires trained speech therapists and repeated hospital visits.

This research explores **AI-driven speech analysis** to detect and classify stroke severity from speech recordings.

The system analyzes speech signals and classifies neurological conditions such as:

- 🟢 **No Stroke**
- 🟡 **Mild Stroke**
- 🔴 **Moderate Stroke**

The long-term goal is to assist **clinical screening and rehabilitation monitoring**.

---

## 🎯 Research Objectives

✔ Detect speech abnormalities caused by stroke  
✔ Classify stroke severity using speech signals  
✔ Compare **raw waveform vs handcrafted features**  
✔ Evaluate **speaker-independent performance**  
✔ Develop a **clinical AI screening prototype**

---

## 🗂 Dataset Structure

Speech tasks included in the dataset:

- Vowels: **A, E, I, O, U**
- Words: **PAPA, PIPI, PUPU**
- Sentences: **S0, S1**

Dataset layout:
data/ 
├── A 
├── E 
├── I 
├── O 
├── U 
├── PAPA 
├── PIPI 
├── PUPU 
├── S0 
└── S1


**5 speaker-independent folds**:
fold1 fold2 fold3 fold4 fold5

Each fold:
train/ validation/ test/

Classes:
Control Dysarthric


---

## 🧠 Model Architectures Explored

### 1️⃣ CNN-1D (Raw Waveform)
Raw Audio ↓ Conv1D ↓ ReLU ↓ MaxPooling ↓ Conv1D ↓ Global Pooling ↓ Dense Layer ↓ Softmax
Copy code

Advantages:

- Works directly on **raw speech**
- Learns features automatically

---

### 2️⃣ CNN-2D (Mel Spectrogram)

Speech is converted into **Mel spectrogram images**.
Mel Spectrogram ↓ Conv2D ↓ Pooling ↓ Conv2D ↓ Global Pooling ↓ Dense ↓ Softmax


---

### 3️⃣ CNN-1D + BiLSTM

Captures **temporal speech patterns**.
Raw Speech ↓ CNN-1D Feature Extraction ↓ BiLSTM Sequence Modeling ↓ Attention Layer ↓ Classifier


---

### 4️⃣ Feature Fusion Model

Combines multiple feature types.
Handcrafted LLD Features + CNN-1D Embeddings + CNN-2D Embeddings ↓ Feature Fusion ↓ Logistic Regression


---

### 5️⃣ Pretrained Speech Representation

Using **self-supervised speech models**.
Raw Speech ↓ Wav2Vec2 Encoder ↓ Speech Embeddings ↓ Classifier


---

## 📊 Evaluation Metrics

The models are evaluated using:

- 📈 Accuracy
- 📊 Precision
- 📉 Recall
- 📌 F1 Score
- 📋 Confusion Matrix
- 🔍 Sensitivity
- 🎯 Specificity

Evaluation uses **speaker-independent cross validation**.

---

## 📈 Experimental Results

The following table summarizes the performance of different models explored during the research.

| Model | Overall Accuracy | AUC | Notes |
|------|------|------|------|
| CNN1D-MFCC (fixed) | ~75–80% | ~0.92 | 39-feature MFCC + temporal CNN |
| CNN2D-MFCC (fixed) | ~68–73% | ~0.87 | Spectrogram image based CNN |
| Wav2Vec2 + XGBoost | 69.4% | 0.785 | Frozen speech encoder |
| Wav2Vec2 + MLP | 67.3% | 0.743 | Frozen speech encoder |
| ResNet18 (Mel Spectrogram) | **84.5%** | **0.940** | Fine-tuned deep CNN |

### Key Observations

- **ResNet18 on Mel Spectrograms achieved the best performance**, indicating that deeper convolutional architectures capture richer speech representations.
- **CNN1D with MFCC features performed competitively**, demonstrating the effectiveness of temporal convolution on speech features.
- **Wav2Vec2 embeddings provided moderate performance**, but freezing the encoder limited full task adaptation.
- Fine-tuning deeper models on spectrogram representations showed the **strongest generalization capability**.

These results indicate that **deep convolutional architectures with spectrogram representations remain highly effective for dysarthric speech classification**, while pretrained speech models require task-specific fine-tuning to reach optimal performance.

---

## 🏥 Clinical Prototype Application

A prototype application is being designed for **hospital-style speech testing**.

Features:

- 🎤 Voice recording interface
- 🤖 AI speech classification
- 🧠 Stroke severity prediction
- 🔄 Model self-learning with doctor feedback

Workflow:
Patient Speech ↓ AI Model Prediction ↓ Doctor Verification ↓ Model Update (Self Training)

---

## 🛠 Technology Stack

### Programming
![Python](https://img.shields.io/badge/Python-Programming-blue?logo=python)

### Deep Learning
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)

### Audio Processing
![Librosa](https://img.shields.io/badge/Librosa-Audio-purple)

### Machine Learning
![ScikitLearn](https://img.shields.io/badge/Scikit--Learn-ML-yellow?logo=scikit-learn)

### Development Tools
![VSCode](https://img.shields.io/badge/VSCode-Editor-blue?logo=visualstudiocode)
![GitHub](https://img.shields.io/badge/GitHub-Repository-black?logo=github)

---

## 📊 Research Contributions

This project explores:

- Raw speech deep learning models
- Feature fusion strategies
- Speaker-independent validation
- AI-based neurological disorder detection

The work contributes toward **AI-assisted stroke diagnosis using speech signals**.

---

## 🚀 Future Work

Planned improvements:

- Transformer-based speech models
- Self-supervised speech learning
- Larger clinical speech datasets
- Real-time hospital screening system
- Mobile diagnostic applications

---

## 👨‍💻 Author

**Kasaraneni venu madhav**  
Computer Science & Engineering Student  

Research Interests:

- Speech Processing
- Machine Learning
- Medical AI
- Deep Learning

---

## ⭐ If you find this research interesting

Please **star ⭐ the repository** to support the project.
