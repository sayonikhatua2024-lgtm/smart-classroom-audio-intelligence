# 🎧 Smart Classroom Audio Intelligence

An AI-powered classroom audio event recognition system capable of identifying classroom and environmental sounds in real-time using transfer learning and machine learning.

## 🚀 Project Overview

Smart Classroom Audio Intelligence is designed to recognize common classroom and environmental audio events such as:

- Keyboard Typing
- Footsteps
- Clapping
- Coughing
- Sneezing
- Breathing
- Door Knock
- Clock Tick
- Vacuum Cleaner
- Washing Machine

The system extracts high-level audio embeddings using Google's YAMNet model and performs classification using XGBoost.

---

## 🛠 Tech Stack

- Python
- TensorFlow
- TensorFlow Hub
- YAMNet
- Librosa
- XGBoost
- Scikit-learn
- NumPy
- Matplotlib

---

## 📂 Dataset

Dataset used:

**ESC-50 Environmental Sound Classification Dataset**

- Total samples used: **400**
- Number of classes: **10**
- Samples per class: **40**

---

## 🧠 Methodology

### 1. Audio Loading
Audio files are loaded and resampled to 16kHz using Librosa.

### 2. Feature Extraction
Pretrained **YAMNet embeddings (1024 dimensions)** are extracted from audio samples.

### 3. Label Encoding
Class labels are converted into numerical format using LabelEncoder.

### 4. Model Training
Several models were evaluated:

| Model | Accuracy |
|-------|----------|
| SVM | 87.5% |
| Random Forest | 85.0% |
| Optimized SVM | 88.75% |
| XGBoost | **91.25%** |

Final model selected:

✅ **XGBoost Classifier**

---

## 📊 Results

### Final Accuracy

# **91.25%**

The XGBoost model achieved the best performance among all tested classifiers.

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

---

## 💡 Key Features

- Transfer Learning using YAMNet
- 1024-dimensional audio embeddings
- Multi-class audio classification
- High accuracy with lightweight inference
- Deployment-ready model files

---

## 📁 Repository Structure

```text
smart-classroom-audio-intelligence/
│
├── Smart_Classroom_Audio_Intelligence_2_0.ipynb
├── smart_classroom_audio_model.pkl
├── label_encoder.pkl
├── confusion_matrix.png
└── README.md
```

---

## 🔮 Future Improvements

- Real-time microphone audio prediction
- Classroom activity analytics dashboard
- Streamlit web application deployment
- Edge deployment on Raspberry Pi
- Classroom attendance estimation through audio events

---

## 👩‍💻 Author

**Sayoni Khatua**

B.Tech CSE (Data Science)  
Machine Learning | AI | Data Analytics

GitHub:
https://github.com/sayonikhatua2024-lgtm
