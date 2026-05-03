# 🧠 Medical AI System for Pneumonia Detection (GPU + Docker)

## 📌 Overview

This project presents an end-to-end Medical AI system for detecting Pneumonia from chest X-ray images using deep learning. The system integrates model training, inference, explainability, GPU acceleration, and containerized deployment into a unified pipeline.

The focus of this project is **system design, implementation, and deployment**, rather than proposing a new algorithm.

---

## 🚀 Key Features

* Deep Learning-based Pneumonia Detection (DenseNet121)
* FastAPI backend for real-time inference
* GPU acceleration using CUDA (PyTorch)
* Dockerized deployment for portability
* Explainability layer using rule-based LLM-style module
* End-to-end pipeline from training → deployment

---

## 🏗️ System Architecture

```
Client (User / Browser)
        ↓
FastAPI Backend
        ↓
PyTorch Model (CUDA GPU)
        ↓
Prediction + Confidence
        ↓
LLM-based Explanation Layer
        ↓
Final Response (JSON)
```

---

## 📊 Dataset

* **Name:** Chest X-ray Pneumonia Dataset
* **Source:** Kaggle
* **Size:** >500MB
* **Link:** https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The dataset contains labeled chest X-ray images categorized into:

* Normal
* Pneumonia

---

## 🧪 Model Training

* **Framework:** PyTorch
* **Platform:** Google Colab (GPU)
* **Architecture:** DenseNet121
* **Task:** Binary Classification (Normal vs Pneumonia)
* **Image Size:** 224 × 224
* **Output:** Trained weights saved as `model.pth`

The model was trained using transfer learning and fine-tuned on the dataset.

---

## 📦 Model Weights

Download the trained model:

https://drive.google.com/uc?id=1j3bL_drcHeCc7ONUdgGLhtsZp-Qdowj1

After downloading, place it inside:

```
model/model.pth
```

---

## ⚙️ Backend API

### 🔹 Health Check

```
GET /
```

### 🔹 Prediction

```
POST /predict/
```

Upload a chest X-ray image to receive prediction results.

---

## 📤 Sample API Response

```json
{
  "prediction": "Pneumonia",
  "confidence": 0.98,
  "explanation": {
    "summary": "The model predicts Pneumonia with high confidence.",
    "risk_level": "High",
    "recommendation": "Immediate medical evaluation is strongly recommended."
  }
}
```

---

## 🤖 Explainability (LLM Integration)

A lightweight rule-based explanation module is integrated to simulate LLM-style reasoning.

It provides:

* Risk level classification
* Human-readable summary
* Medical recommendation

This enhances interpretability of model predictions.

---

## ⚡ GPU / CUDA Support

* GPU-enabled inference using PyTorch
* CUDA integrated inside Docker container
* Verified using:

```
nvidia-smi
```

GPU utilization spikes confirm active GPU computation during inference.

---

## 🐳 Docker Deployment

### 🔹 Build Docker Image

```
docker build -t medical-ai .
```

### 🔹 Run Container (GPU Enabled)

```
docker run -d -p 8000:8000 --gpus all medical-ai
```

### 🔹 Access API

```
http://localhost:8000/docs
```

---

## 📦 DockerHub

After pushing the image:

```
docker pull yourusername/medical-ai
docker run -d -p 8000:8000 --gpus all yourusername/medical-ai
```

---

## 📁 Project Structure

```
medical-ai-system/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── services/
│   └── main.py
│
├── model/
│   └── model.pth
│
├── notebooks/
│   └── pneumonia_training.ipynb
│
├── Dockerfile
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🔄 End-to-End Pipeline

```
Dataset → Training (Colab) → model.pth
        ↓
Loaded in FastAPI backend
        ↓
Served via Docker container
        ↓
GPU-accelerated inference
        ↓
Prediction + Explanation
```

---

## 🔮 Future Work

* Integration with NVIDIA Triton Inference Server
* TensorRT optimization for faster inference
* Frontend UI for user interaction
* Cloud deployment (AWS / GCP)

---

## 🧰 Tech Stack

* Python
* PyTorch
* FastAPI
* Docker
* CUDA
* NVIDIA GPU

---

## 🎯 Conclusion

This project demonstrates a complete ML system lifecycle:

* Model training
* Backend development
* GPU optimization
* Containerized deployment

It serves as a practical implementation of deploying deep learning models in a production-ready environment.

---
