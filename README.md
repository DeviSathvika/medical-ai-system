# 🧠 Medical AI System (Pneumonia Detection)

## Overview
This project is a GPU-accelerated medical AI system that detects Pneumonia from chest X-ray images using deep learning.

## Features
- Deep learning model (DenseNet121)
- FastAPI backend
- Dockerized deployment
- GPU acceleration (CUDA)
- Prediction explanation layer

## Architecture
Client → FastAPI → PyTorch Model (CUDA GPU) → Response

## Run with Docker
```bash
docker build -t medical-ai .
docker run -d -p 8000:8000 --gpus all medical-ai