FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y python3 python3-pip

COPY . .

RUN pip3 install --no-cache-dir -r requirements.txt

# Install GPU PyTorch
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121

CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]