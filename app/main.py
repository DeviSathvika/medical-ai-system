from fastapi import FastAPI
from app.api.endpoints import predict, health

app = FastAPI()

app.include_router(predict.router, prefix="/predict")
app.include_router(health.router, prefix="/health")

@app.get("/")
def root():
    return {"message": "Medical AI API running"}