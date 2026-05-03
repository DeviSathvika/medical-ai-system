from fastapi import APIRouter, UploadFile, File
from app.core.model_loader import load_model
from app.core.inference import predict_image
from app.services.llm_service import generate_explanation

router = APIRouter()

# Load model once
model = load_model()

@router.post("/predict/")
async def predict(file: UploadFile = File(...)):
    result = predict_image(model, file.file)

    # If inference failed
    if "error" in result:
        return result

    # Add explanation layer
    explanation = generate_explanation(
        result["prediction"],
        result["confidence"]
    )

    return {
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "explanation": explanation
    }