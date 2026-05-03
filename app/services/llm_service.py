def generate_explanation(prediction, confidence):
    if prediction == "Pneumonia":
        if confidence > 0.9:
            risk = "High"
            recommendation = "Immediate medical evaluation is strongly recommended."
        else:
            risk = "Medium"
            recommendation = "Consult a healthcare professional for confirmation."
    else:
        if confidence > 0.9:
            risk = "Low"
            recommendation = "No immediate concerns detected."
        else:
            risk = "Medium"
            recommendation = "If symptoms exist, consider medical advice."

    return {
        "summary": f"The model predicts {prediction} with {round(confidence, 2)} confidence.",
        "risk_level": risk,
        "recommendation": recommendation
    }