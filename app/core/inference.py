import torch
from torchvision import transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict_image(model, image_file):
    try:
        image = Image.open(image_file).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)

        model.to(device)
        model.eval()

        with torch.no_grad():
            output = model(image)
            probs = torch.softmax(output, dim=1)
            confidence, pred = torch.max(probs, 1)

        classes = ["Normal", "Pneumonia"]

        return {
            "prediction": classes[pred.item()],
            "confidence": float(confidence.item())
        }

    except Exception as e:
        return {"error": str(e)}