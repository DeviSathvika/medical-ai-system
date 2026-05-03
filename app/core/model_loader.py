import torch
from torchvision import models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    # ✅ USE DENSENET (NOT RESNET)
    model = models.densenet121(weights=None)

    # Adjust classifier for 2 classes
    model.classifier = torch.nn.Linear(model.classifier.in_features, 2)

    # Load weights
    model.load_state_dict(
        torch.load("model/model.pth", map_location=device)
    )

    model.to(device)
    model.eval()

    print("🔥 Model loaded on:", device)

    return model