import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import os

# Configuration
MODEL_PATH = r"E:\NMU ML P\deep fake p\photo\model_weights.pth"  # Must be .pth file, not .py
LABELS = ["Fake", "Real"]  # SWAPPED ORDER  # 👈 Changed here
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict_image(image_path):
    if not os.path.exists(image_path):
        print("❌ Image file not found.")
        return

    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()

    print(f"🔍 Prediction: {LABELS[predicted_class]} ({confidence * 100:.2f}%)")

# Example usage
predict_image(r"E:\NMU ML P\deep fake p\photo\dataset\hard_67_0001.jpg")