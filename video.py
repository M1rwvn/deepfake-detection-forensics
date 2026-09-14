import cv2
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

# Configuration
MODEL_PATH = "best_deepfake_detector.pth"
VIDEO_PATH = "test_video.mp4"
LABELS = ["Real", "Fake"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load and prepare the model
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Transform (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],  # ImageNet mean
                         std=[0.229, 0.224, 0.225])   # ImageNet std
])

# Open video file
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Error opening video file.")
    exit()

# Frame processing
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to PIL and apply transforms
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()

    label = f"{LABELS[predicted_class]} ({confidence * 100:.1f}%)"
    color = (0, 255, 0) if predicted_class == 0 else (0, 0, 255)

    # Display label on frame
    cv2.putText(frame, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("🎬 Deepfake Video Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
