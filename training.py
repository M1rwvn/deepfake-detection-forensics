import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

def main():
    # Configuration
    DATA_DIR = r"E:\Nproject\dataset"
    BATCH_SIZE = 32
    NUM_EPOCHS = 10
    LEARNING_RATE = 0.001
    VALID_SPLIT = 0.2
    MODEL_PATH = r"E:\Nproject\model_weights.pth"

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    if torch.cuda.is_available():
        print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ No GPU available, using CPU instead")

    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    # Dataset loading
    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
    val_size = int(VALID_SPLIT * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Data loaders (reduced num_workers if still having issues)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                            pin_memory=True, num_workers=0)  # Changed to 0 for Windows
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                          pin_memory=True, num_workers=0)    # Changed to 0 for Windows

    # Model setup
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training function
    def train_one_epoch(epoch):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        
        for images, labels in loop:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        return running_loss / len(train_loader)

    # Validation function
    def validate():
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

    # Main training loop
    best_val_acc = 0.0
    for epoch in range(NUM_EPOCHS):
        train_loss = train_one_epoch(epoch)
        val_acc = validate()
        print(f"✅ Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Val Accuracy = {val_acc:.2%}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"📦 Best model saved with accuracy: {val_acc:.2%}")

    print("✅ Training complete!")
    torch.cuda.empty_cache()

if __name__ == '__main__':
    main()