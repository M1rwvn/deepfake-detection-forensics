import torch
import torch.nn as nn
from torchvision import transforms
import cv2
import os
from PIL import Image
import numpy as np
import argparse
import sys
import csv

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # First Convolutional Layer
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Second Convolutional Layer
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Third Convolutional Layer
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Fourth Convolutional Layer
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # Fully Connected Layers
        self.fc = nn.Sequential(
            nn.Linear(256 * 14 * 14, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN()
    model.load_state_dict(torch.load(r"E:\NMU ML P\deep fake p\Video\model.pth", map_location=device))
    model.eval()
    return model.to(device)

def preprocess_frame(frame):
    # Convert frame to PIL Image
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    
    # Apply transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return transform(pil_image)

def preprocess_batch(frames):
    # Process each frame in the batch
    processed_frames = []
    for frame in frames:
        processed_frames.append(preprocess_frame(frame))
    # Stack all frames into a single tensor
    return torch.stack(processed_frames)

def test_video(video_path, frame_interval=5, batch_size=16, save_csv=False):
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model()
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file")
        return
    
    print(f"\nAnalyzing video: {os.path.basename(video_path)}")
    
    frame_count = 0
    frames = []
    frame_indices = []
    results = []
    fake_count = 0
    total_frames = 0
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        # Process every 5th frame
        if frame_count % frame_interval == 0:
            frames.append(frame)
            frame_indices.append(frame_count)
            if len(frames) == batch_size:
                # Preprocess frames
                input_tensor = preprocess_batch(frames).to(device)
                
                # Get prediction
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    confs, preds = torch.max(probabilities, 1)
                    
                    for idx, (pred, conf, probs) in enumerate(zip(preds, confs, probabilities)):
                        label = 'FAKE' if pred.item() == 1 else 'REAL'
                        if pred.item() == 1:
                            fake_count += 1
                        total_frames += 1
                        results.append({
                            'frame_index': frame_indices[idx],
                            'prediction': label,
                            'confidence': conf.item(),
                            'real_prob': probs[0].item(),
                            'fake_prob': probs[1].item()
                        })
                        print(f"Frame {frame_indices[idx]}: {label} (Confidence: {conf.item():.2%}, Real: {probs[0].item():.2%}, Fake: {probs[1].item():.2%})")
                frames = []
                frame_indices = []
        
        frame_count += 1
    
    # Process remaining frames
    if frames:
        input_tensor = preprocess_batch(frames).to(device)
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confs, preds = torch.max(probabilities, 1)
            
            for idx, (pred, conf, probs) in enumerate(zip(preds, confs, probabilities)):
                label = 'FAKE' if pred.item() == 1 else 'REAL'
                if pred.item() == 1:
                    fake_count += 1
                total_frames += 1
                results.append({
                    'frame_index': frame_indices[idx],
                    'prediction': label,
                    'confidence': conf.item(),
                    'real_prob': probs[0].item(),
                    'fake_prob': probs[1].item()
                })
                print(f"Frame {frame_indices[idx]}: {label} (Confidence: {conf.item():.2%}, Real: {probs[0].item():.2%}, Fake: {probs[1].item():.2%})")
    
    cap.release()
    
    # Calculate results
    fake_percentage = (fake_count / total_frames) * 100 if total_frames > 0 else 0
    avg_real_conf = np.mean([r['real_prob'] for r in results]) if results else 0
    avg_fake_conf = np.mean([r['fake_prob'] for r in results]) if results else 0
    
    print("\nResults:")
    print(f"Total frames analyzed: {total_frames}")
    print(f"Frames predicted as fake: {fake_count}")
    print(f"Percentage of frames predicted as fake: {fake_percentage:.2f}%")
    print(f"Average confidence (REAL): {avg_real_conf:.2%}")
    print(f"Average confidence (FAKE): {avg_fake_conf:.2%}")
    
    # Final prediction
    if fake_percentage > 50:
        print("\nPrediction: FAKE VIDEO")
    else:
        print("\nPrediction: REAL VIDEO")
    
    if save_csv:
        csv_path = os.path.splitext(video_path)[0] + "_frame_predictions.csv"
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['frame_index', 'prediction', 'confidence', 'real_prob', 'fake_prob'])
            writer.writeheader()
            for row in results:
                writer.writerow(row)
        print(f"Per-frame results saved to {csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a video for deepfake detection.')
    parser.add_argument('--video', type=str, default=r"E:\NMU ML P\deep fake p\Video\Dataset\real\01__talking_against_wall.mp4", help='Path to the video file')
    parser.add_argument('--interval', type=int, default=5, help='Frame interval for sampling')
    parser.add_argument('--batch', type=int, default=16, help='Batch size for inference')
    parser.add_argument('--save_csv', action='store_true', help='Save per-frame results to CSV')
    args = parser.parse_args()
    test_video(args.video, frame_interval=args.interval, batch_size=args.batch, save_csv=args.save_csv)
