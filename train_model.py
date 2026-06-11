import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import os
from model import CNN   # ✅ FIXED IMPORT

# Transform
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48,48)),
    transforms.ToTensor()
])

# Dataset path
train_data = datasets.ImageFolder("data/FER-2013/train", transform=transform)
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

def train():
    model = CNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(3):
        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/emotion_model.pth")
    print("✅ Model saved!")

# ✅ THIS LINE PREVENTS AUTO TRAINING
if __name__ == "__main__":
    train()