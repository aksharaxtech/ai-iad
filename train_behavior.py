import torch
import torchvision
from torchvision import datasets, transforms
from torch import nn, optim
from torch.utils.data import DataLoader
import os

# 🔍 Debug (optional but useful)
print("Current Directory:", os.getcwd())

# ✅ Transform (slightly improved)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ✅ UPDATED PATHS (IMPORTANT)
train_path = "dataset/behaviour_frames/train"
val_path = "dataset/behaviour_frames/test"

# ✅ Load dataset
train_data = datasets.ImageFolder(train_path, transform=transform)
val_data = datasets.ImageFolder(val_path, transform=transform)

# 🔍 Print class names (for verification)
print("Classes:", train_data.classes)
 
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
val_loader = DataLoader(val_data, batch_size=16)

# ✅ Model (pretrained)
model = torchvision.models.resnet18(weights="IMAGENET1K_V1")

# Modify final layer (8 classes)
model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))

# ✅ Device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model.to(device)

# ✅ Loss & optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================
# 🔥 TRAINING LOOP
# =========================
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# =========================
# 🔥 VALIDATION
# =========================
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Validation Accuracy: {accuracy:.2f}%")

# =========================
# 💾 SAVE MODEL
# =========================
torch.save(model.state_dict(), "behavior_model.pth")

print("✅ Model training completed and saved!")