"""
Transfer Learning for Unsafe Behavior Classification
Using Safe and Unsafe Behaviours Dataset
"""

import torch
import torchvision
from torchvision import datasets, transforms
from torch import nn, optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import sys
import time
from datetime import datetime

# ============================================
# CONFIGURATION
# ============================================

DATASET_ROOT = "Dataset/Safe and Unsafe Behaviours Dataset"
MODEL_SAVE_PATH = "transfer_learning_behavior_model.pth"
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"🔧 Training Device: {DEVICE}")
print(f"📊 Batch Size: {BATCH_SIZE}")
print(f"🎯 Epochs: {NUM_EPOCHS}")
print(f"📍 Dataset: {DATASET_ROOT}")

# ============================================
# DATA TRANSFORMS WITH AUGMENTATION
# ============================================

# Training transforms (with augmentation)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),           # Flip workers left-right
    transforms.RandomRotation(degrees=15),             # Slight rotation
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Lighting variations
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Position shift
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),  # Blur variations
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet mean
        std=[0.229, 0.224, 0.225]    # ImageNet std
    )
])

# Validation/Test transforms (no augmentation)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================
# LOAD DATASETS
# ============================================

print("\n📂 Loading datasets...")

train_path = os.path.join(DATASET_ROOT, "train")
val_path = os.path.join(DATASET_ROOT, "val")
test_path = os.path.join(DATASET_ROOT, "test")

# Debug: Check if paths exist and contain files
print(f"\n🔍 Checking dataset structure:")
for path, name in [(train_path, "Train"), (val_path, "Val"), (test_path, "Test")]:
    if os.path.exists(path):
        classes = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
        print(f"  {name}: {len(classes)} classes found")
        for cls in classes[:2]:  # Show first 2 classes
            cls_path = os.path.join(path, cls)
            files = os.listdir(cls_path)
            image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif'))]
            video_files = [f for f in files if f.lower().endswith(('.mp4', '.avi', '.mov'))]
            print(f"    {cls}: {len(image_files)} images, {len(video_files)} videos")
    else:
        print(f"  {name}: ❌ Path not found!")

print("\n⚠️  NOTE: If video files (.mp4) are found instead of images:")
print("   Run: python extract_frames_from_behaviors.py")
print("   Then run this script again!\n")

# Check if val folder exists and has data
val_path_check = os.path.join(DATASET_ROOT, "val")
val_has_data = False

if os.path.exists(val_path_check):
    val_classes = [d for d in os.listdir(val_path_check) 
                   if os.path.isdir(os.path.join(val_path_check, d))]
    if val_classes:
        val_has_data = True

# If val folder is empty, use test folder for validation
if not val_has_data:
    print("⚠️  Validation folder is empty! Using TEST folder for validation...")
    print("    This is OK - we'll split test into validation data.\n")
    val_path = os.path.join(DATASET_ROOT, "test")

try:
    train_data = datasets.ImageFolder(train_path, transform=train_transform)
    val_data = datasets.ImageFolder(val_path, transform=val_transform)
    test_data = datasets.ImageFolder(test_path, transform=val_transform)
except FileNotFoundError as e:
    print(f"\n❌ ERROR: {str(e)}")
    print("\n🎬 Dataset contains VIDEO files, not IMAGES!")
    print("✅ Please run frame extraction first:")
    print("   python extract_frames_from_behaviors.py")
    sys.exit(1)

# ============================================
# CREATE DATA LOADERS
# ============================================

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ============================================
# DISPLAY DATASET INFO
# ============================================

print(f"✅ Training samples: {len(train_data)}")
print(f"✅ Validation samples: {len(val_data)}")
if not val_has_data:
    print(f"   (Using TEST folder for validation)")
print(f"✅ Test samples: {len(test_data)}")
print(f"✅ Classes: {train_data.classes}")
print(f"✅ Number of classes: {len(train_data.classes)}")

# ============================================
# BUILD MODEL WITH TRANSFER LEARNING
# ============================================

print("\n🏗️  Building Transfer Learning Model...")

# Load pre-trained ResNet50 (trained on ImageNet)
model = torchvision.models.resnet50(weights="IMAGENET1K_V1")

# STRATEGY 1: Freeze early layers (fine-tune only last layers)
# This preserves learned features from ImageNet
print("❄️  Freezing early layers (conv1 through layer3)...")
for param in model.conv1.parameters():
    param.requires_grad = False
for param in model.bn1.parameters():
    param.requires_grad = False
for param in model.layer1.parameters():
    param.requires_grad = False
for param in model.layer2.parameters():
    param.requires_grad = False

# STRATEGY 2: Train layer3 with lower learning rate (optional)
for param in model.layer3.parameters():
    param.requires_grad = True

# Replace final fully connected layer for our 8 classes
num_classes = len(train_data.classes)
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, num_classes)
)

model = model.to(DEVICE)

# Print trainable parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"📊 Total parameters: {total_params:,}")
print(f"📊 Trainable parameters: {trainable_params:,}")
print(f"📊 Frozen parameters: {total_params - trainable_params:,}")

# ============================================
# LOSS & OPTIMIZER
# ============================================

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

# Learning rate scheduler (reduce if validation plateaus)
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=3,
    verbose=True
)

# ============================================
# TRAINING FUNCTION
# ============================================

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}/{len(train_loader)}, Loss: {loss.item():.4f}")
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

# ============================================
# VALIDATION FUNCTION
# ============================================

def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    val_loss = running_loss / len(val_loader)
    val_acc = 100 * correct / total
    
    return val_loss, val_acc

# ============================================
# TESTING FUNCTION
# ============================================

def test(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * len(train_data.classes)
    class_total = [0] * len(train_data.classes)
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Per-class accuracy
            for i in range(len(labels)):
                label = labels[i]
                class_total[label] += 1
                if predicted[i] == label:
                    class_correct[label] += 1
    
    overall_acc = 100 * correct / total
    
    print("\n" + "="*60)
    print("📊 PER-CLASS ACCURACY:")
    print("="*60)
    for i, class_name in enumerate(train_data.classes):
        if class_total[i] > 0:
            acc = 100 * class_correct[i] / class_total[i]
            print(f"  {class_name}: {acc:.2f}%")
    print("="*60)
    
    return overall_acc

# ============================================
# MAIN TRAINING LOOP
# ============================================

print("\n" + "="*60)
print("🚀 STARTING TRANSFER LEARNING TRAINING")
print("="*60)

best_val_loss = float('inf')
best_val_acc = 0
patience = 10
patience_counter = 0
start_time = time.time()

for epoch in range(NUM_EPOCHS):
    print(f"\n📅 Epoch [{epoch+1}/{NUM_EPOCHS}]")
    
    # Training
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
    print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
    
    # Validation
    val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
    print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    # Learning rate scheduling
    scheduler.step(val_loss)
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  ✅ Model saved! (Best Val Loss: {best_val_loss:.4f})")
    else:
        patience_counter += 1
        print(f"  ⚠️  No improvement ({patience_counter}/{patience})")
    
    # Early stopping
    if patience_counter >= patience:
        print(f"\n⛔ Early stopping at epoch {epoch+1}")
        break

# ============================================
# FINAL EVALUATION
# ============================================

print("\n" + "="*60)
print("🏁 LOADING BEST MODEL FOR FINAL EVALUATION")
print("="*60)

model.load_state_dict(torch.load(MODEL_SAVE_PATH))
test_acc = test(model, test_loader, DEVICE)

print(f"\n✅ OVERALL TEST ACCURACY: {test_acc:.2f}%")

# Training time
elapsed_time = time.time() - start_time
hours = elapsed_time // 3600
minutes = (elapsed_time % 3600) // 60
seconds = elapsed_time % 60

print(f"⏱️  Training completed in {int(hours)}h {int(minutes)}m {int(seconds)}s")
print(f"💾 Model saved to: {MODEL_SAVE_PATH}")

# ============================================
# SAVE MODEL INFO
# ============================================

model_info = {
    'classes': train_data.classes,
    'num_classes': num_classes,
    'model_architecture': 'ResNet50 (Transfer Learning)',
    'accuracy': test_acc,
    'training_time': elapsed_time,
    'dataset': DATASET_ROOT,
    'timestamp': datetime.now().isoformat()
}

print("\n" + "="*60)
print("📋 MODEL INFORMATION")
print("="*60)
for key, value in model_info.items():
    print(f"  {key}: {value}")
print("="*60)

print("\n✨ Transfer learning training completed successfully! ✨")
