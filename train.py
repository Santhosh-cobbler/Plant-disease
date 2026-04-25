"""
Plant Disease Classifier — Transfer Learning with MobileNetV2
=============================================================
WHY MobileNetV2?
  - Pretrained on ImageNet (already knows edges, textures, shapes)
  - Lightweight — trains fast even on CPU
  - We only retrain the final layer → saves 90% of training time

FLOW:
  Raw Images → Transforms → Pretrained MobileNetV2 → Custom Head (3 classes) → Train → Save
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import os
import json

# ─────────────────────────────────────────────
# 1. CONFIG
# ─────────────────────────────────────────────
# Change these paths to your dataset location
DATASET_DIR = "./dataset"          # root folder with train/test/val subfolders
MODEL_SAVE_PATH = "./model.pth"
CLASSES_SAVE_PATH = "./classes.json"

# Pick exactly 3 classes from the dataset folders
# These must match folder names exactly
SELECTED_CLASSES = [
    "Tomato__Early_blight",
    "Tomato_healthy",
    "Potato___Early_blight"
]

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
IMG_SIZE = 224          # MobileNetV2 expects 224x224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Training on: {DEVICE}")

# ─────────────────────────────────────────────
# 2. TRANSFORMS
# WHY: Neural nets need fixed-size tensors, not raw PIL images
#      Augmentation (flip, rotate) = artificial data diversity
# ─────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),       # augmentation
    transforms.RandomRotation(15),           # augmentation
    transforms.ColorJitter(brightness=0.2),  # augmentation
    transforms.ToTensor(),
    # Normalize with ImageNet mean/std — because our pretrained model was trained on these values
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ─────────────────────────────────────────────
# 3. DATASET LOADING — Only 3 Classes
# WHY Subset: We don't want all 15 classes, only our 3
# ─────────────────────────────────────────────
def load_filtered_dataset(split, transform):
    """Load dataset but filter to only selected 3 classes."""
    full_dataset = datasets.ImageFolder(
        root=os.path.join(DATASET_DIR, split),
        transform=transform
    )

    # Get indices where class name is in our selected list
    selected_indices = [
        i for i, (_, label) in enumerate(full_dataset.samples)
        if full_dataset.classes[label] in SELECTED_CLASSES
    ]

    # Remap labels to 0, 1, 2
    class_to_new_label = {cls: i for i, cls in enumerate(SELECTED_CLASSES)}

    subset = Subset(full_dataset, selected_indices)

    # Override labels in the subset
    # We need a wrapper to remap labels
    return subset, full_dataset.classes, class_to_new_label


class RemappedDataset(torch.utils.data.Dataset):
    """Wrapper to remap class labels to 0,1,2 for our 3 selected classes."""
    def __init__(self, subset, original_classes, class_to_new_label):
        self.subset = subset
        self.original_classes = original_classes
        self.class_to_new_label = class_to_new_label

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, original_label = self.subset[idx]
        class_name = self.original_classes[original_label]
        new_label = self.class_to_new_label[class_name]
        return img, new_label


# Load train and val splits
train_subset, orig_classes, label_map = load_filtered_dataset("train", train_transform)
val_subset, _, _ = load_filtered_dataset("validation", val_transform)

train_dataset = RemappedDataset(train_subset, orig_classes, label_map)
val_dataset = RemappedDataset(val_subset, orig_classes, label_map)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

# Save class mapping for Flask to use later
with open(CLASSES_SAVE_PATH, "w") as f:
    json.dump({v: k for k, v in label_map.items()}, f)
print(f"Class mapping saved to {CLASSES_SAVE_PATH}")

# ─────────────────────────────────────────────
# 4. MODEL — MobileNetV2 with Custom Head
# WHY Transfer Learning:
#   - Pretrained weights already encode texture/edge/shape features
#   - We freeze all layers EXCEPT the final classifier
#   - Final layer changed from 1000 classes → 3 classes
# ─────────────────────────────────────────────
model = models.mobilenet_v2(pretrained=True)

# Freeze all layers — don't update their weights during backprop
for param in model.parameters():
    param.requires_grad = False

# Replace final classifier with our 3-class head
# Only THIS layer will be trained
model.classifier[1] = nn.Linear(model.last_channel, len(SELECTED_CLASSES))

model = model.to(DEVICE)

# ─────────────────────────────────────────────
# 5. LOSS + OPTIMIZER
# WHY CrossEntropyLoss: Standard for multi-class classification
# WHY Adam: Adaptive learning rate — works well without tuning
# ─────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LEARNING_RATE)

# ─────────────────────────────────────────────
# 6. TRAINING LOOP
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()          # Reset gradients
        outputs = model(images)        # Forward pass
        loss = criterion(outputs, labels)  # Compute loss
        loss.backward()                # Backprop — compute gradients
        optimizer.step()               # Update weights

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), 100. * correct / total


def validate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():   # No gradient calculation needed for validation
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), 100. * correct / total


# ─────────────────────────────────────────────
# 7. RUN TRAINING
# ─────────────────────────────────────────────
best_val_acc = 0.0

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
    val_loss, val_acc = validate(model, val_loader, criterion)

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"  ✓ Best model saved (Val Acc: {val_acc:.2f}%)")

print(f"\nTraining complete. Best Val Accuracy: {best_val_acc:.2f}%")
print(f"Model saved to: {MODEL_SAVE_PATH}")