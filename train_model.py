import os
import pydicom
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import timm


# -----------------------------
# Dataset
# -----------------------------
class DicomDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)

        # Ensure dataset is not empty
        if len(self.data) == 0:
            raise ValueError(f"CSV file {csv_file} is empty!")

        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        dcm_path = self.data.iloc[idx, 0]  # image path
        label = int(self.data.iloc[idx, 1])  # label

        # Load DICOM
        try:
            dcm = pydicom.dcmread(dcm_path)
            img = dcm.pixel_array.astype(np.float32)

            # Normalize to [0,255]
            img = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-5)
            img = (img * 255).astype(np.uint8)

            # Convert grayscale → RGB
            img = np.stack([img] * 3, axis=-1)

            img = Image.fromarray(img)

        except Exception as e:
            raise RuntimeError(f"Error loading DICOM {dcm_path}: {e}")

        if self.transform:
            img = self.transform(img)

        return img, label


# -----------------------------
# Model
# -----------------------------
def get_model(num_classes):
    model = timm.create_model("resnet18", pretrained=True)
    in_features = model.get_classifier().in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# -----------------------------
# Training
# -----------------------------
def train_model(csv_file, save_path="brain_model.pth", epochs=10, batch_size=8, lr=1e-4, val_split=0.2):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset + Loader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = DicomDataset(csv_file, transform=transform)

    # Train/Val split
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Check classes
    num_classes = int(dataset.data.iloc[:, 1].nunique())
    if num_classes < 2:
        raise ValueError(f"Dataset only has {num_classes} class(es). Need at least 2.")

    print(f"Detected {num_classes} classes")

    # Model
    model = get_model(num_classes)
    model = model.to(device)

    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Training loop
    for epoch in range(epochs):
        # ---------------- Train ----------------
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # ✅ Prediction
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / len(train_loader)
        train_acc = 100 * correct / total

        # ---------------- Validation ----------------
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total

        print(
            f"Epoch [{epoch+1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%"
        )

    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model saved to {save_path}")


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    train_model(
        csv_file=r"F:\brain\dataset\dataset_labels.csv",
        save_path=r"F:\brain\artifacts\brain_model.pth",
        epochs=20
    )
