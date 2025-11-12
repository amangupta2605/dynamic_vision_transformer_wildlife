

!sudo apt-get update -y
!sudo apt-get install python3.7 python3.7-distutils -y
!sudo update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.7 1
!sudo update-alternatives --set python3 /usr/bin/python3.7

!python3 --version

!curl -sS https://bootstrap.pypa.io/pip/3.7/get-pip.py -o get-pip.py
!python3.7 get-pip.py

!python --version

!git lfs install
!git clone https://huggingface.co/datasets/myyyyw/NTLNP

!pip install rarfile

import rarfile
# Extract archives into NTLNP/ directory
rarfile.RarFile('/content/NTLNP/voc_day.rar').extractall('NTLNP/')
rarfile.RarFile('/content/NTLNP/voc_night.rar').extractall('NTLNP/')



!pip install torch==1.8.1 torchvision==0.9.1

import os
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms, datasets
from PIL import Image



import os
import xml.etree.ElementTree as ET
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class NTLNPWildlifeDataset(Dataset):
    def __init__(self, root_day, root_night, transform=None):
        self.images = []
        self.labels = []
        self.transform = transform
        self.classes = set()

        # Parse both day and night
        for root_dir in [root_day, root_night]:
            annot_dir = os.path.join(root_dir, "Annotations")
            img_dir = os.path.join(root_dir, "JPEGImages")

            for xml_file in os.listdir(annot_dir):
                if not xml_file.endswith(".xml"):
                    continue
                xml_path = os.path.join(annot_dir, xml_file)
                tree = ET.parse(xml_path)
                root = tree.getroot()
                for obj in root.findall("object"):
                    label = obj.find("name").text.strip()
                    img_name = root.find("filename").text.strip()
                    img_path = os.path.join(img_dir, img_name)
                    if os.path.exists(img_path):
                        self.images.append(img_path)
                        self.labels.append(label)
                        self.classes.add(label)

        self.classes = sorted(list(self.classes))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.labels = [self.class_to_idx[lbl] for lbl in self.labels]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

root_day = "/content/NTLNP/voc_day"
root_night = "/content/NTLNP/voc_night"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

dataset = NTLNPWildlifeDataset(root_day, root_night, transform=transform)

from torch.utils.data import random_split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

print(f"✅ Dataset loaded: {len(dataset)} images")
print(f"Classes ({len(dataset.classes)}): {dataset.classes}")



# Commented out IPython magic to ensure Python compatibility.
# %cd /content
!git clone https://github.com/blackfeather-wang/Dynamic-Vision-Transformer.git
# %cd Dynamic-Vision-Transformer



import sys
import torch

# Add the Dynamic ViT repo to Python's path
sys.path.append("/content/Dynamic-Vision-Transformer")

# safely import the model
from models.t2t_vit import T2t_vit_12

# Load pretrained model
model = T2t_vit_12(pretrained=True)

# Replace classifier head with 17 output classes
num_classes = 17
in_features = model.head.in_features
model.head = torch.nn.Linear(in_features, num_classes)

# Move to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

print("Dynamic ViT model loaded and ready!")

import numpy as np
import torch.optim as optim
import torch.nn as nn
import os

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

num_epochs = 10
train_losses, val_losses = [], []
train_accs, val_accs = [], []

# Create a directory to save model checkpoints
checkpoint_dir = "model_checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

for epoch in range(num_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(imgs)
        if isinstance(outputs, tuple):  # teacher + student
            outputs = (outputs[0] + outputs[1]) / 2

        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    train_losses.append(running_loss / total)
    train_accs.append(100 * correct / total)

    # Validation
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            if isinstance(outputs, tuple):
                outputs = (outputs[0] + outputs[1]) / 2
            loss = criterion(outputs, labels)
            val_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += imgs.size(0)

    val_losses.append(val_loss / val_total)
    val_accs.append(100 * val_correct / val_total)

    print(f"Epoch {epoch+1:02d}: Train Acc={train_accs[-1]:.2f}% | Val Acc={val_accs[-1]:.2f}%")

    # Save model checkpoint and training results
    checkpoint_path = os.path.join(checkpoint_dir, f"model_epoch_{epoch+1:02d}.pth")
    torch.save({
        'epoch': epoch + 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_losses[-1],
        'val_loss': val_losses[-1],
        'train_acc': train_accs[-1],
        'val_acc': val_accs[-1]
    }, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")

