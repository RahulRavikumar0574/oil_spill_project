import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

# ---------------------------
# CONFIGURATION
# ---------------------------
IMAGE_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRAIN_IMG_DIR = "dataset/train/images"
TRAIN_MASK_DIR = "dataset/train/labels"

# ---------------------------
# DATASET CLASS
# ---------------------------
class OilSpillDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(img_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # Try mask with same name
        mask_path = os.path.join(self.mask_dir, img_name)

        # Check extensions if mask not found
        if not os.path.exists(mask_path):
            mask_base, _ = os.path.splitext(img_name)
            if os.path.exists(os.path.join(self.mask_dir, mask_base + ".png")):
                mask_path = os.path.join(self.mask_dir, mask_base + ".png")
            else:
                print(f"[WARNING] Mask not found, using zeros: {img_name}")
                mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        # Read image
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

        # Read mask if not already zeros
        if 'mask' not in locals():
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"[WARNING] Mask not readable, using zeros: {mask_path}")
                mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            else:
                mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE))
                mask = (mask > 127).astype(np.float32)

        # Convert to tensors
        image = transforms.ToTensor()(image)
        mask = torch.tensor(mask).unsqueeze(0)

        return image, mask

# ---------------------------
# U-NET MODEL
# ---------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, n_classes=1):
        super(UNet, self).__init__()
        self.enc1 = DoubleConv(3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(128, 256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec2 = DoubleConv(256, 128)

        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec1 = DoubleConv(128, 64)

        self.output = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        b = self.bottleneck(p2)

        u2 = self.upconv2(b)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.upconv1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return torch.sigmoid(self.output(d1))

# ---------------------------
# TRAINING FUNCTION
# ---------------------------
def train():
    dataset = OilSpillDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = UNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for images, masks in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            images, masks = images.to(DEVICE), masks.to(DEVICE)

            preds = model(images)
            loss = criterion(preds, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} Loss: {total_loss / len(loader):.4f}")

    torch.save(model.state_dict(), "unet_model.pth")
    print("Model saved to unet_model.pth")

if __name__ == "__main__":
    train()






