import torch
from torch.utils.data import DataLoader
from dataset import StrokeDataset
from models.unet import UNet
from utils import dice_loss, dice_score
from tqdm import tqdm

# Paths
image_dir = "data/images"
mask_dir = "data/masks"

# Dataset
dataset = StrokeDataset(image_dir, mask_dir)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model
model = UNet().to(device)

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 20

for epoch in range(epochs):
    model.train()
    total_loss = 0
    total_dice = 0   # ✅ HERE

    for imgs, masks in loader:

        imgs = imgs.to(device)
        masks = masks.to(device)

        preds = model(imgs)

        loss = dice_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # ✅ THIS IS THE CODE YOU ASKED ABOUT
        dice = dice_score(preds, masks)
        total_dice += dice.item()

    # ✅ PRINT AFTER LOOP
    print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}, Dice: {total_dice/len(loader):.4f}")
# Save model
torch.save(model.state_dict(), "model.pth")

print("Training complete. Model saved!")