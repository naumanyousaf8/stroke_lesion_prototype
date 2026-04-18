import torch
import nibabel as nib
import numpy as np
import cv2
import matplotlib.pyplot as plt
from models.unet import UNet

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load model
model = UNet().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# load sample case
img = nib.load("data/images/case_001.nii").get_fdata()
mask = nib.load("data/masks/case_001_mask.nii").get_fdata()

# 🔥 find BEST slice (largest lesion)
max_pixels = 0
slice_idx = 0

for i in range(mask.shape[2]):
    pixels = np.sum(mask[:, :, i])
    if pixels > max_pixels:
        max_pixels = pixels
        slice_idx = i

img_slice = img[:, :, slice_idx]
mask_slice = mask[:, :, slice_idx]

# preprocess
img_resized = cv2.resize(img_slice, (256, 256))

if np.max(img_resized) > 0:
    img_resized = img_resized / np.max(img_resized)

input_tensor = torch.tensor(img_resized).unsqueeze(0).unsqueeze(0).float().to(device)

# prediction
with torch.no_grad():
    pred = model(input_tensor)

pred = pred.cpu().squeeze().numpy()

# 🔥 lower threshold for better visualization
pred_binary = (pred > 0.3).astype(np.float32)

# prepare mask
mask_resized = cv2.resize(mask_slice, (256, 256))
mask_resized = (mask_resized > 0).astype(np.float32)

# Dice score
dice = (2 * np.sum(pred_binary * mask_resized)) / (np.sum(pred_binary) + np.sum(mask_resized) + 1e-5)

# visualization
plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(img_slice, cmap="gray")
plt.title("MRI")

plt.subplot(1,3,2)
plt.imshow(mask_slice, cmap="gray")
plt.title("Ground Truth")

plt.subplot(1,3,3)
plt.imshow(img_slice, cmap="gray")
plt.imshow(pred_binary, alpha=0.4, cmap="Reds")
plt.title(f"Prediction (Dice: {dice:.2f})")

plt.show()