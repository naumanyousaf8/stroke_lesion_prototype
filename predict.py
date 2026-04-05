import torch
import nibabel as nib
import numpy as np
import cv2
import matplotlib.pyplot as plt
from models.unet import UNet

# load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

# load one case
img = nib.load("data/images/case_007.nii").get_fdata()
mask = nib.load("data/masks/case_007_mask.nii").get_fdata()

# pick slice with lesion
for i in range(img.shape[2]):
    if np.sum(mask[:,:,i]) > 0:
        slice_idx = i
        break

img_slice = img[:,:,slice_idx]
mask_slice = mask[:,:,slice_idx]

# preprocess
img_resized = cv2.resize(img_slice, (256,256))
img_resized = img_resized / np.max(img_resized)

input_tensor = torch.tensor(img_resized).unsqueeze(0).unsqueeze(0).float().to(device)

# prediction
with torch.no_grad():
    pred = model(input_tensor)

pred = pred.cpu().squeeze().numpy()

# visualization
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img_slice, cmap="gray")
plt.title("MRI")

plt.subplot(1,3,2)
plt.imshow(mask_slice, cmap="gray")
plt.title("Ground Truth")

plt.subplot(1,3,3)
plt.imshow(img_slice, cmap="gray")
plt.imshow(pred, alpha=0.4, cmap="Reds")
plt.title("Prediction")

plt.show()