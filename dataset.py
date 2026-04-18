import os
import nibabel as nib
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

class StrokeDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir

        # load file names
        self.image_files = sorted(os.listdir(image_dir))
        self.mask_files = sorted(os.listdir(mask_dir))

        self.data = []
        self.prepare_data()

    def prepare_data(self):
        for img_name, mask_name in zip(self.image_files, self.mask_files):

            img_path = os.path.join(self.image_dir, img_name)
            mask_path = os.path.join(self.mask_dir, mask_name)

            # load MRI and mask
            img = nib.load(img_path).get_fdata()
            mask = nib.load(mask_path).get_fdata()

            # 🔥 handle mismatch in slices
            min_slices = min(img.shape[2], mask.shape[2])

            for i in range(min_slices):

                # keep only slices with lesion
                if np.sum(mask[:, :, i]) > 0:

                    img_slice = img[:, :, i]
                    mask_slice = mask[:, :, i]

                    # resize to 256x256
                    img_slice = cv2.resize(img_slice, (256, 256))
                    mask_slice = cv2.resize(mask_slice, (256, 256))

                    # normalize image (0–1)
                    if np.max(img_slice) > 0:
                        img_slice = img_slice / np.max(img_slice)

                    # 🔥 IMPORTANT: convert mask to binary
                    mask_slice = (mask_slice > 0).astype(np.float32)

                    # store data
                    self.data.append((img_slice, mask_slice))

        print(f"Total slices with lesion: {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, mask = self.data[idx]

        # convert to tensor
        img = torch.tensor(img).unsqueeze(0).float()
        mask = torch.tensor(mask).unsqueeze(0).float()

        return img, mask