import nibabel as nib
import matplotlib.pyplot as plt

img = nib.load("data/images/case_003.nii").get_fdata()
mask = nib.load("data/masks/case_003_mask.nii").get_fdata()

# pick a middle slice
slice_idx = img.shape[2] // 2

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img[:,:,slice_idx], cmap='gray')
plt.title("MRI")

plt.subplot(1,2,2)
plt.imshow(mask[:,:,slice_idx], cmap='gray')
plt.title("Mask")

plt.show()