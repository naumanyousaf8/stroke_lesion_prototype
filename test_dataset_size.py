from dataset import StrokeDataset

# Load dataset
dataset = StrokeDataset("data/images", "data/masks")

# Print total samples (slices with lesion)
print("Total slices with lesion:", len(dataset))

# Check one sample
img, mask = dataset[0]

print("Image shape:", img.shape)
print("Mask shape:", mask.shape)