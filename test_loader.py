from dataset import StrokeDataset

dataset = StrokeDataset("data/images", "data/masks")

print("Total samples:", len(dataset))

img, mask = dataset[0]

print("Image shape:", img.shape)
print("Mask shape:", mask.shape)