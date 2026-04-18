from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import nibabel as nib


def load_nii(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"NIfTI file not found: {path}")
    return nib.load(str(path)).get_fdata()


def pick_slice(volume, requested_idx: int) -> int:
    if requested_idx >= 0:
        return min(requested_idx, volume.shape[2] - 1)
    return volume.shape[2] // 2


def main():
    parser = argparse.ArgumentParser(description="Preview one MRI and mask slice.")
    parser.add_argument("--image", type=str, default="data/images/case_009.nii")
    parser.add_argument("--mask", type=str, default="data/masks/case_009_mask.nii")
    parser.add_argument("--slice", type=int, default=-1, help="Slice index. -1 uses middle.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    image_path = (root / args.image).resolve() if not Path(args.image).is_absolute() else Path(args.image)
    mask_path = (root / args.mask).resolve() if not Path(args.mask).is_absolute() else Path(args.mask)

    image_data = load_nii(image_path)
    mask_data = load_nii(mask_path)
    slice_idx = pick_slice(image_data, args.slice)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(image_data[:, :, slice_idx], cmap="gray")
    plt.title(f"Image (slice {slice_idx})")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(mask_data[:, :, slice_idx], cmap="gray")
    plt.title(f"Mask (slice {slice_idx})")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()