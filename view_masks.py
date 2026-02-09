"""
Visualize segmentation masks overlaid on images.
"""

import numpy as np
import cv2
from pathlib import Path
import argparse


def visualize_masks(masks_dir: str, images_dir: str, output_dir: str, num_images: int = 5):
    """
    Visualize masks overlaid on images.

    Args:
        masks_dir: Directory containing mask .npy files
        images_dir: Directory containing original images
        output_dir: Directory to save visualizations
        num_images: Number of images to process
    """
    masks_dir = Path(masks_dir)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_files = sorted(masks_dir.glob('*_masks.npy'))

    if not mask_files:
        print(f"No mask files found in {masks_dir}")
        return

    print(f"Found {len(mask_files)} mask files")

    # Color map for labels
    label_colors = {}

    for i, mask_file in enumerate(mask_files[:num_images]):
        # Find corresponding image
        image_stem = mask_file.stem.replace('_masks', '')

        # Try different extensions
        image_path = None
        for ext in ['.JPG', '.jpg', '.png', '.PNG', '.jpeg', '.JPEG']:
            candidate = images_dir / (image_stem + ext)
            if candidate.exists():
                image_path = candidate
                break

        if image_path is None:
            print(f"Image not found for {mask_file.name}")
            continue

        # Load image and masks
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Could not load {image_path}")
            continue

        masks = np.load(mask_file, allow_pickle=True)

        print(f"\n{image_stem}: {len(masks)} objects detected")

        # Create overlay
        overlay = image.copy()
        img_h, img_w = image.shape[:2]

        for m in masks:
            label = m['label']
            confidence = m['confidence']
            mask = m['mask']

            # Resize mask if dimensions don't match
            mask_h, mask_w = mask.shape[:2]
            if mask_h != img_h or mask_w != img_w:
                mask = cv2.resize(mask.astype(np.uint8), (img_w, img_h),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)

            # Assign consistent color per label
            if label not in label_colors:
                label_colors[label] = np.random.randint(50, 255, 3).tolist()
            color = label_colors[label]

            # Apply mask overlay
            overlay[mask] = overlay[mask] * 0.5 + np.array(color) * 0.5

            # Draw label
            bbox = m.get('bbox', None)
            if bbox:
                x, y, w, h = [int(v) for v in bbox]
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
                cv2.putText(overlay, f"{label} ({confidence:.2f})",
                           (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            print(f"  - {label}: {confidence:.2f}")

        # Save visualization
        output_path = output_dir / f"{image_stem}_masks.png"
        cv2.imwrite(str(output_path), overlay)
        print(f"  Saved: {output_path}")

    print(f"\nVisualizations saved to {output_dir}")
    print(f"\nLabel colors: {list(label_colors.keys())}")


def main():
    parser = argparse.ArgumentParser(description="Visualize segmentation masks")
    parser.add_argument("--masks", default="output/masks", help="Masks directory")
    parser.add_argument("--images", default="output/colmap/dense/images", help="Images directory")
    parser.add_argument("--output", default="output/mask_visualizations", help="Output directory")
    parser.add_argument("--num", type=int, default=10, help="Number of images to process")

    args = parser.parse_args()

    visualize_masks(args.masks, args.images, args.output, args.num)


if __name__ == "__main__":
    main()
