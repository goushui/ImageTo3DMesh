"""
Image Segmentation Script using SAM 3.

Uses Meta's Segment Anything Model 3 (SAM 3) for text-prompted segmentation.
SAM 3 can segment objects based on text descriptions, providing both
segmentation and classification in one step.

Uses the Hugging Face Transformers API with locally downloaded weights.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
import cv2
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Path to local SAM 3 weights (relative to pipeline root)
SAM3_MODEL_PATH = "./sam3"


def get_device():
    """
    Auto-detect best available device.

    Returns:
        Device string: 'mps', 'cuda', or 'cpu'
    """
    import torch

    if torch.backends.mps.is_available():
        logger.info("Using MPS (Apple Silicon) device")
        return "mps"
    elif torch.cuda.is_available():
        logger.info("Using CUDA device")
        return "cuda"
    else:
        logger.info("Using CPU device")
        return "cpu"


def load_image_and_resize(
    path: str,
    max_dim: Optional[int] = None
) -> Tuple[Image.Image, float]:
    """
    Load image and optionally resize for performance.

    Args:
        path: Path to image file
        max_dim: Maximum dimension (width or height)

    Returns:
        Tuple of (PIL Image, scale factor)
    """
    pil_image = Image.open(path).convert("RGB")

    scale = 1.0
    if max_dim is not None:
        w, h = pil_image.size
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)

    return pil_image, scale


class SceneSegmenter:
    """
    Main segmentation class using SAM 3 via Hugging Face Transformers.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        model_path: Optional[str] = None
    ):
        """
        Initialize segmenter with SAM 3 model.

        Args:
            device: Device to use (auto-detect if None)
            model_path: Path to SAM 3 weights (local or HuggingFace ID)
        """
        import torch

        self.device = device or get_device()
        self.model_path = model_path or SAM3_MODEL_PATH
        self._load_sam3()

        # Track device for memory management
        self.is_mps = self.device == "mps"

    def _load_sam3(self):
        """Load SAM 3 model using Hugging Face Transformers."""
        import torch
        from transformers import Sam3Processor, Sam3Model

        logger.info(f"Loading SAM 3 model from {self.model_path}...")

        # Load model and processor
        self.model = Sam3Model.from_pretrained(self.model_path)
        self.model = self.model.to(self.device)
        self.processor = Sam3Processor.from_pretrained(self.model_path)

        logger.info("SAM 3 model loaded successfully")

    def _clear_cache(self):
        """Clear GPU cache for memory management."""
        import torch

        if self.is_mps:
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()

    def _segment_by_categories(
        self,
        pil_image: Image.Image,
        categories: List[str],
        config: Dict[str, Any]
    ) -> List[Dict]:
        """
        Segment image using category names as text prompts.

        Args:
            pil_image: PIL Image
            categories: List of category names
            config: Configuration dictionary

        Returns:
            List of classified masks
        """
        import torch

        classified_masks = []
        sam_config = config.get('sam', {})
        threshold = sam_config.get('threshold', 0.5)
        mask_threshold = sam_config.get('mask_threshold', 0.5)

        # Get original image size for post-processing
        original_size = pil_image.size[::-1]  # (H, W)

        # For each category, run SAM 3 with text prompt
        for category in categories:
            try:
                # Prepare inputs with text prompt
                inputs = self.processor(
                    images=pil_image,
                    text=category,
                    return_tensors="pt"
                ).to(self.device)

                # Run inference
                with torch.no_grad():
                    outputs = self.model(**inputs)

                # Post-process results
                results = self.processor.post_process_instance_segmentation(
                    outputs,
                    threshold=threshold,
                    mask_threshold=mask_threshold,
                    target_sizes=[original_size]
                )[0]

                masks = results.get("masks", [])
                boxes = results.get("boxes", [])
                scores = results.get("scores", [])

                if masks is not None and len(masks) > 0:
                    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
                        # Get score value
                        if hasattr(score, 'item'):
                            score_val = float(score.item())
                        else:
                            score_val = float(score)

                        # Convert mask to numpy
                        if hasattr(mask, 'cpu'):
                            mask_np = mask.cpu().numpy()
                        else:
                            mask_np = np.array(mask)

                        # Ensure boolean mask
                        if mask_np.dtype != bool:
                            mask_np = mask_np > 0.5

                        # Handle multi-dimensional masks
                        if mask_np.ndim > 2:
                            mask_np = mask_np.squeeze()

                        # Convert box to list [x, y, w, h]
                        if hasattr(box, 'cpu'):
                            box_arr = box.cpu().numpy()
                        else:
                            box_arr = np.array(box)

                        # Box format: [x1, y1, x2, y2] -> [x, y, w, h]
                        x1, y1, x2, y2 = box_arr.flatten()[:4]
                        bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]

                        classified_masks.append({
                            'mask': mask_np,
                            'label': category,
                            'confidence': score_val,
                            'bbox': bbox,
                            'area': int(mask_np.sum()),
                            'stability_score': score_val,
                            'predicted_iou': score_val,
                        })

            except Exception as e:
                logger.warning(f"Failed to segment category '{category}': {e}")
                continue

        return classified_masks

    def _filter_low_confidence(
        self,
        masks: List[Dict],
        threshold: float
    ) -> List[Dict]:
        """
        Remove masks with low confidence scores.

        Args:
            masks: List of classified masks
            threshold: Minimum confidence threshold

        Returns:
            Filtered mask list
        """
        return [m for m in masks if m['confidence'] >= threshold]

    def segment_image(
        self,
        image_path: str,
        categories: List[str],
        config: Dict[str, Any]
    ) -> List[Dict]:
        """
        Segment and classify objects in one image using SAM 3.

        Args:
            image_path: Path to input image
            categories: List of category names
            config: Configuration dictionary

        Returns:
            List of mask dictionaries with labels
        """
        # Load image
        max_dim = config.get('processing', {}).get('max_image_size', 1000)
        pil_image, scale = load_image_and_resize(image_path, max_dim)

        # SAM 3 uses text prompts directly for segmentation
        logger.debug(f"Segmenting {image_path} with {len(categories)} categories")
        classified = self._segment_by_categories(pil_image, categories, config)
        logger.debug(f"Found {len(classified)} masks")

        # Filter low confidence
        clip_config = config.get('clip', {})
        threshold = clip_config.get('confidence_threshold', 0.3)
        filtered = self._filter_low_confidence(classified, threshold)

        logger.debug(f"Kept {len(filtered)} masks after filtering")

        # Rescale masks if image was resized
        if scale != 1.0:
            for m in filtered:
                # Rescale mask
                h, w = m['mask'].shape
                new_h = int(h / scale)
                new_w = int(w / scale)
                m['mask'] = cv2.resize(
                    m['mask'].astype(np.uint8),
                    (new_w, new_h),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)

                # Rescale bbox
                x, y, bw, bh = m['bbox']
                m['bbox'] = [x / scale, y / scale, bw / scale, bh / scale]

        # Clear cache after processing
        self._clear_cache()

        return filtered


def save_masks(masks: List[Dict], output_path: str):
    """
    Save segmentation results to file.

    Args:
        masks: List of mask dictionaries
        output_path: Path to save .npy file
    """
    # Convert masks to serializable format
    serializable = []
    for m in masks:
        serializable.append({
            'mask': m['mask'],
            'label': m['label'],
            'confidence': float(m['confidence']),
            'bbox': [float(v) for v in m['bbox']],
            'area': int(m['area']),
        })

    np.save(output_path, serializable, allow_pickle=True)


def load_masks(mask_path: str) -> List[Dict]:
    """
    Load saved segmentation results.

    Args:
        mask_path: Path to .npy file

    Returns:
        List of mask dictionaries
    """
    return list(np.load(mask_path, allow_pickle=True))


def segment_all_images(
    image_dir: str,
    output_dir: str,
    categories: List[str],
    config: Dict[str, Any]
) -> bool:
    """
    Process all images in a directory.

    Args:
        image_dir: Path to input images
        output_dir: Path to save segmentation results
        categories: List of object categories
        config: Configuration dictionary

    Returns:
        True if successful
    """
    import torch

    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPG', '.JPEG', '.PNG'}
    images = [f for f in image_dir.iterdir()
              if f.suffix in image_extensions]

    if not images:
        logger.error(f"No images found in {image_dir}")
        return False

    logger.info(f"Found {len(images)} images to process")

    # Initialize segmenter
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not config.get('processing', {}).get('use_gpu', True):
        device = "cpu"

    logger.info(f"Using device: {device}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")

    # Get model path from config or use default
    model_path = config.get('sam', {}).get('model_path', SAM3_MODEL_PATH)
    segmenter = SceneSegmenter(device=device, model_path=model_path)

    # Process images
    batch_size = config.get('processing', {}).get('batch_size', 4)
    failed = []

    for i, image_path in enumerate(tqdm(images, desc="Segmenting images")):
        try:
            masks = segmenter.segment_image(str(image_path), categories, config)

            # Save masks
            output_path = output_dir / f"{image_path.stem}_masks.npy"
            save_masks(masks, str(output_path))

            logger.debug(f"Saved {len(masks)} masks for {image_path.name}")

            # Clear cache periodically
            if (i + 1) % batch_size == 0:
                segmenter._clear_cache()

        except Exception as e:
            logger.error(f"Failed to process {image_path.name}: {e}")
            failed.append(str(image_path))
            continue

    if failed:
        logger.warning(f"Failed to process {len(failed)} images")
        for f in failed:
            logger.warning(f"  - {f}")

    logger.info(f"Segmentation complete. Results saved to {output_dir}")

    return len(failed) < len(images)  # Success if at least some images processed


def main():
    """Command-line entry point."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Segment images with SAM 3")
    parser.add_argument("--images", required=True, help="Path to input images")
    parser.add_argument("--output", required=True, help="Path to output directory")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--model-path", default=None, help="Path to SAM 3 model weights")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        logger.warning(f"Config file not found: {args.config}, using defaults")
        config = {}

    # Override model path if provided
    if args.model_path:
        if 'sam' not in config:
            config['sam'] = {}
        config['sam']['model_path'] = args.model_path

    # Get categories
    categories = config.get('clip', {}).get('categories', [
        "building", "house", "roof", "wall", "window", "door",
        "tree", "plant", "grass", "sky", "ground", "sidewalk",
        "car", "vehicle", "person", "unknown object"
    ])

    # Run segmentation
    success = segment_all_images(args.images, args.output, categories, config)

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
