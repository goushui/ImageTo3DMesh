"""
3D Projection Script.

Projects 2D segmentation masks to 3D point cloud using camera geometry.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.colmap_reader import (
    read_cameras_text, read_images_text, read_depth_map_binary, read_ply
)
from utils.camera_utils import (
    world_to_camera, camera_to_pixel
)
from utils.projection import (
    check_depth_consistency, build_kdtree, multi_view_voting
)

logger = logging.getLogger(__name__)


def load_colmap_data(
    sparse_path: str
) -> Tuple[Dict, Dict]:
    """
    Load camera and image data from COLMAP.

    Args:
        sparse_path: Path to COLMAP sparse reconstruction

    Returns:
        Tuple of (cameras dict, images dict)
    """
    cameras_path = Path(sparse_path) / "cameras.txt"
    images_path = Path(sparse_path) / "images.txt"

    if not cameras_path.exists():
        raise FileNotFoundError(f"cameras.txt not found at {cameras_path}")
    if not images_path.exists():
        raise FileNotFoundError(f"images.txt not found at {images_path}")

    cameras = read_cameras_text(str(cameras_path))
    images = read_images_text(str(images_path))

    logger.info(f"Loaded {len(cameras)} cameras and {len(images)} images")

    return cameras, images


def load_point_cloud(ply_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load point cloud from PLY file.

    Args:
        ply_path: Path to PLY file

    Returns:
        Tuple of (points, colors)
    """
    try:
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(ply_path)
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)

        if colors.max() <= 1.0:
            colors = (colors * 255).astype(np.uint8)

    except ImportError:
        points, colors = read_ply(ply_path)

    logger.info(f"Loaded point cloud with {len(points)} points")

    return points, colors


def load_depth_map(depth_path: str) -> Optional[np.ndarray]:
    """
    Load COLMAP depth map if available.

    Args:
        depth_path: Path to depth map file

    Returns:
        Depth map array or None
    """
    try:
        depth, _, _, _ = read_depth_map_binary(depth_path)
        return depth
    except Exception as e:
        logger.debug(f"Could not load depth map: {e}")
        return None


def load_masks_for_image(
    image_name: str,
    masks_dir: str
) -> Optional[List[Dict]]:
    """
    Load segmentation masks for an image.

    Args:
        image_name: Image filename
        masks_dir: Directory containing mask files

    Returns:
        List of mask dictionaries or None
    """
    stem = Path(image_name).stem
    mask_path = Path(masks_dir) / f"{stem}_masks.npy"

    if not mask_path.exists():
        logger.debug(f"No masks found for {image_name}")
        return None

    masks = list(np.load(str(mask_path), allow_pickle=True))
    return masks


def project_point_to_image(
    point: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int
) -> Tuple[Optional[np.ndarray], float]:
    """
    Project 3D point to image coordinates.

    Args:
        point: 3D point in world coordinates
        R: Rotation matrix
        t: Translation vector
        K: Intrinsic matrix
        width: Image width
        height: Image height

    Returns:
        Tuple of (pixel coordinates, depth) or (None, -1)
    """
    # Transform to camera coordinates
    point_cam = world_to_camera(point, R, t)
    depth = point_cam[2]

    # Check if in front of camera
    if depth <= 0:
        return None, -1

    # Project to pixel
    pixel = camera_to_pixel(point_cam, K)

    # Check bounds
    if 0 <= pixel[0] < width and 0 <= pixel[1] < height:
        return pixel, depth

    return None, -1


def find_mask_at_pixel(
    pixel: np.ndarray,
    masks: List[Dict]
) -> Optional[Dict]:
    """
    Find which mask contains a pixel.

    Args:
        pixel: 2D pixel coordinates
        masks: List of mask dictionaries

    Returns:
        Matching mask dictionary or None
    """
    u, v = int(pixel[0]), int(pixel[1])

    for mask_info in masks:
        mask = mask_info['mask']
        if v < mask.shape[0] and u < mask.shape[1]:
            if mask[v, u]:
                return mask_info

    return None


def project_masks_to_3d(
    point_cloud: np.ndarray,
    cameras: Dict,
    images: Dict,
    masks_dir: str,
    depth_maps_dir: Optional[str],
    config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Project 2D masks to 3D point cloud using multi-view voting.

    Args:
        point_cloud: 3D points (N, 3)
        cameras: COLMAP camera dictionary
        images: COLMAP image dictionary
        masks_dir: Directory containing segmentation masks
        depth_maps_dir: Directory containing depth maps (optional)
        config: Configuration dictionary

    Returns:
        Tuple of (labels, confidences) arrays
    """
    n_points = len(point_cloud)
    proj_config = config.get('projection', {})
    depth_threshold = proj_config.get('depth_consistency_threshold', 0.1)
    min_views = proj_config.get('min_view_count', 2)
    use_depth = proj_config.get('use_depth_maps', True)

    # Initialize vote tracking: for each point, track votes per label
    # votes[i] = {label: (count, confidence_sum)}
    point_votes = [{} for _ in range(n_points)]

    # Process each image
    for image_id, image_data in tqdm(images.items(), desc="Projecting to 3D"):
        image_name = image_data.name
        camera = cameras[image_data.camera_id]

        # Load masks
        masks = load_masks_for_image(image_name, masks_dir)
        if masks is None or len(masks) == 0:
            continue

        # Load depth map if available
        depth_map = None
        if use_depth and depth_maps_dir:
            depth_path = Path(depth_maps_dir) / f"{Path(image_name).stem}.geometric.bin"
            depth_map = load_depth_map(str(depth_path))

        # Get camera parameters
        R = image_data.R
        t = image_data.t
        K = camera.K
        width = camera.width
        height = camera.height

        # Project each point
        for i, point in enumerate(point_cloud):
            pixel, depth = project_point_to_image(point, R, t, K, width, height)

            if pixel is None:
                continue

            # Check depth consistency if depth map available
            if depth_map is not None:
                u, v = int(pixel[0]), int(pixel[1])
                if v < depth_map.shape[0] and u < depth_map.shape[1]:
                    measured_depth = depth_map[v, u]
                    if measured_depth > 0:
                        if not check_depth_consistency(depth, measured_depth, depth_threshold):
                            continue

            # Find mask at this pixel
            mask_info = find_mask_at_pixel(pixel, masks)
            if mask_info is None:
                continue

            label = mask_info['label']
            confidence = mask_info['confidence']

            # Record vote
            if label not in point_votes[i]:
                point_votes[i][label] = (0, 0.0)

            count, conf_sum = point_votes[i][label]
            point_votes[i][label] = (count + 1, conf_sum + confidence)

    # Aggregate votes
    labels, confidences = multi_view_voting(point_votes)

    # Filter by minimum view count
    for i, votes in enumerate(point_votes):
        if votes:
            max_count = max(v[0] for v in votes.values())
            if max_count < min_views:
                labels[i] = "unknown"
                confidences[i] = 0.0

    return labels, confidences


def save_labeled_point_cloud(
    output_path: str,
    points: np.ndarray,
    colors: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray
):
    """
    Save labeled point cloud to NPZ file.

    Args:
        output_path: Path to output file
        points: 3D coordinates
        colors: RGB colors
        labels: String labels
        confidences: Confidence scores
    """
    np.savez(
        output_path,
        points=points,
        colors=colors,
        labels=labels,
        confidences=confidences
    )
    logger.info(f"Saved labeled point cloud to {output_path}")


def load_labeled_point_cloud(
    npz_path: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load labeled point cloud from NPZ file.

    Args:
        npz_path: Path to NPZ file

    Returns:
        Tuple of (points, colors, labels, confidences)
    """
    data = np.load(npz_path, allow_pickle=True)
    return data['points'], data['colors'], data['labels'], data['confidences']


def project_to_3d(
    colmap_dir: str,
    masks_dir: str,
    output_path: str,
    config: Dict[str, Any]
) -> bool:
    """
    Main projection function.

    Args:
        colmap_dir: Path to COLMAP output (contains dense/fused.ply, dense/sparse/)
        masks_dir: Path to segmentation masks
        output_path: Path to save labeled point cloud
        config: Configuration dictionary

    Returns:
        True if successful
    """
    colmap_dir = Path(colmap_dir)

    # Find point cloud
    ply_path = colmap_dir / "dense" / "fused.ply"
    if not ply_path.exists():
        logger.error(f"Point cloud not found: {ply_path}")
        return False

    # Find sparse reconstruction
    sparse_path = colmap_dir / "dense" / "sparse"
    if not sparse_path.exists():
        # Try alternate location
        sparse_dirs = list((colmap_dir / "sparse").iterdir())
        if sparse_dirs:
            sparse_path = sparse_dirs[0]
        else:
            logger.error(f"Sparse reconstruction not found")
            return False

    # Find depth maps
    depth_maps_dir = colmap_dir / "dense" / "stereo" / "depth_maps"
    if not depth_maps_dir.exists():
        logger.warning("Depth maps not found, proceeding without depth consistency check")
        depth_maps_dir = None

    # Load data
    logger.info("Loading COLMAP data...")
    cameras, images = load_colmap_data(str(sparse_path))

    logger.info("Loading point cloud...")
    points, colors = load_point_cloud(str(ply_path))

    # Project masks to 3D
    logger.info("Projecting masks to 3D...")
    labels, confidences = project_masks_to_3d(
        points, cameras, images, masks_dir,
        str(depth_maps_dir) if depth_maps_dir else None,
        config
    )

    # Statistics
    unique_labels, counts = np.unique(labels, return_counts=True)
    logger.info("Label distribution:")
    for label, count in sorted(zip(unique_labels, counts), key=lambda x: -x[1]):
        logger.info(f"  {label}: {count} points ({100*count/len(points):.1f}%)")

    # Save result
    save_labeled_point_cloud(output_path, points, colors, labels, confidences)

    return True


def main():
    """Command-line entry point."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Project 2D masks to 3D")
    parser.add_argument("--colmap", required=True, help="Path to COLMAP output directory")
    parser.add_argument("--masks", required=True, help="Path to segmentation masks")
    parser.add_argument("--output", required=True, help="Path to output NPZ file")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")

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

    # Run projection
    success = project_to_3d(args.colmap, args.masks, args.output, config)

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
