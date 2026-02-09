"""
Object Extraction Script.

Clusters labeled points into individual object instances using DBSCAN.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple
import logging
import json
from sklearn.cluster import DBSCAN

logger = logging.getLogger(__name__)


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


def filter_by_confidence(
    points: np.ndarray,
    colors: np.ndarray,
    labels: np.ndarray,
    confidences: np.ndarray,
    threshold: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Remove points with low confidence scores.

    Args:
        points: 3D coordinates
        colors: RGB colors
        labels: String labels
        confidences: Confidence scores
        threshold: Minimum confidence

    Returns:
        Filtered arrays
    """
    mask = confidences >= threshold
    return points[mask], colors[mask], labels[mask], confidences[mask]


def cluster_by_category(
    points: np.ndarray,
    colors: np.ndarray,
    category: str,
    config: Dict[str, Any]
) -> List[Dict]:
    """
    Cluster points of a category into individual instances using DBSCAN.

    Args:
        points: 3D coordinates for this category
        colors: RGB colors
        category: Category label
        config: Clustering configuration

    Returns:
        List of object dictionaries with points, colors, metadata
    """
    cluster_config = config.get('extraction', {}).get('clustering', {})
    eps = cluster_config.get('eps', 0.05)
    min_samples = cluster_config.get('min_samples', 10)

    if len(points) < min_samples:
        logger.debug(f"Not enough points for {category}: {len(points)}")
        return []

    # Run DBSCAN
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(points)
    cluster_labels = clustering.labels_

    # Extract clusters (ignore noise label -1)
    unique_clusters = set(cluster_labels) - {-1}
    objects = []

    for cluster_id in unique_clusters:
        mask = cluster_labels == cluster_id
        cluster_points = points[mask]
        cluster_colors = colors[mask]

        obj = {
            'category': category,
            'points': cluster_points,
            'colors': cluster_colors,
            'cluster_id': int(cluster_id),
        }
        objects.append(obj)

    logger.debug(f"Found {len(objects)} instances of {category}")

    return objects


def remove_outliers(
    points: np.ndarray,
    colors: np.ndarray,
    config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove statistical outliers from point cloud.

    Args:
        points: 3D coordinates
        colors: RGB colors
        config: Outlier removal configuration

    Returns:
        Filtered points and colors
    """
    try:
        import open3d as o3d

        outlier_config = config.get('extraction', {}).get('outlier_removal', {})
        nb_neighbors = outlier_config.get('nb_neighbors', 20)
        std_ratio = outlier_config.get('std_ratio', 2.0)

        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)

        # Statistical outlier removal
        pcd_clean, indices = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio
        )

        clean_points = np.asarray(pcd_clean.points)
        clean_colors = (np.asarray(pcd_clean.colors) * 255).astype(np.uint8)

        removed = len(points) - len(clean_points)
        if removed > 0:
            logger.debug(f"Removed {removed} outlier points")

        return clean_points, clean_colors

    except ImportError:
        logger.warning("Open3D not available, skipping outlier removal")
        return points, colors


def compute_object_metadata(
    points: np.ndarray,
    category: str,
    instance_id: int
) -> Dict:
    """
    Compute metadata for an object instance.

    Args:
        points: 3D coordinates
        category: Object category
        instance_id: Instance ID

    Returns:
        Metadata dictionary
    """
    center = points.mean(axis=0)
    min_bound = points.min(axis=0)
    max_bound = points.max(axis=0)
    dimensions = max_bound - min_bound

    return {
        'category': category,
        'instance_id': instance_id,
        'center': center.tolist(),
        'min_bound': min_bound.tolist(),
        'max_bound': max_bound.tolist(),
        'dimensions': dimensions.tolist(),
        'num_points': len(points),
    }


def save_object_ply(
    output_path: str,
    points: np.ndarray,
    colors: np.ndarray
):
    """
    Save object point cloud to PLY file.

    Args:
        output_path: Path to output file
        points: 3D coordinates
        colors: RGB colors (0-255)
    """
    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
        o3d.io.write_point_cloud(output_path, pcd)

    except ImportError:
        # Fallback to manual PLY writing
        n = len(points)
        header = f"""ply
format ascii 1.0
element vertex {n}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
"""
        with open(output_path, 'w') as f:
            f.write(header)
            for i in range(n):
                f.write(f"{points[i, 0]:.6f} {points[i, 1]:.6f} {points[i, 2]:.6f} "
                       f"{colors[i, 0]} {colors[i, 1]} {colors[i, 2]}\n")


def extract_objects(
    labeled_pcd_path: str,
    output_dir: str,
    config: Dict[str, Any]
) -> bool:
    """
    Extract individual objects from labeled point cloud.

    Args:
        labeled_pcd_path: Path to labeled point cloud NPZ
        output_dir: Path to output directory
        config: Configuration dictionary

    Returns:
        True if successful
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load labeled point cloud
    logger.info("Loading labeled point cloud...")
    points, colors, labels, confidences = load_labeled_point_cloud(labeled_pcd_path)
    logger.info(f"Loaded {len(points)} points")

    # Filter by confidence
    extract_config = config.get('extraction', {})
    conf_threshold = extract_config.get('confidence_threshold', 0.5)
    min_points = extract_config.get('min_points_per_object', 50)

    points, colors, labels, confidences = filter_by_confidence(
        points, colors, labels, confidences, conf_threshold
    )
    logger.info(f"After confidence filtering: {len(points)} points")

    # Get unique categories (excluding 'unknown')
    unique_labels = np.unique(labels)
    categories = [l for l in unique_labels if l != 'unknown']
    logger.info(f"Found categories: {categories}")

    # Process each category
    all_objects = []
    instance_counter = {}

    for category in categories:
        # Get points for this category
        mask = labels == category
        cat_points = points[mask]
        cat_colors = colors[mask]

        if len(cat_points) < min_points:
            logger.debug(f"Skipping {category}: only {len(cat_points)} points")
            continue

        # Cluster into instances
        objects = cluster_by_category(cat_points, cat_colors, category, config)

        for obj in objects:
            # Initialize counter for this category
            if category not in instance_counter:
                instance_counter[category] = 0

            instance_id = instance_counter[category]
            instance_counter[category] += 1

            obj_points = obj['points']
            obj_colors = obj['colors']

            # Skip small clusters
            if len(obj_points) < min_points:
                continue

            # Remove outliers
            obj_points, obj_colors = remove_outliers(obj_points, obj_colors, config)

            if len(obj_points) < min_points:
                continue

            # Compute metadata
            metadata = compute_object_metadata(obj_points, category, instance_id)

            # Save point cloud
            filename = f"{category}_{instance_id}.ply"
            ply_path = output_dir / filename
            save_object_ply(str(ply_path), obj_points, obj_colors)

            metadata['filename'] = filename
            all_objects.append(metadata)

            logger.info(f"Saved {filename} ({len(obj_points)} points)")

    # Save metadata
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump({
            'objects': all_objects,
            'total_objects': len(all_objects),
            'categories': list(instance_counter.keys()),
        }, f, indent=2)

    logger.info(f"Extracted {len(all_objects)} objects")
    logger.info(f"Metadata saved to {metadata_path}")

    return len(all_objects) > 0


def main():
    """Command-line entry point."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Extract objects from labeled point cloud")
    parser.add_argument("--input", required=True, help="Path to labeled point cloud NPZ")
    parser.add_argument("--output", required=True, help="Path to output directory")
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

    # Run extraction
    success = extract_objects(args.input, args.output, config)

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
