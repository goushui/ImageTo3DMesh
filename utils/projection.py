"""
Geometric projection helpers.

Utilities for spatial queries, ray-point distances, and depth consistency checks.
"""

import numpy as np
from typing import Tuple, List, Optional
from scipy.spatial import KDTree


def ray_point_distance(
    ray_origin: np.ndarray,
    ray_direction: np.ndarray,
    point: np.ndarray
) -> float:
    """
    Compute closest distance from a 3D point to a ray.

    Args:
        ray_origin: Ray origin (3,)
        ray_direction: Normalized ray direction (3,)
        point: 3D point (3,)

    Returns:
        Distance from point to ray
    """
    # Vector from ray origin to point
    v = point - ray_origin

    # Project v onto ray direction
    t = np.dot(v, ray_direction)

    # Closest point on ray
    closest = ray_origin + t * ray_direction

    # Distance from point to closest point on ray
    return np.linalg.norm(point - closest)


def ray_point_distance_batch(
    ray_origin: np.ndarray,
    ray_direction: np.ndarray,
    points: np.ndarray
) -> np.ndarray:
    """
    Compute closest distance from multiple 3D points to a ray.

    Args:
        ray_origin: Ray origin (3,)
        ray_direction: Normalized ray direction (3,)
        points: 3D points (N, 3)

    Returns:
        Distances from each point to ray (N,)
    """
    # Vector from ray origin to each point
    v = points - ray_origin

    # Project onto ray direction
    t = np.dot(v, ray_direction)

    # Closest points on ray
    closest = ray_origin + np.outer(t, ray_direction)

    # Distances
    distances = np.linalg.norm(points - closest, axis=1)

    return distances


def point_along_ray(
    ray_origin: np.ndarray,
    ray_direction: np.ndarray,
    depth: float
) -> np.ndarray:
    """
    Get 3D point at given depth along ray.

    Args:
        ray_origin: Ray origin
        ray_direction: Normalized ray direction
        depth: Distance along ray

    Returns:
        3D point
    """
    return ray_origin + depth * ray_direction


def find_points_near_ray(
    point_cloud: np.ndarray,
    ray_origin: np.ndarray,
    ray_direction: np.ndarray,
    threshold: float,
    kdtree: Optional[KDTree] = None
) -> np.ndarray:
    """
    Find points within threshold distance of a ray.

    Args:
        point_cloud: Points (N, 3)
        ray_origin: Ray origin
        ray_direction: Normalized ray direction
        threshold: Maximum distance from ray
        kdtree: Optional precomputed KDTree for efficiency

    Returns:
        Indices of points near the ray
    """
    distances = ray_point_distance_batch(ray_origin, ray_direction, point_cloud)
    return np.where(distances < threshold)[0]


def build_kdtree(points: np.ndarray) -> KDTree:
    """
    Build KD-tree for fast spatial queries.

    Args:
        points: Points (N, 3)

    Returns:
        KDTree object
    """
    return KDTree(points)


def find_nearest_neighbors(
    kdtree: KDTree,
    query_points: np.ndarray,
    k: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Find k nearest neighbors for query points.

    Args:
        kdtree: KDTree of reference points
        query_points: Query points (M, 3)
        k: Number of neighbors

    Returns:
        Tuple of (distances, indices)
    """
    distances, indices = kdtree.query(query_points, k=k)
    return distances, indices


def check_depth_consistency(
    estimated_depth: float,
    measured_depth: float,
    threshold: float = 0.1
) -> bool:
    """
    Check if estimated depth is consistent with measured depth.

    Args:
        estimated_depth: Depth from 3D point projection
        measured_depth: Depth from depth map
        threshold: Relative difference threshold

    Returns:
        True if depths are consistent
    """
    if estimated_depth <= 0 or measured_depth <= 0:
        return False

    relative_diff = abs(estimated_depth - measured_depth) / measured_depth
    return relative_diff < threshold


def check_depth_consistency_batch(
    estimated_depths: np.ndarray,
    measured_depths: np.ndarray,
    threshold: float = 0.1
) -> np.ndarray:
    """
    Check depth consistency for multiple points.

    Args:
        estimated_depths: Estimated depths (N,)
        measured_depths: Measured depths (N,)
        threshold: Relative difference threshold

    Returns:
        Boolean array of consistency checks (N,)
    """
    valid = (estimated_depths > 0) & (measured_depths > 0)
    consistent = np.zeros(len(estimated_depths), dtype=bool)

    if np.any(valid):
        relative_diff = np.abs(estimated_depths[valid] - measured_depths[valid]) / measured_depths[valid]
        consistent[valid] = relative_diff < threshold

    return consistent


def compute_point_visibility(
    point: np.ndarray,
    camera_centers: List[np.ndarray],
    point_cloud: np.ndarray,
    kdtree: KDTree,
    occlusion_threshold: float = 0.05
) -> np.ndarray:
    """
    Check which cameras can see a 3D point (occlusion check).

    Args:
        point: 3D point to check
        camera_centers: List of camera center positions
        point_cloud: Full point cloud for occlusion checking
        kdtree: KDTree of point cloud
        occlusion_threshold: Distance threshold for occlusion

    Returns:
        Boolean array of visibility per camera
    """
    visible = np.ones(len(camera_centers), dtype=bool)

    for i, camera_center in enumerate(camera_centers):
        # Ray from camera to point
        ray_dir = point - camera_center
        ray_length = np.linalg.norm(ray_dir)
        ray_dir = ray_dir / ray_length

        # Sample points along ray and check for occluders
        num_samples = 10
        for t in np.linspace(0.1, 0.9, num_samples):
            sample_point = camera_center + t * ray_length * ray_dir
            dist, _ = kdtree.query(sample_point, k=1)

            if dist < occlusion_threshold:
                visible[i] = False
                break

    return visible


def compute_viewing_angle(
    point: np.ndarray,
    camera_center: np.ndarray,
    surface_normal: np.ndarray
) -> float:
    """
    Compute viewing angle between camera ray and surface normal.

    Args:
        point: 3D point on surface
        camera_center: Camera position
        surface_normal: Surface normal at point

    Returns:
        Angle in radians (0 = perpendicular view, pi/2 = grazing angle)
    """
    view_dir = camera_center - point
    view_dir = view_dir / np.linalg.norm(view_dir)

    cos_angle = abs(np.dot(view_dir, surface_normal))
    cos_angle = np.clip(cos_angle, -1, 1)

    return np.arccos(cos_angle)


def interpolate_depth(
    depth_map: np.ndarray,
    pixel: np.ndarray
) -> float:
    """
    Bilinear interpolation of depth map at sub-pixel location.

    Args:
        depth_map: 2D depth map (H, W)
        pixel: Sub-pixel coordinates (u, v)

    Returns:
        Interpolated depth value
    """
    h, w = depth_map.shape
    u, v = pixel

    if u < 0 or u >= w - 1 or v < 0 or v >= h - 1:
        return 0.0

    u0, v0 = int(u), int(v)
    u1, v1 = u0 + 1, v0 + 1

    # Weights
    wu = u - u0
    wv = v - v0

    # Bilinear interpolation
    d00 = depth_map[v0, u0]
    d01 = depth_map[v0, u1]
    d10 = depth_map[v1, u0]
    d11 = depth_map[v1, u1]

    # Skip invalid depths
    if d00 <= 0 or d01 <= 0 or d10 <= 0 or d11 <= 0:
        return 0.0

    depth = (d00 * (1 - wu) * (1 - wv) +
             d01 * wu * (1 - wv) +
             d10 * (1 - wu) * wv +
             d11 * wu * wv)

    return depth


def project_points_to_image(
    points: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project multiple 3D points to image coordinates.

    Args:
        points: 3D points (N, 3)
        R: Rotation matrix
        t: Translation vector
        K: Intrinsic matrix
        width: Image width
        height: Image height

    Returns:
        Tuple of (pixels, depths, valid_mask)
    """
    n = len(points)

    # Transform to camera coordinates
    points_cam = (R @ points.T).T + t

    # Get depths
    depths = points_cam[:, 2]

    # Points in front of camera
    valid = depths > 0

    # Project to pixels
    pixels = np.full((n, 2), np.nan)
    pixels[valid, 0] = K[0, 0] * points_cam[valid, 0] / depths[valid] + K[0, 2]
    pixels[valid, 1] = K[1, 1] * points_cam[valid, 1] / depths[valid] + K[1, 2]

    # Check bounds
    in_bounds = (valid &
                 (pixels[:, 0] >= 0) & (pixels[:, 0] < width) &
                 (pixels[:, 1] >= 0) & (pixels[:, 1] < height))

    return pixels, depths, in_bounds


def compute_label_confidence(votes: dict) -> Tuple[str, float]:
    """
    Compute final label and confidence from multi-view votes.

    Args:
        votes: Dictionary mapping labels to vote counts

    Returns:
        Tuple of (winning_label, confidence)
    """
    if not votes:
        return "unknown", 0.0

    total_votes = sum(votes.values())
    if total_votes == 0:
        return "unknown", 0.0

    winning_label = max(votes, key=votes.get)
    confidence = votes[winning_label] / total_votes

    return winning_label, confidence


def multi_view_voting(
    point_votes: List[dict]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aggregate labels across multiple views using majority voting.

    Args:
        point_votes: List of dictionaries, one per point,
                    mapping labels to (vote_count, confidence_sum)

    Returns:
        Tuple of (labels, confidences) arrays
    """
    n = len(point_votes)
    labels = np.empty(n, dtype=object)
    confidences = np.zeros(n)

    for i, votes in enumerate(point_votes):
        if not votes:
            labels[i] = "unknown"
            confidences[i] = 0.0
            continue

        # Weight votes by confidence
        weighted_votes = {}
        for label, (count, conf_sum) in votes.items():
            weighted_votes[label] = conf_sum  # Use sum of confidences

        total = sum(weighted_votes.values())
        if total == 0:
            labels[i] = "unknown"
            confidences[i] = 0.0
        else:
            best_label = max(weighted_votes, key=weighted_votes.get)
            labels[i] = best_label
            confidences[i] = weighted_votes[best_label] / total

    return labels, confidences
