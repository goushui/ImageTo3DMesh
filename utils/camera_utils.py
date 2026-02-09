"""
Camera projection utilities.

Functions for camera geometry including coordinate transformations,
projections, and back-projections.
"""

import numpy as np
from typing import Tuple, Optional


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to 3x3 rotation matrix.

    Args:
        q: Quaternion (w, x, y, z)

    Returns:
        3x3 rotation matrix
    """
    w, x, y, z = q

    # Normalize quaternion
    norm = np.sqrt(w*w + x*x + y*y + z*z)
    if norm > 0:
        w, x, y, z = w/norm, x/norm, y/norm, z/norm

    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ], dtype=np.float64)

    return R


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """
    Convert 3x3 rotation matrix to quaternion.

    Args:
        R: 3x3 rotation matrix

    Returns:
        Quaternion (w, x, y, z)
    """
    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    return np.array([w, x, y, z], dtype=np.float64)


def world_to_camera(
    point: np.ndarray,
    R: np.ndarray,
    t: np.ndarray
) -> np.ndarray:
    """
    Transform world point to camera frame.

    Args:
        point: 3D point in world coordinates (3,) or (N, 3)
        R: 3x3 rotation matrix (world to camera)
        t: Translation vector (3,)

    Returns:
        Point in camera coordinates
    """
    if point.ndim == 1:
        return R @ point + t
    else:
        return (R @ point.T).T + t


def camera_to_world(
    point_cam: np.ndarray,
    R: np.ndarray,
    t: np.ndarray
) -> np.ndarray:
    """
    Transform camera point to world frame.

    Args:
        point_cam: 3D point in camera coordinates (3,) or (N, 3)
        R: 3x3 rotation matrix (world to camera)
        t: Translation vector (3,)

    Returns:
        Point in world coordinates
    """
    if point_cam.ndim == 1:
        return R.T @ (point_cam - t)
    else:
        return (R.T @ (point_cam - t).T).T


def camera_to_pixel(
    point_cam: np.ndarray,
    K: np.ndarray
) -> np.ndarray:
    """
    Project camera point to pixel coordinates.

    Args:
        point_cam: 3D point in camera coordinates (3,) or (N, 3)
        K: 3x3 intrinsic matrix

    Returns:
        2D pixel coordinates (u, v)
    """
    if point_cam.ndim == 1:
        if point_cam[2] <= 0:
            return np.array([np.nan, np.nan])
        point_normalized = point_cam[:2] / point_cam[2]
        pixel = K[:2, :2] @ point_normalized + K[:2, 2]
        return pixel
    else:
        valid = point_cam[:, 2] > 0
        pixels = np.full((len(point_cam), 2), np.nan)
        if np.any(valid):
            point_normalized = point_cam[valid, :2] / point_cam[valid, 2:3]
            pixels[valid] = (K[:2, :2] @ point_normalized.T).T + K[:2, 2]
        return pixels


def pixel_to_normalized(
    pixel: np.ndarray,
    K: np.ndarray
) -> np.ndarray:
    """
    Convert pixel coordinates to normalized camera coordinates.

    Args:
        pixel: 2D pixel coordinates (u, v) or (N, 2)
        K: 3x3 intrinsic matrix

    Returns:
        Normalized coordinates (x, y) where z=1
    """
    K_inv = np.linalg.inv(K)

    if pixel.ndim == 1:
        pixel_homogeneous = np.array([pixel[0], pixel[1], 1.0])
        normalized = K_inv @ pixel_homogeneous
        return normalized[:2]
    else:
        pixel_homogeneous = np.hstack([pixel, np.ones((len(pixel), 1))])
        normalized = (K_inv @ pixel_homogeneous.T).T
        return normalized[:, :2]


def pixel_to_ray(
    pixel: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Back-project pixel to 3D ray in world coordinates.

    Args:
        pixel: 2D pixel coordinates (u, v)
        K: 3x3 intrinsic matrix
        R: 3x3 rotation matrix (world to camera)
        t: Translation vector

    Returns:
        Tuple of (ray_origin, ray_direction) in world coordinates
    """
    # Camera center in world coordinates
    camera_center = -R.T @ t

    # Normalized image coordinates
    K_inv = np.linalg.inv(K)
    pixel_homogeneous = np.array([pixel[0], pixel[1], 1.0])
    ray_cam = K_inv @ pixel_homogeneous

    # Transform ray direction to world coordinates
    ray_world = R.T @ ray_cam
    ray_direction = ray_world / np.linalg.norm(ray_world)

    return camera_center, ray_direction


def project_point_to_image(
    point_world: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int
) -> Tuple[Optional[np.ndarray], float]:
    """
    Project 3D world point to image pixel coordinates.

    Args:
        point_world: 3D point in world coordinates
        R: 3x3 rotation matrix (world to camera)
        t: Translation vector
        K: 3x3 intrinsic matrix
        width: Image width
        height: Image height

    Returns:
        Tuple of (pixel coordinates, depth) or (None, -1) if not visible
    """
    # Transform to camera coordinates
    point_cam = world_to_camera(point_world, R, t)

    # Check if point is in front of camera
    depth = point_cam[2]
    if depth <= 0:
        return None, -1

    # Project to pixel
    pixel = camera_to_pixel(point_cam, K)

    # Check if pixel is within image bounds
    if 0 <= pixel[0] < width and 0 <= pixel[1] < height:
        return pixel, depth
    else:
        return None, -1


def compute_projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Compute 3x4 projection matrix P = K[R|t].

    Args:
        K: 3x3 intrinsic matrix
        R: 3x3 rotation matrix
        t: 3x1 translation vector

    Returns:
        3x4 projection matrix
    """
    Rt = np.hstack([R, t.reshape(3, 1)])
    P = K @ Rt
    return P


def triangulate_point(
    pixel1: np.ndarray,
    pixel2: np.ndarray,
    P1: np.ndarray,
    P2: np.ndarray
) -> np.ndarray:
    """
    Triangulate 3D point from two image observations using DLT.

    Args:
        pixel1: Pixel coordinates in first image (u, v)
        pixel2: Pixel coordinates in second image (u, v)
        P1: 3x4 projection matrix for first camera
        P2: 3x4 projection matrix for second camera

    Returns:
        3D point in world coordinates
    """
    u1, v1 = pixel1
    u2, v2 = pixel2

    # Build matrix A for DLT
    A = np.array([
        u1 * P1[2, :] - P1[0, :],
        v1 * P1[2, :] - P1[1, :],
        u2 * P2[2, :] - P2[0, :],
        v2 * P2[2, :] - P2[1, :]
    ])

    # SVD solution
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1, :]

    # Convert from homogeneous
    X = X[:3] / X[3]

    return X


def compute_reprojection_error(
    point_3d: np.ndarray,
    pixel_observed: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray
) -> float:
    """
    Compute reprojection error for a 3D point.

    Args:
        point_3d: 3D point in world coordinates
        pixel_observed: Observed 2D pixel coordinates
        R: 3x3 rotation matrix
        t: Translation vector
        K: 3x3 intrinsic matrix

    Returns:
        Reprojection error in pixels
    """
    point_cam = world_to_camera(point_3d, R, t)
    if point_cam[2] <= 0:
        return float('inf')

    pixel_projected = camera_to_pixel(point_cam, K)
    error = np.linalg.norm(pixel_projected - pixel_observed)

    return error


def compute_viewing_direction(
    camera_center: np.ndarray,
    point_3d: np.ndarray
) -> np.ndarray:
    """
    Compute normalized viewing direction from camera to point.

    Args:
        camera_center: Camera center in world coordinates
        point_3d: 3D point in world coordinates

    Returns:
        Normalized direction vector
    """
    direction = point_3d - camera_center
    return direction / np.linalg.norm(direction)


def compute_baseline(
    R1: np.ndarray, t1: np.ndarray,
    R2: np.ndarray, t2: np.ndarray
) -> float:
    """
    Compute baseline (distance) between two cameras.

    Args:
        R1: Rotation matrix of first camera
        t1: Translation of first camera
        R2: Rotation matrix of second camera
        t2: Translation of second camera

    Returns:
        Baseline distance
    """
    center1 = -R1.T @ t1
    center2 = -R2.T @ t2
    return np.linalg.norm(center2 - center1)
