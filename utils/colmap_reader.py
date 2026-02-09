"""
COLMAP file reader utilities.

Functions to parse COLMAP output files including cameras, images,
points3D, and binary depth maps.
"""

import struct
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np


class Camera:
    """Represents a COLMAP camera model."""

    def __init__(
        self,
        camera_id: int,
        model: str,
        width: int,
        height: int,
        params: np.ndarray
    ):
        """
        Initialize camera.

        Args:
            camera_id: Unique camera identifier
            model: Camera model type (SIMPLE_PINHOLE, SIMPLE_RADIAL, etc.)
            width: Image width in pixels
            height: Image height in pixels
            params: Camera parameters array
        """
        self.camera_id = camera_id
        self.model = model
        self.width = width
        self.height = height
        self.params = params

    @property
    def fx(self) -> float:
        """Focal length x."""
        return self.params[0]

    @property
    def fy(self) -> float:
        """Focal length y (same as fx for simple models)."""
        if self.model in ["SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"]:
            return self.params[0]
        return self.params[1]

    @property
    def cx(self) -> float:
        """Principal point x."""
        if self.model == "SIMPLE_PINHOLE":
            return self.params[1]
        elif self.model in ["SIMPLE_RADIAL", "RADIAL"]:
            return self.params[1]
        elif self.model == "PINHOLE":
            return self.params[2]
        return self.params[2]

    @property
    def cy(self) -> float:
        """Principal point y."""
        if self.model == "SIMPLE_PINHOLE":
            return self.params[2]
        elif self.model in ["SIMPLE_RADIAL", "RADIAL"]:
            return self.params[2]
        elif self.model == "PINHOLE":
            return self.params[3]
        return self.params[3]

    @property
    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)


class Image:
    """Represents a COLMAP image with pose."""

    def __init__(
        self,
        image_id: int,
        qvec: np.ndarray,
        tvec: np.ndarray,
        camera_id: int,
        name: str,
        xys: Optional[np.ndarray] = None,
        point3D_ids: Optional[np.ndarray] = None
    ):
        """
        Initialize image.

        Args:
            image_id: Unique image identifier
            qvec: Quaternion rotation (w, x, y, z)
            tvec: Translation vector
            camera_id: Associated camera ID
            name: Image filename
            xys: 2D keypoint coordinates
            point3D_ids: 3D point IDs for each keypoint
        """
        self.image_id = image_id
        self.qvec = qvec
        self.tvec = tvec
        self.camera_id = camera_id
        self.name = name
        self.xys = xys
        self.point3D_ids = point3D_ids

    @property
    def R(self) -> np.ndarray:
        """3x3 rotation matrix from quaternion."""
        return qvec_to_rotmat(self.qvec)

    @property
    def t(self) -> np.ndarray:
        """Translation vector."""
        return self.tvec

    @property
    def camera_center(self) -> np.ndarray:
        """Camera center in world coordinates."""
        return -self.R.T @ self.tvec


class Point3D:
    """Represents a 3D point from COLMAP."""

    def __init__(
        self,
        point3D_id: int,
        xyz: np.ndarray,
        rgb: np.ndarray,
        error: float,
        image_ids: np.ndarray,
        point2D_idxs: np.ndarray
    ):
        """
        Initialize 3D point.

        Args:
            point3D_id: Unique point identifier
            xyz: 3D coordinates
            rgb: RGB color (0-255)
            error: Reprojection error
            image_ids: Image IDs where point is visible
            point2D_idxs: 2D keypoint indices in each image
        """
        self.point3D_id = point3D_id
        self.xyz = xyz
        self.rgb = rgb
        self.error = error
        self.image_ids = image_ids
        self.point2D_idxs = point2D_idxs


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to rotation matrix.

    Args:
        qvec: Quaternion (w, x, y, z)

    Returns:
        3x3 rotation matrix
    """
    w, x, y, z = qvec
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ], dtype=np.float64)


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """
    Convert rotation matrix to quaternion.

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


# Camera model parameter counts
CAMERA_MODEL_PARAMS = {
    "SIMPLE_PINHOLE": 3,
    "PINHOLE": 4,
    "SIMPLE_RADIAL": 4,
    "RADIAL": 5,
    "OPENCV": 8,
    "OPENCV_FISHEYE": 8,
    "FULL_OPENCV": 12,
    "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4,
    "RADIAL_FISHEYE": 5,
    "THIN_PRISM_FISHEYE": 12,
}


def read_cameras_text(path: str) -> Dict[int, Camera]:
    """
    Read cameras.txt file from COLMAP.

    Args:
        path: Path to cameras.txt

    Returns:
        Dictionary mapping camera_id to Camera objects
    """
    cameras = {}

    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            parts = line.split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = np.array([float(x) for x in parts[4:]], dtype=np.float64)

            cameras[camera_id] = Camera(camera_id, model, width, height, params)

    return cameras


def read_images_text(path: str) -> Dict[int, Image]:
    """
    Read images.txt file from COLMAP.

    Args:
        path: Path to images.txt

    Returns:
        Dictionary mapping image_id to Image objects
    """
    images = {}

    with open(path, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith('#'):
            i += 1
            continue

        # First line: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
        parts = line.split()
        image_id = int(parts[0])
        qvec = np.array([float(parts[1]), float(parts[2]),
                         float(parts[3]), float(parts[4])], dtype=np.float64)
        tvec = np.array([float(parts[5]), float(parts[6]),
                         float(parts[7])], dtype=np.float64)
        camera_id = int(parts[8])
        name = parts[9]

        # Second line: POINTS2D (x, y, point3D_id) ...
        i += 1
        if i < len(lines):
            points_line = lines[i].strip()
            if points_line and not points_line.startswith('#'):
                points_parts = points_line.split()
                num_points = len(points_parts) // 3
                if num_points > 0:
                    xys = np.zeros((num_points, 2), dtype=np.float64)
                    point3D_ids = np.zeros(num_points, dtype=np.int64)
                    for j in range(num_points):
                        xys[j, 0] = float(points_parts[3*j])
                        xys[j, 1] = float(points_parts[3*j + 1])
                        point3D_ids[j] = int(points_parts[3*j + 2])
                else:
                    xys = None
                    point3D_ids = None
            else:
                xys = None
                point3D_ids = None
        else:
            xys = None
            point3D_ids = None

        images[image_id] = Image(image_id, qvec, tvec, camera_id, name, xys, point3D_ids)
        i += 1

    return images


def read_points3D_text(path: str) -> Dict[int, Point3D]:
    """
    Read points3D.txt file from COLMAP.

    Args:
        path: Path to points3D.txt

    Returns:
        Dictionary mapping point3D_id to Point3D objects
    """
    points3D = {}

    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            parts = line.split()
            point3D_id = int(parts[0])
            xyz = np.array([float(parts[1]), float(parts[2]),
                           float(parts[3])], dtype=np.float64)
            rgb = np.array([int(parts[4]), int(parts[5]),
                           int(parts[6])], dtype=np.uint8)
            error = float(parts[7])

            # Track information
            track = parts[8:]
            num_track = len(track) // 2
            image_ids = np.zeros(num_track, dtype=np.int64)
            point2D_idxs = np.zeros(num_track, dtype=np.int64)
            for j in range(num_track):
                image_ids[j] = int(track[2*j])
                point2D_idxs[j] = int(track[2*j + 1])

            points3D[point3D_id] = Point3D(
                point3D_id, xyz, rgb, error, image_ids, point2D_idxs
            )

    return points3D


def read_depth_map_binary(path: str) -> Tuple[np.ndarray, int, int, int]:
    """
    Read COLMAP binary depth map (.geometric.bin or .photometric.bin).

    Args:
        path: Path to depth map binary file

    Returns:
        Tuple of (depth_map, width, height, channels)
    """
    with open(path, 'rb') as f:
        # Read header
        width = struct.unpack('<i', f.read(4))[0]
        height = struct.unpack('<i', f.read(4))[0]
        channels = struct.unpack('<i', f.read(4))[0]

        # Read depth values
        num_pixels = width * height * channels
        depth_data = struct.unpack('<' + 'f' * num_pixels,
                                   f.read(4 * num_pixels))

        depth_map = np.array(depth_data, dtype=np.float32)
        depth_map = depth_map.reshape((height, width, channels))

        if channels == 1:
            depth_map = depth_map.squeeze(-1)

    return depth_map, width, height, channels


def read_ply(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read PLY point cloud file.

    Args:
        path: Path to PLY file

    Returns:
        Tuple of (points, colors) as numpy arrays
    """
    with open(path, 'rb') as f:
        # Read header
        header_lines = []
        while True:
            line = f.readline().decode('utf-8').strip()
            header_lines.append(line)
            if line == 'end_header':
                break

        # Parse header
        vertex_count = 0
        properties = []
        is_binary = False

        for line in header_lines:
            if line.startswith('element vertex'):
                vertex_count = int(line.split()[-1])
            elif line.startswith('property'):
                parts = line.split()
                properties.append((parts[-1], parts[1]))
            elif 'binary' in line:
                is_binary = True

        # Read data
        points = np.zeros((vertex_count, 3), dtype=np.float32)
        colors = np.zeros((vertex_count, 3), dtype=np.uint8)

        if is_binary:
            for i in range(vertex_count):
                for prop_name, prop_type in properties:
                    if prop_type == 'float':
                        value = struct.unpack('<f', f.read(4))[0]
                    elif prop_type == 'uchar':
                        value = struct.unpack('B', f.read(1))[0]
                    else:
                        continue

                    if prop_name == 'x':
                        points[i, 0] = value
                    elif prop_name == 'y':
                        points[i, 1] = value
                    elif prop_name == 'z':
                        points[i, 2] = value
                    elif prop_name == 'red':
                        colors[i, 0] = value
                    elif prop_name == 'green':
                        colors[i, 1] = value
                    elif prop_name == 'blue':
                        colors[i, 2] = value
        else:
            for i in range(vertex_count):
                line = f.readline().decode('utf-8').strip().split()
                for j, (prop_name, _) in enumerate(properties):
                    value = float(line[j])
                    if prop_name == 'x':
                        points[i, 0] = value
                    elif prop_name == 'y':
                        points[i, 1] = value
                    elif prop_name == 'z':
                        points[i, 2] = value
                    elif prop_name == 'red':
                        colors[i, 0] = int(value)
                    elif prop_name == 'green':
                        colors[i, 1] = int(value)
                    elif prop_name == 'blue':
                        colors[i, 2] = int(value)

    return points, colors
