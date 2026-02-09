"""
Visualization utilities for debugging.

Functions to visualize point clouds, masks, camera poses, and intermediate results.
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import cv2


# Color palette for different object categories
CATEGORY_COLORS = {
    "lamp": (255, 255, 0),       # Yellow
    "chair": (0, 255, 0),        # Green
    "table": (139, 69, 19),      # Brown
    "sofa": (255, 0, 255),       # Magenta
    "desk": (165, 42, 42),       # Dark brown
    "bed": (255, 192, 203),      # Pink
    "cabinet": (128, 128, 0),    # Olive
    "shelf": (0, 128, 128),      # Teal
    "plant": (34, 139, 34),      # Forest green
    "monitor": (70, 130, 180),   # Steel blue
    "keyboard": (192, 192, 192), # Silver
    "book": (255, 165, 0),       # Orange
    "picture frame": (75, 0, 130), # Indigo
    "window": (135, 206, 235),   # Sky blue
    "door": (210, 180, 140),     # Tan
    "floor": (169, 169, 169),    # Dark gray
    "wall": (211, 211, 211),     # Light gray
    "ceiling": (245, 245, 245),  # White smoke
    "unknown": (128, 128, 128),  # Gray
}


def get_color_for_label(label: str) -> Tuple[int, int, int]:
    """
    Get RGB color for a category label.

    Args:
        label: Category label string

    Returns:
        RGB tuple (0-255)
    """
    label_lower = label.lower()
    for key, color in CATEGORY_COLORS.items():
        if key in label_lower:
            return color
    return CATEGORY_COLORS.get("unknown", (128, 128, 128))


def generate_distinct_colors(n: int) -> List[Tuple[int, int, int]]:
    """
    Generate n visually distinct colors.

    Args:
        n: Number of colors to generate

    Returns:
        List of RGB tuples
    """
    colors = []
    for i in range(n):
        hue = i / n
        # Convert HSV to RGB
        h = hue * 6
        x = 1 - abs(h % 2 - 1)
        if h < 1:
            r, g, b = 1, x, 0
        elif h < 2:
            r, g, b = x, 1, 0
        elif h < 3:
            r, g, b = 0, 1, x
        elif h < 4:
            r, g, b = 0, x, 1
        elif h < 5:
            r, g, b = x, 0, 1
        else:
            r, g, b = 1, 0, x

        colors.append((int(r * 255), int(g * 255), int(b * 255)))

    return colors


def visualize_masks(
    image: np.ndarray,
    masks: List[Dict],
    output_path: str,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Overlay segmentation masks on image.

    Args:
        image: RGB image (H, W, 3)
        masks: List of mask dictionaries with 'mask', 'label', 'confidence'
        output_path: Path to save visualization
        alpha: Transparency for mask overlay

    Returns:
        Visualization image
    """
    vis = image.copy()

    for mask_info in masks:
        mask = mask_info['mask']
        label = mask_info.get('label', 'unknown')
        confidence = mask_info.get('confidence', 0.0)
        color = get_color_for_label(label)

        # Create colored overlay
        overlay = np.zeros_like(vis)
        overlay[mask] = color

        # Blend with original image
        vis = np.where(mask[:, :, np.newaxis],
                       (alpha * overlay + (1 - alpha) * vis).astype(np.uint8),
                       vis)

        # Add label text
        if 'bbox' in mask_info:
            x, y, w, h = mask_info['bbox']
            text = f"{label}: {confidence:.2f}"
            cv2.putText(vis, text, (int(x), int(y) - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Save visualization
    cv2.imwrite(output_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

    return vis


def visualize_point_cloud_by_labels(
    points: np.ndarray,
    labels: np.ndarray,
    output_path: str
):
    """
    Create point cloud visualization colored by labels.
    Saves as PLY file.

    Args:
        points: 3D points (N, 3)
        labels: Label strings (N,)
        output_path: Path to save PLY file
    """
    # Get colors for each point
    colors = np.zeros((len(points), 3), dtype=np.uint8)
    for i, label in enumerate(labels):
        colors[i] = get_color_for_label(str(label))

    # Write PLY file
    write_ply(output_path, points, colors)


def write_ply(path: str, points: np.ndarray, colors: np.ndarray):
    """
    Write point cloud to PLY file.

    Args:
        path: Output path
        points: 3D coordinates (N, 3)
        colors: RGB colors (N, 3)
    """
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

    with open(path, 'w') as f:
        f.write(header)
        for i in range(n):
            f.write(f"{points[i, 0]:.6f} {points[i, 1]:.6f} {points[i, 2]:.6f} "
                   f"{colors[i, 0]} {colors[i, 1]} {colors[i, 2]}\n")


def visualize_camera_poses(
    cameras: List[Dict],
    output_path: str,
    scale: float = 0.1
):
    """
    Create visualization of camera poses as colored frustums.
    Saves as PLY file.

    Args:
        cameras: List of camera dicts with 'R', 't', 'name'
        output_path: Path to save PLY file
        scale: Size of camera frustums
    """
    points = []
    colors = []

    # Camera frustum template (5 points: center + 4 corners)
    frustum = np.array([
        [0, 0, 0],        # Camera center
        [-1, -1, 2],      # Top-left
        [1, -1, 2],       # Top-right
        [1, 1, 2],        # Bottom-right
        [-1, 1, 2],       # Bottom-left
    ]) * scale

    camera_colors = generate_distinct_colors(len(cameras))

    for i, cam in enumerate(cameras):
        R = cam['R']
        t = cam['t']
        color = camera_colors[i]

        # Camera center in world coordinates
        center = -R.T @ t

        # Transform frustum to world coordinates
        frustum_world = (R.T @ frustum.T).T + center

        # Add points
        for p in frustum_world:
            points.append(p)
            colors.append(color)

        # Add lines as dense points
        edges = [(0, 1), (0, 2), (0, 3), (0, 4),
                 (1, 2), (2, 3), (3, 4), (4, 1)]
        for e in edges:
            for t in np.linspace(0, 1, 10):
                p = frustum_world[e[0]] * (1 - t) + frustum_world[e[1]] * t
                points.append(p)
                colors.append(color)

    points = np.array(points)
    colors = np.array(colors, dtype=np.uint8)

    write_ply(output_path, points, colors)


def save_progress_images(
    data: Dict,
    stage_name: str,
    output_dir: str
):
    """
    Save intermediate results for debugging.

    Args:
        data: Dictionary of data to visualize
        stage_name: Name of pipeline stage
        output_dir: Directory to save images
    """
    output_dir = Path(output_dir) / "progress" / stage_name
    output_dir.mkdir(parents=True, exist_ok=True)

    for key, value in data.items():
        if isinstance(value, np.ndarray):
            if value.ndim == 2:
                # Grayscale or depth map
                if value.dtype in [np.float32, np.float64]:
                    # Normalize for visualization
                    valid = value > 0
                    if np.any(valid):
                        min_val = value[valid].min()
                        max_val = value[valid].max()
                        vis = np.zeros_like(value)
                        vis[valid] = (value[valid] - min_val) / (max_val - min_val + 1e-6)
                        vis = (vis * 255).astype(np.uint8)
                        vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
                        cv2.imwrite(str(output_dir / f"{key}.png"), vis)
                else:
                    cv2.imwrite(str(output_dir / f"{key}.png"), value)
            elif value.ndim == 3:
                if value.shape[2] == 3:
                    cv2.imwrite(str(output_dir / f"{key}.png"),
                               cv2.cvtColor(value, cv2.COLOR_RGB2BGR))
                elif value.shape[2] == 4:
                    cv2.imwrite(str(output_dir / f"{key}.png"),
                               cv2.cvtColor(value, cv2.COLOR_RGBA2BGRA))


def create_comparison_image(
    images: List[np.ndarray],
    titles: List[str],
    output_path: str,
    max_width: int = 1920
):
    """
    Create side-by-side comparison of images.

    Args:
        images: List of images to compare
        titles: List of titles for each image
        output_path: Path to save comparison
        max_width: Maximum output width
    """
    n = len(images)
    if n == 0:
        return

    # Resize images to same height
    heights = [img.shape[0] for img in images]
    min_height = min(heights)

    resized = []
    for img in images:
        scale = min_height / img.shape[0]
        new_w = int(img.shape[1] * scale)
        resized.append(cv2.resize(img, (new_w, min_height)))

    # Add titles
    titled = []
    for img, title in zip(resized, titles):
        # Add title bar
        bar_height = 30
        bar = np.zeros((bar_height, img.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar, title, (5, 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        titled.append(np.vstack([bar, img]))

    # Concatenate horizontally
    comparison = np.hstack(titled)

    # Resize if too wide
    if comparison.shape[1] > max_width:
        scale = max_width / comparison.shape[1]
        comparison = cv2.resize(comparison,
                               (max_width, int(comparison.shape[0] * scale)))

    cv2.imwrite(output_path, comparison)


def visualize_object_instances(
    points: np.ndarray,
    labels: np.ndarray,
    instance_ids: np.ndarray,
    output_path: str
):
    """
    Visualize point cloud colored by object instance.

    Args:
        points: 3D points (N, 3)
        labels: Category labels (N,)
        instance_ids: Instance IDs (N,)
        output_path: Path to save PLY file
    """
    unique_instances = np.unique(instance_ids)
    instance_colors = generate_distinct_colors(len(unique_instances))
    instance_to_color = {inst: color for inst, color in
                        zip(unique_instances, instance_colors)}

    colors = np.array([instance_to_color[inst] for inst in instance_ids],
                     dtype=np.uint8)

    write_ply(output_path, points, colors)


def create_mesh_preview(
    mesh_path: str,
    output_path: str,
    resolution: Tuple[int, int] = (800, 600)
):
    """
    Create a preview image of a mesh from multiple viewpoints.
    Requires Open3D for rendering.

    Args:
        mesh_path: Path to mesh file
        output_path: Path to save preview image
        resolution: Output image resolution
    """
    try:
        import open3d as o3d

        mesh = o3d.io.read_triangle_mesh(mesh_path)
        mesh.compute_vertex_normals()

        # Create visualizer
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=resolution[0], height=resolution[1], visible=False)
        vis.add_geometry(mesh)

        # Set view
        ctr = vis.get_view_control()
        ctr.set_zoom(0.8)

        # Render
        vis.poll_events()
        vis.update_renderer()

        # Capture
        image = vis.capture_screen_float_buffer(do_render=True)
        image = np.asarray(image) * 255
        image = image.astype(np.uint8)

        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        vis.destroy_window()

    except ImportError:
        print("Open3D not available for mesh preview")
    except Exception as e:
        print(f"Error creating mesh preview: {e}")
