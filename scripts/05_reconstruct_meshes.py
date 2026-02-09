"""
Mesh Reconstruction Script.

Converts point clouds to watertight meshes using Poisson or Ball Pivoting.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import logging
import json

logger = logging.getLogger(__name__)


def load_point_cloud(ply_path: str):
    """
    Load point cloud from PLY file.

    Args:
        ply_path: Path to PLY file

    Returns:
        Open3D point cloud object
    """
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(ply_path)
    logger.debug(f"Loaded {len(pcd.points)} points from {ply_path}")

    return pcd


def estimate_normals(
    pcd,
    config: Dict[str, Any]
):
    """
    Estimate normals for point cloud.

    Args:
        pcd: Open3D point cloud
        config: Normal estimation configuration

    Returns:
        Point cloud with normals
    """
    import open3d as o3d

    normal_config = config.get('meshing', {}).get('normal_estimation', {})
    radius = normal_config.get('radius', 0.1)
    max_nn = normal_config.get('max_nn', 30)

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius,
            max_nn=max_nn
        )
    )

    # Orient normals consistently
    pcd.orient_normals_consistent_tangent_plane(k=15)

    logger.debug("Estimated normals")

    return pcd


def poisson_reconstruction(
    pcd,
    config: Dict[str, Any]
):
    """
    Poisson surface reconstruction.

    Args:
        pcd: Open3D point cloud with normals
        config: Poisson configuration

    Returns:
        Open3D triangle mesh
    """
    import open3d as o3d

    poisson_config = config.get('meshing', {}).get('poisson', {})
    depth = poisson_config.get('depth', 9)
    width = poisson_config.get('width', 0)
    scale = poisson_config.get('scale', 1.1)
    linear_fit = poisson_config.get('linear_fit', False)

    logger.info(f"Running Poisson reconstruction (depth={depth})...")

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=depth,
        width=width,
        scale=scale,
        linear_fit=linear_fit
    )

    # Remove low-density vertices (cleanup)
    densities = np.asarray(densities)
    density_threshold = np.quantile(densities, 0.01)
    vertices_to_remove = densities < density_threshold
    mesh.remove_vertices_by_mask(vertices_to_remove)

    logger.info(f"Poisson mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    return mesh


def ball_pivoting_reconstruction(
    pcd,
    config: Dict[str, Any]
):
    """
    Ball Pivoting Algorithm surface reconstruction.

    Args:
        pcd: Open3D point cloud with normals
        config: Ball pivoting configuration

    Returns:
        Open3D triangle mesh
    """
    import open3d as o3d

    bp_config = config.get('meshing', {}).get('ball_pivoting', {})
    radii = bp_config.get('radii', [0.005, 0.01, 0.02, 0.04])

    logger.info(f"Running Ball Pivoting reconstruction (radii={radii})...")

    radii = o3d.utility.DoubleVector(radii)
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, radii
    )

    logger.info(f"BPA mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")

    return mesh


def clean_mesh(mesh):
    """
    Clean mesh by removing degenerate triangles and duplicates.

    Args:
        mesh: Open3D triangle mesh

    Returns:
        Cleaned mesh
    """
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()

    logger.debug("Cleaned mesh")

    return mesh


def simplify_mesh(
    mesh,
    target_reduction: float
):
    """
    Simplify mesh using quadric decimation.

    Args:
        mesh: Open3D triangle mesh
        target_reduction: Target reduction ratio (0.5 = keep 50%)

    Returns:
        Simplified mesh
    """
    import open3d as o3d

    target_triangles = int(len(mesh.triangles) * target_reduction)

    if target_triangles < 100:
        logger.debug("Mesh too small to simplify")
        return mesh

    mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)

    logger.debug(f"Simplified to {len(mesh.triangles)} triangles")

    return mesh


def transfer_colors(mesh, pcd):
    """
    Transfer colors from point cloud to mesh vertices.

    Args:
        mesh: Open3D triangle mesh
        pcd: Open3D point cloud with colors

    Returns:
        Mesh with vertex colors
    """
    import open3d as o3d

    if not pcd.has_colors():
        return mesh

    # Build KDTree for point cloud
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)

    mesh_vertices = np.asarray(mesh.vertices)
    pcd_colors = np.asarray(pcd.colors)
    mesh_colors = np.zeros_like(mesh_vertices)

    for i, vertex in enumerate(mesh_vertices):
        # Find nearest point in point cloud
        _, idx, _ = pcd_tree.search_knn_vector_3d(vertex, 1)
        mesh_colors[i] = pcd_colors[idx[0]]

    mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_colors)

    logger.debug("Transferred colors to mesh")

    return mesh


def reconstruct_mesh(
    pcd_path: str,
    output_path: str,
    method: str,
    config: Dict[str, Any]
) -> bool:
    """
    Reconstruct mesh from point cloud.

    Args:
        pcd_path: Path to input PLY file
        output_path: Path to output mesh file
        method: Reconstruction method ('poisson' or 'ball_pivoting')
        config: Configuration dictionary

    Returns:
        True if successful
    """
    import open3d as o3d

    try:
        # Load point cloud
        pcd = load_point_cloud(pcd_path)

        if len(pcd.points) < 100:
            logger.warning(f"Too few points ({len(pcd.points)}) for mesh reconstruction")
            return False

        # Estimate normals
        pcd = estimate_normals(pcd, config)

        # Reconstruct mesh
        if method == 'poisson':
            mesh = poisson_reconstruction(pcd, config)
        elif method == 'ball_pivoting':
            mesh = ball_pivoting_reconstruction(pcd, config)
        else:
            logger.error(f"Unknown method: {method}")
            return False

        # Clean mesh
        mesh_config = config.get('meshing', {})
        if mesh_config.get('clean_mesh', True):
            mesh = clean_mesh(mesh)

        # Simplify if configured
        simplify_config = mesh_config.get('simplification', {})
        if simplify_config.get('enabled', True):
            target = simplify_config.get('target_reduction', 0.5)
            mesh = simplify_mesh(mesh, target)

        # Transfer colors
        mesh = transfer_colors(mesh, pcd)

        # Compute vertex normals for rendering
        mesh.compute_vertex_normals()

        # Save mesh
        o3d.io.write_triangle_mesh(output_path, mesh)
        logger.info(f"Saved mesh to {output_path}")

        return True

    except Exception as e:
        logger.error(f"Error reconstructing mesh: {e}")
        return False


def reconstruct_all_objects(
    objects_dir: str,
    output_dir: str,
    config: Dict[str, Any]
) -> bool:
    """
    Reconstruct meshes for all extracted objects.

    Args:
        objects_dir: Directory containing object PLY files
        output_dir: Directory to save meshes
        config: Configuration dictionary

    Returns:
        True if successful
    """
    objects_dir = Path(objects_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata
    metadata_path = objects_dir / "metadata.json"
    if not metadata_path.exists():
        logger.error(f"Metadata not found: {metadata_path}")
        return False

    with open(metadata_path) as f:
        metadata = json.load(f)

    objects = metadata.get('objects', [])
    if not objects:
        logger.warning("No objects found in metadata")
        return False

    method = config.get('meshing', {}).get('method', 'poisson')
    logger.info(f"Reconstructing {len(objects)} objects using {method}")

    success_count = 0
    mesh_metadata = []

    for obj in objects:
        filename = obj['filename']
        pcd_path = objects_dir / filename

        if not pcd_path.exists():
            logger.warning(f"Object file not found: {pcd_path}")
            continue

        # Generate mesh filename
        mesh_filename = filename.replace('.ply', '_mesh.obj')
        mesh_path = output_dir / mesh_filename

        logger.info(f"Processing {filename}...")

        if reconstruct_mesh(str(pcd_path), str(mesh_path), method, config):
            success_count += 1

            # Update metadata
            obj_meta = obj.copy()
            obj_meta['mesh_filename'] = mesh_filename
            mesh_metadata.append(obj_meta)

    # Save mesh metadata
    mesh_metadata_path = output_dir / "metadata.json"
    with open(mesh_metadata_path, 'w') as f:
        json.dump({
            'meshes': mesh_metadata,
            'total_meshes': len(mesh_metadata),
            'method': method,
        }, f, indent=2)

    logger.info(f"Successfully reconstructed {success_count}/{len(objects)} meshes")

    return success_count > 0


def main():
    """Command-line entry point."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Reconstruct meshes from point clouds")
    parser.add_argument("--input", required=True, help="Path to objects directory")
    parser.add_argument("--output", required=True, help="Path to output meshes directory")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--method", choices=['poisson', 'ball_pivoting'],
                       help="Override reconstruction method")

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

    # Override method if specified
    if args.method:
        if 'meshing' not in config:
            config['meshing'] = {}
        config['meshing']['method'] = args.method

    # Run reconstruction
    success = reconstruct_all_objects(args.input, args.output, config)

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
