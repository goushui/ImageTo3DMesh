"""
Export Script.

Exports meshes in formats suitable for Unreal Engine, ROS, and other applications.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
import json
import shutil

logger = logging.getLogger(__name__)


def load_mesh(mesh_path: str):
    """
    Load mesh using trimesh.

    Args:
        mesh_path: Path to mesh file

    Returns:
        Trimesh object
    """
    import trimesh

    mesh = trimesh.load(mesh_path)
    logger.debug(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

    return mesh


def convert_coordinate_system(
    mesh,
    from_sys: str,
    to_sys: str,
    scale: float = 1.0
):
    """
    Convert mesh between coordinate systems.

    Args:
        mesh: Trimesh object
        from_sys: Source coordinate system
        to_sys: Target coordinate system
        scale: Scale factor

    Returns:
        Transformed mesh
    """
    import trimesh

    # Define coordinate transformations
    # OpenCV/COLMAP: Y-down, Z-forward (right-handed)
    # Unreal: Z-up, X-forward (left-handed)
    # ROS: Z-up, X-forward (right-handed)

    transform = np.eye(4)

    if from_sys == 'colmap' and to_sys == 'unreal':
        # Rotate -90 degrees around X, then flip Y for left-handed
        transform[:3, :3] = np.array([
            [1, 0, 0],
            [0, 0, 1],
            [0, -1, 0]
        ])
    elif from_sys == 'colmap' and to_sys == 'ros':
        # Rotate -90 degrees around X
        transform[:3, :3] = np.array([
            [1, 0, 0],
            [0, 0, -1],
            [0, 1, 0]
        ])
    elif from_sys == 'unreal' and to_sys == 'ros':
        # Flip Y axis for handedness
        transform[:3, :3] = np.array([
            [1, 0, 0],
            [0, -1, 0],
            [0, 0, 1]
        ])

    # Apply scale
    transform[:3, :3] *= scale

    mesh.apply_transform(transform)

    return mesh


def generate_collision_mesh(mesh):
    """
    Generate simplified convex hull for physics collision.

    Args:
        mesh: Trimesh object

    Returns:
        Convex hull mesh
    """
    import trimesh

    try:
        hull = mesh.convex_hull
        logger.debug(f"Collision mesh: {len(hull.vertices)} vertices")
        return hull
    except Exception as e:
        logger.warning(f"Could not generate convex hull: {e}")
        return mesh


def export_obj(mesh, output_path: str):
    """Export mesh to OBJ format."""
    mesh.export(output_path, file_type='obj')
    logger.debug(f"Exported OBJ: {output_path}")


def export_stl(mesh, output_path: str):
    """Export mesh to STL format."""
    mesh.export(output_path, file_type='stl')
    logger.debug(f"Exported STL: {output_path}")


def export_fbx(mesh, output_path: str):
    """
    Export mesh to FBX format.
    Note: Requires additional dependencies for FBX support.
    Falls back to OBJ if FBX not available.
    """
    try:
        mesh.export(output_path, file_type='fbx')
        logger.debug(f"Exported FBX: {output_path}")
    except Exception as e:
        logger.warning(f"FBX export failed ({e}), using OBJ instead")
        obj_path = output_path.replace('.fbx', '.obj')
        mesh.export(obj_path, file_type='obj')
        logger.debug(f"Exported OBJ: {obj_path}")


def generate_urdf(
    object_name: str,
    mesh_filename: str,
    center: List[float],
    dimensions: List[float],
    output_path: str
):
    """
    Generate URDF file for ROS.

    Args:
        object_name: Object name
        mesh_filename: Name of mesh file
        center: Object center [x, y, z]
        dimensions: Object dimensions [x, y, z]
        output_path: Path to save URDF
    """
    # Estimate mass from dimensions (rough approximation)
    volume = dimensions[0] * dimensions[1] * dimensions[2]
    mass = max(0.1, volume * 500)  # Assume 500 kg/m^3 density

    # Estimate inertia (box approximation)
    ix = mass / 12 * (dimensions[1]**2 + dimensions[2]**2)
    iy = mass / 12 * (dimensions[0]**2 + dimensions[2]**2)
    iz = mass / 12 * (dimensions[0]**2 + dimensions[1]**2)

    urdf_content = f"""<?xml version="1.0"?>
<robot name="{object_name}">
  <link name="{object_name}_link">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="package://meshes/{mesh_filename}"/>
      </geometry>
      <material name="default">
        <color rgba="0.8 0.8 0.8 1.0"/>
      </material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="package://meshes/{mesh_filename}"/>
      </geometry>
    </collision>
    <inertial>
      <origin xyz="{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}" rpy="0 0 0"/>
      <mass value="{mass:.4f}"/>
      <inertia ixx="{ix:.6f}" ixy="0" ixz="0" iyy="{iy:.6f}" iyz="0" izz="{iz:.6f}"/>
    </inertial>
  </link>
</robot>
"""

    with open(output_path, 'w') as f:
        f.write(urdf_content)

    logger.debug(f"Generated URDF: {output_path}")


def compute_spatial_relationships(
    objects: List[Dict]
) -> List[Dict]:
    """
    Compute spatial relationships between objects.

    Args:
        objects: List of object metadata

    Returns:
        List of relationship dictionaries
    """
    relationships = []

    for i, obj1 in enumerate(objects):
        center1 = np.array(obj1['center'])

        for j, obj2 in enumerate(objects):
            if i >= j:
                continue

            center2 = np.array(obj2['center'])
            distance = np.linalg.norm(center2 - center1)

            # Proximity relationship
            if distance < 1.0:  # Within 1 meter
                relationships.append({
                    'type': 'near',
                    'object1': f"{obj1['category']}_{obj1['instance_id']}",
                    'object2': f"{obj2['category']}_{obj2['instance_id']}",
                    'distance': float(distance)
                })

            # Vertical relationships
            height_diff = center2[2] - center1[2]  # Assuming Z is up
            if abs(height_diff) > 0.1 and distance < 0.5:
                if height_diff > 0:
                    rel_type = 'below'
                    above_obj = f"{obj2['category']}_{obj2['instance_id']}"
                    below_obj = f"{obj1['category']}_{obj1['instance_id']}"
                else:
                    rel_type = 'above'
                    above_obj = f"{obj1['category']}_{obj1['instance_id']}"
                    below_obj = f"{obj2['category']}_{obj2['instance_id']}"

                relationships.append({
                    'type': rel_type,
                    'object1': above_obj,
                    'object2': below_obj,
                    'height_difference': abs(float(height_diff))
                })

    return relationships


def generate_scene_graph(
    metadata_path: str,
    output_path: str
):
    """
    Generate scene graph with object relationships.

    Args:
        metadata_path: Path to object metadata JSON
        output_path: Path to save scene graph
    """
    with open(metadata_path) as f:
        metadata = json.load(f)

    objects = metadata.get('meshes', metadata.get('objects', []))

    # Compute relationships
    relationships = compute_spatial_relationships(objects)

    scene_graph = {
        'objects': [
            {
                'id': f"{obj['category']}_{obj['instance_id']}",
                'category': obj['category'],
                'center': obj['center'],
                'dimensions': obj['dimensions'],
            }
            for obj in objects
        ],
        'relationships': relationships,
        'total_objects': len(objects),
        'total_relationships': len(relationships),
    }

    with open(output_path, 'w') as f:
        json.dump(scene_graph, f, indent=2)

    logger.info(f"Generated scene graph with {len(relationships)} relationships")


def export_for_unreal(
    mesh_path: str,
    output_dir: str,
    object_name: str,
    config: Dict[str, Any]
) -> bool:
    """
    Export mesh for Unreal Engine.

    Args:
        mesh_path: Path to source mesh
        output_dir: Output directory
        object_name: Object name
        config: Export configuration

    Returns:
        True if successful
    """
    import trimesh

    try:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load mesh
        mesh = load_mesh(mesh_path)

        # Convert coordinate system
        unreal_config = config.get('export', {}).get('coordinate_systems', {}).get('unreal', {})
        scale = unreal_config.get('scale', 100)  # meters to centimeters

        mesh = convert_coordinate_system(mesh, 'colmap', 'unreal', scale)

        # Export visual mesh
        visual_path = output_dir / f"{object_name}.fbx"
        export_fbx(mesh, str(visual_path))

        # Generate and export collision mesh
        if config.get('export', {}).get('generate_collision_mesh', True):
            collision = generate_collision_mesh(mesh)
            collision_path = output_dir / f"{object_name}_collision.fbx"
            export_fbx(collision, str(collision_path))

        return True

    except Exception as e:
        logger.error(f"Error exporting for Unreal: {e}")
        return False


def export_for_ros(
    mesh_path: str,
    output_dir: str,
    object_name: str,
    metadata: Dict,
    config: Dict[str, Any]
) -> bool:
    """
    Export mesh for ROS.

    Args:
        mesh_path: Path to source mesh
        output_dir: Output directory
        object_name: Object name
        metadata: Object metadata
        config: Export configuration

    Returns:
        True if successful
    """
    import trimesh

    try:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load mesh
        mesh = load_mesh(mesh_path)

        # Convert coordinate system
        ros_config = config.get('export', {}).get('coordinate_systems', {}).get('ros', {})
        scale = ros_config.get('scale', 1.0)

        mesh = convert_coordinate_system(mesh, 'colmap', 'ros', scale)

        # Export STL
        stl_path = output_dir / f"{object_name}.stl"
        export_stl(mesh, str(stl_path))

        # Generate URDF
        urdf_path = output_dir / f"{object_name}.urdf"
        generate_urdf(
            object_name,
            f"{object_name}.stl",
            metadata.get('center', [0, 0, 0]),
            metadata.get('dimensions', [1, 1, 1]),
            str(urdf_path)
        )

        return True

    except Exception as e:
        logger.error(f"Error exporting for ROS: {e}")
        return False


def export_all(
    meshes_dir: str,
    output_dir: str,
    config: Dict[str, Any]
) -> bool:
    """
    Export all meshes in configured formats.

    Args:
        meshes_dir: Directory containing mesh files
        output_dir: Output directory
        config: Configuration dictionary

    Returns:
        True if successful
    """
    meshes_dir = Path(meshes_dir)
    output_dir = Path(output_dir)

    # Load metadata
    metadata_path = meshes_dir / "metadata.json"
    if not metadata_path.exists():
        logger.error(f"Metadata not found: {metadata_path}")
        return False

    with open(metadata_path) as f:
        metadata = json.load(f)

    meshes = metadata.get('meshes', [])
    if not meshes:
        logger.warning("No meshes found in metadata")
        return False

    export_config = config.get('export', {})
    formats = export_config.get('formats', ['obj'])

    logger.info(f"Exporting {len(meshes)} meshes in formats: {formats}")

    # Create output directories
    unreal_dir = output_dir / "unreal"
    ros_dir = output_dir / "ros"

    success_count = 0

    for mesh_meta in meshes:
        mesh_filename = mesh_meta.get('mesh_filename')
        if not mesh_filename:
            continue

        mesh_path = meshes_dir / mesh_filename
        if not mesh_path.exists():
            logger.warning(f"Mesh not found: {mesh_path}")
            continue

        object_name = f"{mesh_meta['category']}_{mesh_meta['instance_id']}"

        # Export for Unreal
        if 'fbx' in formats:
            if export_for_unreal(str(mesh_path), str(unreal_dir), object_name, config):
                success_count += 1

        # Export for ROS
        if 'stl' in formats:
            if export_for_ros(str(mesh_path), str(ros_dir), object_name, mesh_meta, config):
                success_count += 1

        # Export OBJ (generic)
        if 'obj' in formats:
            obj_dir = output_dir / "obj"
            obj_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(mesh_path, obj_dir / mesh_filename)

    # Generate scene graph
    if export_config.get('generate_scene_graph', True):
        scene_graph_path = output_dir / "scene_graph.json"
        generate_scene_graph(str(metadata_path), str(scene_graph_path))

    logger.info(f"Export complete. Output saved to {output_dir}")

    return success_count > 0


def main():
    """Command-line entry point."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Export meshes for various applications")
    parser.add_argument("--input", required=True, help="Path to meshes directory")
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

    # Run export
    success = export_all(args.input, args.output, config)

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
