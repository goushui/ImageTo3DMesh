"""
COLMAP 3D Reconstruction Script.

Runs COLMAP to obtain camera poses and dense point cloud from images.
"""

import subprocess
import shutil
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def check_colmap_installed() -> bool:
    """Check if COLMAP is installed and accessible."""
    try:
        result = subprocess.run(
            ["colmap", "--help"],
            capture_output=True,
            text=True
        )
        return result.returncode == 0
    except FileNotFoundError:
        return False


def run_command(cmd: list, description: str) -> bool:
    """
    Run a shell command with logging.

    Args:
        cmd: Command and arguments
        description: Description for logging

    Returns:
        True if successful
    """
    logger.info(f"Running: {description}")
    logger.debug(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            logger.error(f"Command failed: {result.stderr}")
            return False

        logger.debug(result.stdout)
        return True

    except Exception as e:
        logger.error(f"Error running command: {e}")
        return False


def run_feature_extraction(
    database_path: str,
    image_path: str,
    config: Dict[str, Any]
) -> bool:
    """
    Extract SIFT features from images.

    Args:
        database_path: Path to COLMAP database
        image_path: Path to input images
        config: Feature extraction configuration

    Returns:
        True if successful
    """
    fe_config = config.get('colmap', {}).get('feature_extraction', {})

    cmd = [
        "colmap", "feature_extractor",
        "--database_path", database_path,
        "--image_path", image_path,
        "--ImageReader.camera_model", fe_config.get('camera_model', 'SIMPLE_RADIAL'),
    ]

    if fe_config.get('single_camera', True):
        cmd.extend(["--ImageReader.single_camera", "1"])

    if fe_config.get('image_list_path'):
        cmd.extend(["--image_list_path", fe_config['image_list_path']])

    return run_command(cmd, "Feature extraction")


def run_feature_matching(
    database_path: str,
    config: Dict[str, Any]
) -> bool:
    """
    Match features between images.

    Args:
        database_path: Path to COLMAP database
        config: Matching configuration

    Returns:
        True if successful
    """
    match_config = config.get('colmap', {}).get('matching', {})
    match_type = match_config.get('type', 'exhaustive')

    if match_type == 'exhaustive':
        cmd = [
            "colmap", "exhaustive_matcher",
            "--database_path", database_path,
        ]
    elif match_type == 'sequential':
        cmd = [
            "colmap", "sequential_matcher",
            "--database_path", database_path,
        ]
    elif match_type == 'vocab_tree':
        cmd = [
            "colmap", "vocab_tree_matcher",
            "--database_path", database_path,
        ]
    else:
        logger.error(f"Unknown matching type: {match_type}")
        return False

    return run_command(cmd, f"{match_type} feature matching")


def run_sparse_reconstruction(
    database_path: str,
    image_path: str,
    output_path: str,
    config: Dict[str, Any]
) -> bool:
    """
    Run Structure from Motion to get camera poses.

    Args:
        database_path: Path to COLMAP database
        image_path: Path to input images
        output_path: Path to output sparse reconstruction
        config: SfM configuration

    Returns:
        True if successful
    """
    sparse_config = config.get('colmap', {}).get('sparse', {})

    Path(output_path).mkdir(parents=True, exist_ok=True)

    cmd = [
        "colmap", "mapper",
        "--database_path", database_path,
        "--image_path", image_path,
        "--output_path", output_path,
    ]

    if not sparse_config.get('multiple_models', False):
        cmd.extend(["--Mapper.multiple_models", "0"])

    return run_command(cmd, "Sparse reconstruction (SfM)")


def run_image_undistortion(
    image_path: str,
    sparse_path: str,
    dense_path: str
) -> bool:
    """
    Undistort images for dense reconstruction.

    Args:
        image_path: Path to input images
        sparse_path: Path to sparse reconstruction
        dense_path: Path to output dense workspace

    Returns:
        True if successful
    """
    Path(dense_path).mkdir(parents=True, exist_ok=True)

    cmd = [
        "colmap", "image_undistorter",
        "--image_path", image_path,
        "--input_path", sparse_path,
        "--output_path", dense_path,
        "--output_type", "COLMAP",
    ]

    return run_command(cmd, "Image undistortion")


def run_dense_stereo(
    dense_path: str,
    config: Dict[str, Any]
) -> bool:
    """
    Run dense stereo matching (PatchMatch).

    Args:
        dense_path: Path to dense workspace
        config: Dense stereo configuration

    Returns:
        True if successful
    """
    dense_config = config.get('colmap', {}).get('dense', {})
    pm_config = dense_config.get('patch_match_stereo', {})

    cmd = [
        "colmap", "patch_match_stereo",
        "--workspace_path", dense_path,
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.window_radius", str(pm_config.get('window_radius', 5)),
        "--PatchMatchStereo.num_iterations", str(pm_config.get('num_iterations', 5)),
    ]

    max_image_size = dense_config.get('max_image_size', 2000)
    cmd.extend(["--PatchMatchStereo.max_image_size", str(max_image_size)])

    return run_command(cmd, "Dense stereo matching")


def run_stereo_fusion(
    dense_path: str,
    output_ply: str,
    config: Dict[str, Any]
) -> bool:
    """
    Fuse depth maps into dense point cloud.

    Args:
        dense_path: Path to dense workspace
        output_ply: Path to output PLY file
        config: Stereo fusion configuration

    Returns:
        True if successful
    """
    dense_config = config.get('colmap', {}).get('dense', {})
    fusion_config = dense_config.get('stereo_fusion', {})

    cmd = [
        "colmap", "stereo_fusion",
        "--workspace_path", dense_path,
        "--workspace_format", "COLMAP",
        "--output_path", output_ply,
        "--StereoFusion.min_num_pixels", str(fusion_config.get('min_num_pixels', 5)),
        "--StereoFusion.max_reproj_error", str(fusion_config.get('max_reproj_error', 2.0)),
        "--StereoFusion.max_depth_error", str(fusion_config.get('max_depth_error', 0.01)),
    ]

    return run_command(cmd, "Stereo fusion")


def export_to_text(
    sparse_path: str,
    output_path: str
) -> bool:
    """
    Export sparse reconstruction to text format.

    Args:
        sparse_path: Path to binary sparse reconstruction
        output_path: Path to output text files

    Returns:
        True if successful
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)

    cmd = [
        "colmap", "model_converter",
        "--input_path", sparse_path,
        "--output_path", output_path,
        "--output_type", "TXT",
    ]

    return run_command(cmd, "Export model to text format")


def run_colmap_reconstruction(
    image_dir: str,
    output_dir: str,
    config: Dict[str, Any]
) -> bool:
    """
    Run full COLMAP reconstruction pipeline.

    Args:
        image_dir: Path to input images
        output_dir: Path to output directory
        config: Configuration dictionary

    Returns:
        True if successful
    """
    # Check COLMAP installation
    if not check_colmap_installed():
        logger.error("COLMAP is not installed or not in PATH")
        logger.error("Install with: brew install colmap (Mac) or apt install colmap (Linux)")
        return False

    # Setup paths
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    database_path = str(output_dir / "database.db")
    sparse_path = str(output_dir / "sparse")
    dense_path = str(output_dir / "dense")
    fused_ply = str(output_dir / "dense" / "fused.ply")

    # Step 1: Feature extraction
    logger.info("Step 1/6: Feature extraction")
    if not run_feature_extraction(database_path, image_dir, config):
        return False

    # Step 2: Feature matching
    logger.info("Step 2/6: Feature matching")
    if not run_feature_matching(database_path, config):
        return False

    # Step 3: Sparse reconstruction
    logger.info("Step 3/6: Sparse reconstruction")
    if not run_sparse_reconstruction(database_path, image_dir, sparse_path, config):
        return False

    # Find the reconstruction directory (usually 0/)
    sparse_models = list(Path(sparse_path).iterdir())
    if not sparse_models:
        logger.error("No sparse reconstruction found")
        return False

    best_model = str(sparse_models[0])
    logger.info(f"Using sparse model: {best_model}")

    # Step 4: Image undistortion
    logger.info("Step 4/6: Image undistortion")
    if not run_image_undistortion(image_dir, best_model, dense_path):
        return False

    # Step 5: Dense stereo
    logger.info("Step 5/6: Dense stereo matching")
    if not run_dense_stereo(dense_path, config):
        return False

    # Step 6: Stereo fusion
    logger.info("Step 6/6: Stereo fusion")
    if not run_stereo_fusion(dense_path, fused_ply, config):
        return False

    # Export sparse model to text format for easier parsing
    text_sparse_path = str(output_dir / "dense" / "sparse")
    if Path(dense_path, "sparse").exists():
        sparse_for_text = str(Path(dense_path) / "sparse")
        export_to_text(sparse_for_text, text_sparse_path)

    logger.info("COLMAP reconstruction complete!")
    logger.info(f"Dense point cloud: {fused_ply}")
    logger.info(f"Camera poses: {text_sparse_path}")

    return True


def main():
    """Command-line entry point."""
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Run COLMAP reconstruction")
    parser.add_argument("--images", required=True, help="Path to input images")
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

    # Run reconstruction
    success = run_colmap_reconstruction(args.images, args.output, config)

    return 0 if success else 1


if __name__ == "__main__":
    exit(main())
