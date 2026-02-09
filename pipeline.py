#!/usr/bin/env python3
"""
3D Scene Reconstruction Pipeline - Main Orchestrator.

This script orchestrates the complete pipeline from images to labeled 3D meshes.
"""

import argparse
import logging
import sys
import importlib
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
import json
from datetime import datetime

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Import modules with numeric prefixes using importlib
colmap_module = importlib.import_module("scripts.01_colmap_reconstruction")
segment_module = importlib.import_module("scripts.02_segment_images")
project_module = importlib.import_module("scripts.03_project_to_3d")
extract_module = importlib.import_module("scripts.04_extract_objects")
mesh_module = importlib.import_module("scripts.05_reconstruct_meshes")
export_module = importlib.import_module("scripts.06_export")

run_colmap_reconstruction = colmap_module.run_colmap_reconstruction
segment_all_images = segment_module.segment_all_images
project_to_3d = project_module.project_to_3d
extract_objects = extract_module.extract_objects
reconstruct_all_objects = mesh_module.reconstruct_all_objects
export_all = export_module.export_all

logger = logging.getLogger(__name__)


class PipelineState:
    """Manages pipeline state for checkpointing and resumption."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.state_file = self.output_dir / "pipeline_state.json"
        self.state = self._load_state()

    def _load_state(self) -> Dict:
        if self.state_file.exists():
            with open(self.state_file) as f:
                return json.load(f)
        return {
            'completed_stages': [],
            'current_stage': None,
            'start_time': None,
            'last_update': None,
        }

    def save(self):
        self.state['last_update'] = datetime.now().isoformat()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2)

    def is_completed(self, stage: str) -> bool:
        return stage in self.state['completed_stages']

    def mark_completed(self, stage: str):
        if stage not in self.state['completed_stages']:
            self.state['completed_stages'].append(stage)
        self.state['current_stage'] = None
        self.save()

    def mark_started(self, stage: str):
        self.state['current_stage'] = stage
        if self.state['start_time'] is None:
            self.state['start_time'] = datetime.now().isoformat()
        self.save()

    def reset(self):
        self.state = {
            'completed_stages': [],
            'current_stage': None,
            'start_time': datetime.now().isoformat(),
            'last_update': None,
        }
        self.save()


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)

    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from {config_path}")
    else:
        logger.warning(f"Config file not found: {config_path}, using defaults")
        config = {}

    return config


def validate_inputs(image_dir: str, config: Dict) -> bool:
    """
    Validate input images and configuration.

    Args:
        image_dir: Path to input images
        config: Configuration dictionary

    Returns:
        True if valid
    """
    image_dir = Path(image_dir)

    if not image_dir.exists():
        logger.error(f"Image directory not found: {image_dir}")
        return False

    # Count images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    images = [f for f in image_dir.iterdir()
              if f.suffix.lower() in image_extensions]

    if len(images) < 3:
        logger.error(f"Need at least 3 images for reconstruction, found {len(images)}")
        return False

    logger.info(f"Found {len(images)} images in {image_dir}")

    # Check SAM checkpoint
    sam_checkpoint = config.get('paths', {}).get('sam_checkpoint',
                                                  './models/sam_vit_b_01ec64.pth')
    if not Path(sam_checkpoint).exists():
        logger.warning(f"SAM checkpoint not found: {sam_checkpoint}")
        logger.warning("Download from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth")

    return True


def run_stage(
    stage_name: str,
    stage_func,
    state: PipelineState,
    force: bool = False,
    **kwargs
) -> bool:
    """
    Run a pipeline stage with checkpointing.

    Args:
        stage_name: Name of the stage
        stage_func: Function to run
        state: Pipeline state manager
        force: Force re-run even if completed
        **kwargs: Arguments to pass to stage function

    Returns:
        True if successful
    """
    if state.is_completed(stage_name) and not force:
        logger.info(f"Skipping {stage_name} (already completed)")
        return True

    logger.info(f"=" * 60)
    logger.info(f"Running stage: {stage_name}")
    logger.info(f"=" * 60)

    state.mark_started(stage_name)

    try:
        success = stage_func(**kwargs)

        if success:
            state.mark_completed(stage_name)
            logger.info(f"Stage {stage_name} completed successfully")
        else:
            logger.error(f"Stage {stage_name} failed")

        return success

    except Exception as e:
        logger.exception(f"Error in stage {stage_name}: {e}")
        return False


def run_pipeline(
    image_dir: str,
    output_dir: str,
    config: Dict[str, Any],
    resume: bool = True,
    force_stage: Optional[str] = None
) -> bool:
    """
    Run the complete reconstruction pipeline.

    Args:
        image_dir: Path to input images
        output_dir: Path to output directory
        config: Configuration dictionary
        resume: Resume from checkpoint if available
        force_stage: Force re-run of specific stage

    Returns:
        True if successful
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize state
    state = PipelineState(str(output_dir))
    if not resume:
        state.reset()

    # Define output paths
    colmap_dir = output_dir / "colmap"
    masks_dir = output_dir / "masks"
    labeled_pcd_path = output_dir / "labeled_point_cloud.npz"
    objects_dir = output_dir / "objects"
    meshes_dir = output_dir / "meshes"
    export_dir = output_dir / "export"

    # Get categories from config
    categories = config.get('clip', {}).get('categories', [
        "lamp", "chair", "table", "sofa", "desk", "bed",
        "cabinet", "shelf", "plant", "monitor", "unknown object"
    ])

    # Stage 1: COLMAP reconstruction
    success = run_stage(
        "colmap_reconstruction",
        run_colmap_reconstruction,
        state,
        force=(force_stage == "colmap"),
        image_dir=image_dir,
        output_dir=str(colmap_dir),
        config=config
    )
    if not success:
        return False

    # Stage 2: Image segmentation
    # Use undistorted images if available
    segment_image_dir = colmap_dir / "dense" / "images"
    if not segment_image_dir.exists():
        segment_image_dir = image_dir

    success = run_stage(
        "image_segmentation",
        segment_all_images,
        state,
        force=(force_stage == "segment"),
        image_dir=str(segment_image_dir),
        output_dir=str(masks_dir),
        categories=categories,
        config=config
    )
    if not success:
        return False

    # Stage 3: Project to 3D
    success = run_stage(
        "project_to_3d",
        project_to_3d,
        state,
        force=(force_stage == "project"),
        colmap_dir=str(colmap_dir),
        masks_dir=str(masks_dir),
        output_path=str(labeled_pcd_path),
        config=config
    )
    if not success:
        return False

    # Stage 4: Extract objects
    success = run_stage(
        "extract_objects",
        extract_objects,
        state,
        force=(force_stage == "extract"),
        labeled_pcd_path=str(labeled_pcd_path),
        output_dir=str(objects_dir),
        config=config
    )
    if not success:
        return False

    # Stage 5: Reconstruct meshes
    success = run_stage(
        "reconstruct_meshes",
        reconstruct_all_objects,
        state,
        force=(force_stage == "mesh"),
        objects_dir=str(objects_dir),
        output_dir=str(meshes_dir),
        config=config
    )
    if not success:
        return False

    # Stage 6: Export
    success = run_stage(
        "export",
        export_all,
        state,
        force=(force_stage == "export"),
        meshes_dir=str(meshes_dir),
        output_dir=str(export_dir),
        config=config
    )
    if not success:
        return False

    logger.info("=" * 60)
    logger.info("Pipeline completed successfully!")
    logger.info("=" * 60)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"  - Point cloud: {labeled_pcd_path}")
    logger.info(f"  - Objects: {objects_dir}")
    logger.info(f"  - Meshes: {meshes_dir}")
    logger.info(f"  - Exports: {export_dir}")

    return True


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="3D Scene Reconstruction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py --images ./data/room --output ./output
  python pipeline.py --images ./data/room --output ./output --config custom.yaml
  python pipeline.py --images ./data/room --output ./output --force-stage segment
  python pipeline.py --images ./data/room --output ./output --no-resume
        """
    )

    parser.add_argument(
        "--images", "-i",
        required=True,
        help="Path to input images directory"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Path to output directory"
    )
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from checkpoint"
    )
    parser.add_argument(
        "--force-stage",
        choices=['colmap', 'segment', 'project', 'extract', 'mesh', 'export'],
        help="Force re-run of a specific stage"
    )
    parser.add_argument(
        "--log-level",
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help="Logging level (default: INFO)"
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(args.output) / 'pipeline.log', mode='a')
        ] if Path(args.output).exists() else [logging.StreamHandler()]
    )

    # Load config
    config = load_config(args.config)

    # Validate inputs
    if not validate_inputs(args.images, config):
        return 1

    # Run pipeline
    success = run_pipeline(
        image_dir=args.images,
        output_dir=args.output,
        config=config,
        resume=not args.no_resume,
        force_stage=args.force_stage
    )

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
