# 3D Scene Reconstruction Pipeline

A complete end-to-end pipeline that takes RGB images of a real-world room and outputs labeled 3D meshes of individual objects (lamps, chairs, tables, etc.) suitable for use in Unreal Engine, ROS, or other 3D applications.

## Overview

This pipeline combines multiple state-of-the-art techniques:

1. **COLMAP** - Structure from Motion and Multi-View Stereo for 3D reconstruction
2. **SAM 3 (Segment Anything Model 3)** - Meta's latest model with text-prompted open-vocabulary segmentation
3. **Open3D** - Point cloud processing and mesh reconstruction

## Features

- Automatic camera pose estimation from images
- Dense point cloud reconstruction
- AI-powered object segmentation and classification
- Multi-view label voting for robust 3D labeling
- Individual object extraction with DBSCAN clustering
- Mesh reconstruction (Poisson or Ball Pivoting)
- Export to multiple formats (FBX, STL, OBJ, URDF)
- Scene graph generation with spatial relationships
- Checkpointing for resumable processing

## Requirements

### System Requirements

- **OS**: macOS, Linux, or Windows
- **RAM**: 16GB minimum (32GB recommended)
- **GPU**: Optional but recommended (Apple Silicon MPS, NVIDIA CUDA)
- **Storage**: 10GB+ for models and intermediate files

### Software Dependencies

- Python 3.8+
- COLMAP
- PyTorch 2.0+

## Installation

### 1. Install COLMAP

**macOS:**
```bash
brew install colmap
```

**Ubuntu/Debian:**
```bash
sudo apt install colmap
```

**Windows:**
Download from [COLMAP releases](https://github.com/colmap/colmap/releases)

### 2. Install Python Dependencies

```bash
cd 3d-reconstruction-pipeline
pip install -r requirements.txt
```

### 3. SAM 3 Model Access

SAM 3 is automatically downloaded from Hugging Face on first run (~900MB). You need to:

1. Create a Hugging Face account at https://huggingface.co
2. Accept Meta's license at https://huggingface.co/facebook/sam3
3. Login via CLI:
```bash
pip install huggingface_hub
huggingface-cli login
```

The model will be cached locally after first download.

## Quick Start

### Using the Shell Script (Recommended)

```bash
./run_pipeline.sh --images ./data/room_images --output ./output
```

### Using Python Directly

```bash
python pipeline.py --images ./data/room_images --output ./output
```

### Options

```
--images, -i      Path to input images directory (required)
--output, -o      Path to output directory (required)
--config, -c      Path to configuration file (default: config.yaml)
--no-resume       Start fresh instead of resuming from checkpoint
--force-stage     Force re-run of specific stage
--log-level       Logging level (DEBUG, INFO, WARNING, ERROR)
```

## Pipeline Stages

### Stage 1: COLMAP Reconstruction

Runs COLMAP to extract camera poses and create a dense point cloud.

**Outputs:**
- `colmap/dense/fused.ply` - Dense point cloud
- `colmap/dense/sparse/` - Camera poses (cameras.txt, images.txt)
- `colmap/dense/stereo/depth_maps/` - Per-image depth maps

### Stage 2: Image Segmentation

Uses SAM to segment objects and CLIP to classify them.

**Outputs:**
- `masks/{image_name}_masks.npy` - Segmentation masks with labels

### Stage 3: 3D Projection

Projects 2D masks to 3D using camera geometry and multi-view voting.

**Outputs:**
- `labeled_point_cloud.npz` - Point cloud with labels and confidences

### Stage 4: Object Extraction

Clusters labeled points into individual object instances.

**Outputs:**
- `objects/{category}_{id}.ply` - Individual object point clouds
- `objects/metadata.json` - Object metadata

### Stage 5: Mesh Reconstruction

Converts point clouds to watertight meshes.

**Outputs:**
- `meshes/{object}_mesh.obj` - Reconstructed meshes
- `meshes/metadata.json` - Mesh metadata

### Stage 6: Export

Exports meshes in formats for different applications.

**Outputs:**
- `export/unreal/` - FBX files for Unreal Engine
- `export/ros/` - STL + URDF files for ROS
- `export/obj/` - OBJ files
- `export/scene_graph.json` - Object relationships

## Configuration

Edit `config.yaml` to customize the pipeline:

```yaml
# SAM settings
sam:
  model_type: "vit_b"        # vit_h, vit_l, or vit_b
  points_per_side: 32        # Grid density for mask generation
  pred_iou_thresh: 0.88      # Prediction IOU threshold

# CLIP settings
clip:
  model_name: "ViT-B-32"
  categories:                 # Objects to detect
    - "lamp"
    - "chair"
    - "table"
    # ... add more categories

# Meshing settings
meshing:
  method: "poisson"          # poisson or ball_pivoting
  poisson:
    depth: 9                 # Higher = more detail
```

## Input Requirements

For best results:

1. **Number of images**: 50-200 images recommended
2. **Coverage**: Capture the scene from multiple viewpoints
3. **Overlap**: Ensure 60-80% overlap between consecutive images
4. **Lighting**: Consistent, diffuse lighting works best
5. **Motion blur**: Avoid blurry images

## Hardware Recommendations

| Hardware | Recommendation |
|----------|---------------|
| RAM | 16GB minimum, 32GB recommended |
| GPU | Apple M1/M2, NVIDIA with 8GB+ VRAM |
| Storage | SSD with 50GB+ free space |

## Troubleshooting

### COLMAP fails to reconstruct

- Ensure sufficient image overlap
- Check for motion blur or out-of-focus images
- Try adding more images

### Out of memory errors

- Reduce `sam.points_per_side` in config
- Use `sam.model_type: "vit_b"` instead of larger models
- Reduce `processing.max_image_dimension`
- Process fewer images at once

### Poor segmentation quality

- Increase `sam.points_per_side`
- Lower `clip.confidence_threshold`
- Add more specific categories to `clip.categories`

### Mesh has holes

- Increase `meshing.poisson.depth`
- Try `ball_pivoting` method instead
- Ensure sufficient point cloud density

## Project Structure

```
3d-reconstruction-pipeline/
├── README.md
├── requirements.txt
├── config.yaml
├── run_pipeline.sh
├── pipeline.py
├── scripts/
│   ├── 01_colmap_reconstruction.py
│   ├── 02_segment_images.py
│   ├── 03_project_to_3d.py
│   ├── 04_extract_objects.py
│   ├── 05_reconstruct_meshes.py
│   └── 06_export.py
├── utils/
│   ├── colmap_reader.py
│   ├── camera_utils.py
│   ├── projection.py
│   └── visualization.py
├── models/
│   └── sam_vit_b_01ec64.pth
└── data/
    └── example/
```

## Running Individual Stages

You can run individual stages for debugging:

```bash
# Run COLMAP only
python scripts/01_colmap_reconstruction.py --images ./data/room --output ./output/colmap

# Run segmentation only
python scripts/02_segment_images.py --images ./output/colmap/dense/images --output ./output/masks

# Run projection only
python scripts/03_project_to_3d.py --colmap ./output/colmap --masks ./output/masks --output ./output/labeled.npz

# Run object extraction
python scripts/04_extract_objects.py --input ./output/labeled.npz --output ./output/objects

# Run mesh reconstruction
python scripts/05_reconstruct_meshes.py --input ./output/objects --output ./output/meshes

# Run export
python scripts/06_export.py --input ./output/meshes --output ./output/export
```

## License

This project is provided for educational and research purposes.

## Acknowledgments

- [COLMAP](https://colmap.github.io/) - SfM and MVS
- [Segment Anything](https://github.com/facebookresearch/segment-anything) - SAM model
- [OpenCLIP](https://github.com/mlfoundations/open_clip) - CLIP implementation
- [Open3D](http://www.open3d.org/) - 3D processing
