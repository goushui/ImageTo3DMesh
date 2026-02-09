#!/bin/bash
#
# 3D Scene Reconstruction Pipeline Runner
#
# This script checks dependencies, downloads models if needed,
# and runs the full reconstruction pipeline.
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}/models"
# SAM 3 is downloaded from Hugging Face automatically

# Print colored message
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check dependencies
check_dependencies() {
    print_status "Checking dependencies..."

    # Check Python
    if command_exists python3; then
        PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
        print_success "Python 3 found: $PYTHON_VERSION"
    else
        print_error "Python 3 is required but not found"
        exit 1
    fi

    # Check COLMAP
    if command_exists colmap; then
        print_success "COLMAP found"
    else
        print_warning "COLMAP not found"
        echo "  Install with:"
        echo "    macOS:  brew install colmap"
        echo "    Ubuntu: sudo apt install colmap"
        echo "    Windows: Download from https://colmap.github.io/"
        exit 1
    fi

    # Check pip packages
    print_status "Checking Python packages..."

    MISSING_PACKAGES=""

    python3 -c "import torch" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES torch"
    python3 -c "import numpy" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES numpy"
    python3 -c "import cv2" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES opencv-python"
    python3 -c "import open3d" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES open3d"
    python3 -c "import transformers" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES transformers"
    python3 -c "import open_clip" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES open-clip-torch"
    python3 -c "import trimesh" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES trimesh"
    python3 -c "import yaml" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES pyyaml"
    python3 -c "import tqdm" 2>/dev/null || MISSING_PACKAGES="$MISSING_PACKAGES tqdm"

    if [ -n "$MISSING_PACKAGES" ]; then
        print_warning "Missing packages:$MISSING_PACKAGES"
        echo ""
        read -p "Install missing packages? [y/N] " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            print_status "Installing packages..."
            pip3 install -r "${SCRIPT_DIR}/requirements.txt"
        else
            print_error "Please install required packages: pip3 install -r requirements.txt"
            exit 1
        fi
    else
        print_success "All Python packages found"
    fi
}

# Check SAM 3 access
check_sam3_access() {
    print_status "SAM 3 will be downloaded from Hugging Face on first run (~900MB)"
    print_status "Make sure you have accepted Meta's license at https://huggingface.co/facebook/sam3"
}

# Print usage
print_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --images DIR      Path to input images directory (required)"
    echo "  --output DIR      Path to output directory (required)"
    echo "  --config FILE     Path to config file (default: config.yaml)"
    echo "  --no-resume       Start fresh instead of resuming"
    echo "  --force-stage S   Force re-run of stage (colmap|segment|project|extract|mesh|export)"
    echo "  --skip-checks     Skip dependency checks"
    echo "  --help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 --images ./data/room --output ./output"
    echo "  $0 --images ./data/room --output ./output --config custom.yaml"
    echo "  $0 --images ./data/room --output ./output --force-stage segment"
}

# Parse arguments
IMAGES_DIR=""
OUTPUT_DIR=""
CONFIG_FILE="config.yaml"
EXTRA_ARGS=""
SKIP_CHECKS=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --images)
            IMAGES_DIR="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --no-resume)
            EXTRA_ARGS="$EXTRA_ARGS --no-resume"
            shift
            ;;
        --force-stage)
            EXTRA_ARGS="$EXTRA_ARGS --force-stage $2"
            shift 2
            ;;
        --skip-checks)
            SKIP_CHECKS=true
            shift
            ;;
        --help)
            print_usage
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            print_usage
            exit 1
            ;;
    esac
done

# Validate arguments
if [ -z "$IMAGES_DIR" ] || [ -z "$OUTPUT_DIR" ]; then
    print_error "Missing required arguments"
    print_usage
    exit 1
fi

# Check if images directory exists
if [ ! -d "$IMAGES_DIR" ]; then
    print_error "Images directory not found: $IMAGES_DIR"
    exit 1
fi

# Count images
NUM_IMAGES=$(find "$IMAGES_DIR" -maxdepth 1 -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)
print_status "Found $NUM_IMAGES images in $IMAGES_DIR"

if [ "$NUM_IMAGES" -lt 3 ]; then
    print_error "Need at least 3 images for reconstruction"
    exit 1
fi

# Run checks
if [ "$SKIP_CHECKS" = false ]; then
    echo ""
    echo "=========================================="
    echo "  3D Scene Reconstruction Pipeline"
    echo "=========================================="
    echo ""

    check_dependencies
    check_sam3_access
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run pipeline
echo ""
print_status "Starting pipeline..."
echo ""

cd "$SCRIPT_DIR"

python3 pipeline.py \
    --images "$IMAGES_DIR" \
    --output "$OUTPUT_DIR" \
    --config "$CONFIG_FILE" \
    $EXTRA_ARGS

# Check result
if [ $? -eq 0 ]; then
    echo ""
    print_success "Pipeline completed successfully!"
    echo ""
    echo "Output files:"
    echo "  - Point cloud: $OUTPUT_DIR/labeled_point_cloud.npz"
    echo "  - Objects: $OUTPUT_DIR/objects/"
    echo "  - Meshes: $OUTPUT_DIR/meshes/"
    echo "  - Exports: $OUTPUT_DIR/export/"
else
    echo ""
    print_error "Pipeline failed. Check logs for details."
    exit 1
fi
