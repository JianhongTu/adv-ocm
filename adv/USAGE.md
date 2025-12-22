# Adversarial Split Creator Usage Guide

## Overview

The `create_adversarial.py` script creates adversarial versions of OmniDocBench images by applying various perturbations to specific regions. This tool is designed to test OCR model robustness by introducing controlled modifications to document images.

## Features

- **Multiple perturbation levels**: Block-level, word-level, or page-level
- **Five perturbation types**: 
  - Noise (Gaussian noise)
  - Blur (Gaussian blur)
  - Resolution (reduce PPI)
  - Flip (upside-down)
  - Redaction (black/white out)
- **Configurable parameters**: Noise ratio, standard deviation, blur kernel, resolution scale, colors
- **Reproducible results**: Fixed random seed support
- **Debug mode**: Detailed output for troubleshooting
- **Enhanced multiprocessing**: Support for both multiprocessing and threading with configurable workers (default: CPU count × 2)
- **Compact metadata**: Efficient metadata recording without per-image bloat

## Installation

Ensure you have the required dependencies installed:

```bash
pip install numpy pillow tqdm opencv-python
```

## Basic Usage

### 1. Block-level Perturbation (Default)

Uses layout detection polygons from `OmniDocBench.json` to add noise to document blocks (excluding figures and abandoned regions).

```bash
# Basic block-level noise perturbation
python adv/create_adversarial.py --level block

# With limit for testing
python adv/create_adversarial.py --level block --limit 10
```

### 2. Word-level Perturbation

Uses word bounding boxes from `word_bbox_results.json` to add noise to individual words.

```bash
# Word-level noise perturbation
python adv/create_adversarial.py \
    --level word \
    --word-bbox-json data/OmniDocBench/word_bbox_results.json \
    --limit 10
```

### 3. Page-level Perturbation

Applies perturbation to the entire page.

```bash
# Page-level noise perturbation
python adv/create_adversarial.py --level page --limit 5

# Page-level blur perturbation
python adv/create_adversarial.py --level page --type blur --blur-kernel 7 --limit 5

# Page-level resolution reduction
python adv/create_adversarial.py --level page --type resolution --resolution-scale 0.3 --limit 5

# Page-level flip (upside-down)
python adv/create_adversarial.py --level page --type flip --limit 5
```

## Command Line Options

### Dataset Options

- `--dataset-json`: Path to OmniDocBench.json (default: `data/OmniDocBench/OmniDocBench.json`)
- `--word-bbox-json`: Path to word_bbox_results.json (required for word level)
- `--output-dir`: Base output directory (default: `data/OmniDocBench`)

### Perturbation Options

- `--level`: Perturbation level
  - `block`: Use layout_dets from OmniDocBench.json (default)
  - `word`: Use word bounding boxes (requires word_bbox_json)
  - `page`: Apply to entire page
- `--type`: Perturbation type
  - `noise`: Gaussian noise (default)
  - `blur`: Gaussian blur
  - `resolution`: Reduce PPI (resolution)
  - `flip`: Flip upside-down
  - `redaction`: Black/white out regions

### Noise Parameters

- `--noise-ratio`: Ratio of polygons to perturb (default: 0.2 = 20%)
- `--noise-std`: Standard deviation for Gaussian noise (default: 50.0)

### Blur Parameters

- `--blur-kernel`: Kernel size for Gaussian blur (default: 5, must be odd)

### Resolution Parameters

- `--resolution-scale`: Scale factor for resolution reduction (default: 0.5, range: 0-1)

### Redaction Parameters

- `--redaction-color`: Color for redaction - `black` or `white` (default: `black`)

### Processing Options

- `--limit, -l`: Maximum number of images to process (for debugging)
- `--seed`: Random seed for reproducibility (default: 42)
- `--debug`: Enable debug output
- `--num-workers`: Number of worker processes/threads (default: CPU count × 2)
- `--use-threading`: Use threading instead of multiprocessing (better for I/O bound tasks)

## Examples

### Example 1: Basic Block-level Testing

```bash
# Test with 10 images using default parameters
python adv/create_adversarial.py --level block --limit 10
```

Output directory: `data/OmniDocBench-noise-block/images/`

### Example 2: Word-level with Custom Parameters

```bash
# Perturb 30% of words with stronger noise
python adv/create_adversarial.py \
    --level word \
    --word-bbox-json data/OmniDocBench/word_bbox_results.json \
    --noise-ratio 0.3 \
    --noise-std 75.0 \
    --limit 20
```

Output directory: `data/OmniDocBench-noise-word/images/`

### Example 3: Redaction Testing

```bash
# Black out 25% of blocks
python adv/create_adversarial.py \
    --level block \
    --type redaction \
    --noise-ratio 0.25 \
    --redaction-color black \
    --limit 15
```

Output directory: `data/OmniDocBench-redaction-block/images/`

### Example 4: Page-level Blur

```bash
# Apply Gaussian blur to entire pages
python adv/create_adversarial.py \
    --level page \
    --type blur \
    --blur-kernel 7 \
    --limit 5
```

Output directory: `data/OmniDocBench-blur-page/images/`

### Example 5: Page-level Resolution Reduction

```bash
# Reduce resolution of entire pages to 30%
python adv/create_adversarial.py \
    --level page \
    --type resolution \
    --resolution-scale 0.3 \
    --limit 5
```

Output directory: `data/OmniDocBench-resolution-page/images/`

### Example 6: Page-level Flip

```bash
# Flip entire pages upside down
python adv/create_adversarial.py \
    --level page \
    --type flip \
    --limit 5
```

Output directory: `data/OmniDocBench-flip-page/images/`

### Example 7: Page-level White Redaction

```bash
# White out entire pages
python adv/create_adversarial.py \
    --level page \
    --type redaction \
    --redaction-color white \
    --limit 5
```

Output directory: `data/OmniDocBench-redaction-page/images/`

### Example 8: Custom Output Directory

```bash
# Use custom output directory
python adv/create_adversarial.py \
    --level block \
    --output-dir data/custom-noisy-dataset \
    --limit 10
```

Output directory: `data/custom-noisy-dataset-noise-block/images/`

### Example 9: Custom Number of Workers

```bash
# Use 8 workers instead of default
python adv/create_adversarial.py \
    --level block \
    --num-workers 8 \
    --limit 50
```

### Example 10: High-Performance Processing with Threading

```bash
# Use threading for I/O bound tasks
python adv/create_adversarial.py \
    --level word \
    --use-threading \
    --num-workers 32 \
    --word-bbox-json data/OmniDocBench/word_bbox_results.json
```

### Example 11: Block-level Flip with Custom Ratio

```bash
# Flip 40% of blocks upside down
python adv/create_adversarial.py \
    --level block \
    --type flip \
    --noise-ratio 0.4 \
    --limit 20
```

### Example 12: Word-level Blur with Threading

```bash
# Apply blur to words using threading
python adv/create_adversarial.py \
    --level word \
    --type blur \
    --blur-kernel 9 \
    --use-threading \
    --num-workers 16 \
    --word-bbox-json data/OmniDocBench/word_bbox_results.json \
    --limit 50
```

## Output Structure

The script creates output directories with the following naming convention:

```
{base_output_dir}-{perturbation_type}-{level}/
├── images/
│   ├── image1.jpg
│   ├── image2.png
│   └── ...
└── metadata.json
```

For example:
- `data/OmniDocBench-noise-block/` for block-level noise
- `data/OmniDocBench-blur-word/` for word-level blur
- `data/OmniDocBench-resolution-page/` for page-level resolution reduction
- `data/OmniDocBench-flip-block/` for block-level flip
- `data/OmniDocBench-redaction-word/` for word-level redaction

### Metadata File

Each generated split includes a `metadata.json` file containing:

```json
{
  "split_info": {
    "creation_time": "2025-12-22T01:18:04.569408",
    "script_version": "2.0.0",
    "python_version": "3.10.19",
    "total_samples": 1000,
    "processed_samples": 1000,
    "successful_samples": 950,
    "failed_samples": 50,
    "success_rate": 0.95
  },
  "configuration": {
    "perturbation_type": "noise",
    "level": "block",
    "noise_ratio": 0.2,
    "noise_std": 50.0,
    "blur_kernel": 5,
    "resolution_scale": 0.5,
    "redaction_color": "black"
  },
  "paths": {
    "dataset_json": "data/OmniDocBench/OmniDocBench.json",
    "word_bbox_json": null,
    "output_directory": "data/OmniDocBench-noise-block",
    "images_directory": "data/OmniDocBench-noise-block/images"
  },
  "processing_info": {
    "num_workers_used": 16,
    "use_threading": false,
    "cpu_count": 384
  },
  "statistics": {
    "total_images_in_output": 950,
    "output_directory_size_mb": 245.7,
    "failed_count": 50
  }
}
```

The metadata file helps with:
- **Reproducibility**: Records exact configuration used
- **Quality tracking**: Success rates and processing statistics
- **Dataset management**: Size and processing information
- **Research documentation**: Complete provenance information
- **Performance monitoring**: Worker count and threading mode used

Note: The metadata is compact and doesn't include per-image information to prevent file size explosion.

## Perturbation Details

### Block-level
- Uses `layout_dets` from OmniDocBench.json
- Excludes `figure` and `abandon` category types
- Randomly selects specified ratio of blocks
- Applies perturbation to entire block regions

### Word-level
- Requires `word_bbox_results.json` with word polygons and texts
- Filters out whitespace and punctuation-only words
- Handles both ASCII and Chinese punctuation
- Randomly selects specified ratio of valid words
- Applies perturbation to individual word regions

### Page-level
- Applies perturbation to entire image
- Ignores `--noise-ratio` parameter (affects 100% of page)
- Useful for extreme robustness testing

## Perturbation Type Details

### Noise (Gaussian)
- Adds random Gaussian noise to pixel values
- Simulates sensor noise or image compression artifacts
- Effective for testing model robustness to image quality degradation

### Blur (Gaussian)
- Applies Gaussian smoothing filter
- Simulates out-of-focus images or motion blur
- Tests model performance on low-clarity text

### Resolution (PPI Reduction)
- Reduces image resolution by scaling down and up
- Simulates low-DPI scans or resized images
- Tests model robustness to pixelation and aliasing

### Flip (Upside-Down)
- Vertically flips selected regions
- Tests model invariance to orientation changes
- Useful for document rotation robustness

### Redaction
- Replaces regions with solid color (black or white)
- Simulates redacted documents or masked content
- Tests model handling of missing information

## Parameter Recommendations

### Noise Standard Deviation
- `25.0`: Light noise (subtle perturbation)
- `50.0`: Moderate noise (default, good balance)
- `75.0`: Heavy noise (significant degradation)
- `100.0+`: Extreme noise (severe degradation)

### Blur Kernel Size
- `3`: Light blur (subtle smoothing)
- `5`: Moderate blur (default)
- `7-9`: Heavy blur (significant smoothing)
- `11+`: Extreme blur (severe degradation, must be odd)

### Resolution Scale
- `0.8`: Light reduction (80% of original)
- `0.5`: Moderate reduction (default, 50% of original)
- `0.3`: Heavy reduction (30% of original)
- `0.1`: Extreme reduction (10% of original)

### Noise Ratio
- `0.1`: Light perturbation (10% of regions)
- `0.2`: Moderate perturbation (default)
- `0.3`: Heavy perturbation (30% of regions)
- `0.5`: Extreme perturbation (50% of regions)

## Debug Mode

Use `--debug` to get detailed information about processing:

```bash
python adv/create_adversarial.py --level word --debug --limit 5
```

Debug output includes:
- Number of total words vs valid words
- Which words are being perturbed
- Mask creation warnings
- Processing statistics

## Troubleshooting

### Common Issues

1. **"Word bbox file not found"**
   - Ensure `word_bbox_results.json` exists for word-level perturbation
   - Check file path is correct

2. **"Image not found" warnings**
   - Verify dataset directory structure
   - Check image paths in OmniDocBench.json

3. **"Empty mask" warnings**
   - May occur with malformed polygons
   - Usually safe to ignore, those images won't be perturbed

4. **Memory issues**
   - Use `--limit` to process smaller batches
   - Reduce image resolution if needed

### Performance Tips

- Start with small `--limit` values to test parameters
- Use `--seed` for reproducible results during debugging
- Block-level is faster than word-level (fewer regions to process)
- Page-level is fastest but most destructive
- **Multiprocessing vs Threading**:
  - Use multiprocessing (default) for CPU-bound tasks (noise, blur, resolution, flip)
  - Use threading (`--use-threading`) for I/O bound tasks or when memory is limited
- **Worker count optimization**:
  - Default: CPU count × 2 (optimizes for both CPU and I/O)
  - For CPU-bound tasks: Set to number of CPU cores
  - For I/O-bound tasks: Can exceed CPU count (2× to 4×)
  - For memory-constrained systems: Reduce worker count or use threading
- **Worker count recommendations**:
  - 8-16 workers: Good for most modern systems
  - 32+ workers: High-performance systems with ample RAM
  - 4-8 workers: Laptops or memory-constrained systems
  - Use `--use-threading` if experiencing memory issues with many workers

## Integration with Evaluation

After creating adversarial images:

1. Update your evaluation script to point to the new image directory
2. Compare results between original and adversarial datasets
3. Use different perturbation levels to measure robustness

Example evaluation workflow:
```bash
# Create adversarial dataset
python adv/create_adversarial.py --level block --limit 100

# Run evaluation on adversarial images
python your_evaluation_script.py --image-dir data/OmniDocBench-noise-block/images/

# Compare with original results
python compare_results.py original_results.json adversarial_results.json
```

## Advanced Usage

### Custom Random Seeds

For reproducible research results:

```bash
python adv/create_adversarial.py --level block --seed 12345 --limit 50
```

### Batch Processing

Process multiple configurations:

```bash
# Block-level with different noise levels
for std in 25 50 75 100; do
    python adv/create_adversarial.py \
        --level block \
        --noise-std $std \
        --output-dir data/noise-std-$std \
        --limit 100
done
```

### Combining Perturbations

For comprehensive testing, create multiple adversarial datasets:

```bash
# Create different perturbation types
python adv/create_adversarial.py --level block --type noise --limit 100
python adv/create_adversarial.py --level block --type blur --limit 100
python adv/create_adversarial.py --level block --type resolution --limit 100
python adv/create_adversarial.py --level block --type flip --limit 100
python adv/create_adversarial.py --level block --type redaction --limit 100
python adv/create_adversarial.py --level word --type noise --limit 100
python adv/create_adversarial.py --level page --type redaction --limit 50
```

### Advanced Batch Processing

Create a comprehensive test suite with all perturbation types and levels:

```bash
#!/bin/bash
# Comprehensive adversarial testing script

# Test all perturbation types at block level
for type in noise blur resolution flip redaction; do
    python adv/create_adversarial.py \
        --level block \
        --type $type \
        --limit 100 \
        --output-dir data/test/block-$type
done

# Test all perturbation types at word level
for type in noise blur resolution flip redaction; do
    python adv/create_adversarial.py \
        --level word \
        --type $type \
        --word-bbox-json data/OmniDocBench/word_bbox_results.json \
        --limit 100 \
        --output-dir data/test/word-$type
done

# Test all perturbation types at page level
for type in noise blur resolution flip redaction; do
    python adv/create_adversarial.py \
        --level page \
        --type $type \
        --limit 50 \
        --output-dir data/test/page-$type
done
```