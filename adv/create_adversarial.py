#!/usr/bin/env python3
"""
Adversarial Split Creator for OmniDocBench

This script creates adversarial versions of OmniDocBench images by applying
various perturbations (noise, blur, resolution reduction, flip) at different
levels (page, block, word).
"""

import json
import os
import argparse
import random
import string
import cv2
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor
import multiprocessing as mp
from dataclasses import dataclass, asdict
import datetime


@dataclass
class PerturbationConfig:
    """Configuration for perturbation parameters"""
    perturbation_type: str  # 'noise', 'blur', 'resolution', 'flip', 'redaction'
    level: str  # 'page', 'block', 'word'
    ratio: float = 0.2  # Ratio of elements to perturb (for block/word level)
    noise_std: float = 50.0  # Standard deviation for Gaussian noise
    blur_kernel: int = 5  # Kernel size for blur (must be odd)
    resolution_scale: float = 0.5  # Scale factor for resolution reduction
    redaction_color: str = 'black'  # Color for redaction
    
    def __post_init__(self):
        if self.blur_kernel % 2 == 0:
            self.blur_kernel += 1  # Ensure odd kernel size


class AdversarialSplitCreator:
    """Create adversarial splits with various perturbations at different levels"""
    
    def __init__(self, 
                 dataset_json: str,
                 word_bbox_json: str = None,
                 output_dir: str = 'data/OmniDocBench',
                 level: str = 'block',
                 perturbation_type: str = 'noise',
                 ratio: float = 0.2,
                 noise_std: float = 50.0,
                 blur_kernel: int = 5,
                 resolution_scale: float = 0.5,
                 redaction_color: str = 'black',
                 seed: int = 42,
                 debug: bool = False,
                 num_workers: int = None,
                 use_threading: bool = False,
                 max_workers: bool = False):
        """
        Initialize the adversarial split creator
        
        Args:
            dataset_json: Path to OmniDocBench.json
            word_bbox_json: Path to word_bbox_results.json (required for word level)
            output_dir: Base output directory (default: data/OmniDocBench)
            level: Perturbation level ('block', 'word', or 'page')
            perturbation_type: Type of perturbation ('noise', 'blur', 'resolution', 'flip', 'redaction')
            ratio: Ratio of elements to perturb (default: 0.2 = 20%)
            noise_std: Standard deviation for Gaussian noise (default: 50.0)
            blur_kernel: Kernel size for blur (default: 5, must be odd)
            resolution_scale: Scale factor for resolution reduction (default: 0.5)
            redaction_color: Color for redaction ('black' or 'white', default: 'black')
            seed: Random seed for reproducibility
            debug: Enable debug output (default: False)
            num_workers: Number of worker processes/threads (default: CPU count * 2)
            use_threading: Use threading instead of processing (default: False)
            max_workers: Allow using more than quarter of CPU cores (default: False)
            use_shared_memory: Use shared memory for word_bbox_map (default: True)
            max_workers: Allow using more than quarter of CPU cores (default: False)
        """
        self.dataset_json = dataset_json
        self.word_bbox_json = word_bbox_json
        
        # Initialize perturbation config
        self.config = PerturbationConfig(
            perturbation_type=perturbation_type,
            level=level,
            ratio=ratio,
            noise_std=noise_std,
            blur_kernel=blur_kernel,
            resolution_scale=resolution_scale,
            redaction_color=redaction_color
        )
        
        # Create output directory name based on perturbation type and level
        # e.g., OmniDocBench-noise-word, OmniDocBench-blur-block
        output_suffix = f"{perturbation_type}-{level}"
        self.output_dir = Path(f"{output_dir}-{output_suffix}")
        self.images_dir = self.output_dir / 'images'
        
        # Set instance variables for backward compatibility
        self.level = level
        self.perturbation_type = perturbation_type
        self.ratio = ratio
        self.noise_ratio = ratio  # Keep for backward compatibility
        self.noise_std = noise_std
        self.redaction_color = 0 if redaction_color == 'black' else 255
        self.debug = debug
        
        
        
        self.use_threading = use_threading
        self.max_workers = max_workers
        
        # Determine optimal number of workers BEFORE validation
        cpu_count = mp.cpu_count()
        max_recommended = max(1, cpu_count // 4)  # Use max quarter of cores to avoid hogging resources
        
        if num_workers is None:
            # Default: min(quarter of cores, 16) for balanced performance
            self.num_workers = min(max_recommended, 16)
        else:
            # Cap user-specified workers to quarter of cores unless max_workers is set
            if self.max_workers:
                self.num_workers = min(num_workers, cpu_count)  # Allow up to all cores
            else:
                self.num_workers = min(num_workers, max_recommended)
        
        # Validate inputs
        self._validate_inputs()
        
        # Set random seed
        random.seed(seed)
        np.random.seed(seed)
        
        # Create output directories
        self.images_dir.mkdir(parents=True, exist_ok=True)
        
        # Load word bboxes if word level
        self.word_bbox_map = {}
        if level == 'word':
            self._load_word_bboxes()
    
    def _validate_inputs(self):
        """Validate input parameters"""
        valid_levels = ['block', 'word', 'page']
        valid_types = ['noise', 'blur', 'resolution', 'flip', 'redaction']
        
        if self.level not in valid_levels:
            raise ValueError(f"Invalid level: {self.level}. Must be one of {valid_levels}")
        
        if self.perturbation_type not in valid_types:
            raise ValueError(f"Invalid perturbation_type: {self.perturbation_type}. Must be one of {valid_types}")
        
        if self.level == 'word' and not self.word_bbox_json:
            raise ValueError("word_bbox_json is required for word-level perturbation")
        
        if self.config.blur_kernel < 1 or self.config.blur_kernel > 51:
            raise ValueError("blur_kernel must be between 1 and 51")
        
        if self.config.resolution_scale <= 0 or self.config.resolution_scale > 1:
            raise ValueError("resolution_scale must be between 0 and 1")
        
        if self.ratio <= 0 or self.ratio > 1:
            raise ValueError("ratio must be between 0 and 1")
    
    def _load_word_bboxes(self):
        """Load word bounding boxes from word_bbox_results.json"""
        if not os.path.exists(self.word_bbox_json):
            raise FileNotFoundError(f"Word bbox file not found: {self.word_bbox_json}")
        
        with open(self.word_bbox_json, 'r') as f:
            word_results = json.load(f)
        
        # Create mapping from image_name to word bboxes
        for result in word_results:
            image_name = result['image_name']
            # Format: {'polys': [...], 'texts': [...]}
            self.word_bbox_map[image_name] = {
                'polys': result.get('polys', []),
                'texts': result.get('texts', [])
            }
        
        print(f"Loaded word bboxes for {len(self.word_bbox_map)} images")
        
    def load_dataset(self) -> List[Dict]:
        """Load the OmniDocBench dataset"""
        if not os.path.exists(self.dataset_json):
            raise FileNotFoundError(f"Dataset file not found: {self.dataset_json}")
        
        with open(self.dataset_json, 'r') as f:
            data = json.load(f)
        
        # Handle both list and dict structures
        if isinstance(data, list):
            samples = data
        elif isinstance(data, dict):
            samples = data.get('samples', data.get('data', []))
        else:
            raise ValueError(f"Unexpected JSON structure in {self.dataset_json}")
        
        return samples
    
    def poly_to_bbox(self, poly: List) -> Tuple[int, int, int, int]:
        """Convert polygon to bounding box [x_min, y_min, x_max, y_max]"""
        # Handle flat list format [x1, y1, x2, y2, ...] or nested [[x1, y1], [x2, y2], ...]
        if poly and isinstance(poly[0], (list, tuple)):
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
        else:
            # Flat list format
            xs = [poly[i] for i in range(0, len(poly), 2)]
            ys = [poly[i] for i in range(1, len(poly), 2)]
        return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
    
    def create_polygon_mask(self, image_shape: Tuple[int, int], poly: List) -> np.ndarray:
        """Create a binary mask for a polygon
        
        Args:
            image_shape: (height, width) of the image
            poly: Polygon coordinates - can be [x1, y1, x2, y2, ...] (flat), 
                  [[x1, y1], [x2, y2], ...] (nested), or [xmin, ymin, xmax, ymax] (bbox)
        """
        height, width = image_shape
        
        # Handle different polygon formats
        if len(poly) == 4 and all(isinstance(p, (int, float)) for p in poly):
            # Bounding box format [xmin, ymin, xmax, ymax] - use cv2.rectangle (fastest)
            mask = np.zeros((height, width), dtype=np.uint8)
            xmin, ymin, xmax, ymax = int(poly[0]), int(poly[1]), int(poly[2]), int(poly[3])
            mask[ymin:ymax, xmin:xmax] = 255
            return mask > 0
        
        # For complex polygons, use PIL
        mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask)
        
        if poly and isinstance(poly[0], (list, tuple)):
            # Nested format [[x1, y1], [x2, y2], ...]
            polygon_points = [(int(p[0]), int(p[1])) for p in poly]
        else:
            # Flat list format [x1, y1, x2, y2, ...]
            polygon_points = [(int(poly[i]), int(poly[i+1])) for i in range(0, len(poly), 2)]
        
        draw.polygon(polygon_points, fill=255)
        return np.array(mask) > 0
    
    def add_gaussian_noise_to_region(self, 
                                     image: np.ndarray, 
                                     mask: np.ndarray) -> np.ndarray:
        """Add Gaussian noise to masked region of image"""
        # Generate Gaussian noise
        noise = np.random.normal(0, self.noise_std, image.shape)
        
        # Apply noise only to masked region
        noisy_image = image.copy()
        for c in range(image.shape[2]):  # For each channel
            noisy_image[:, :, c] = np.where(
                mask,
                np.clip(image[:, :, c] + noise[:, :, c], 0, 255),
                image[:, :, c]
            )
        
        return noisy_image.astype(np.uint8)
    
    def apply_blur_to_region(self, 
                            image: np.ndarray, 
                            mask: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur to masked region of image"""
        # Convert PIL Image to OpenCV format
        image_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Apply Gaussian blur
        blurred_cv = cv2.GaussianBlur(image_cv, (self.config.blur_kernel, self.config.blur_kernel), 0)
        
        # Convert back to RGB
        blurred = cv2.cvtColor(blurred_cv, cv2.COLOR_BGR2RGB)
        
        # Apply blur only to masked region
        result = image.copy()
        for c in range(image.shape[2]):
            result[:, :, c] = np.where(mask, blurred[:, :, c], image[:, :, c])
        
        return result.astype(np.uint8)
    
    def reduce_resolution_to_region(self, 
                                   image: np.ndarray, 
                                   mask: np.ndarray) -> np.ndarray:
        """Reduce resolution of masked region"""
        height, width = image.shape[:2]
        
        # Create a copy of the image
        result = image.copy()
        
        # Get masked region bounds
        y_indices, x_indices = np.where(mask)
        if len(y_indices) == 0:
            return result
        
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        # Extract masked region
        masked_region = image[y_min:y_max+1, x_min:x_max+1]
        region_mask = mask[y_min:y_max+1, x_min:x_max+1]
        
        # Reduce resolution
        new_height = int(masked_region.shape[0] * self.config.resolution_scale)
        new_width = int(masked_region.shape[1] * self.config.resolution_scale)
        
        if new_height > 0 and new_width > 0:
            # Downsample and upsample
            pil_region = Image.fromarray(masked_region)
            small_region = pil_region.resize((new_width, new_height), Image.Resampling.LANCZOS)
            low_res_region = small_region.resize((masked_region.shape[1], masked_region.shape[0]), Image.Resampling.NEAREST)
            low_res_array = np.array(low_res_region)
            
            # Apply low resolution only to masked area
            for c in range(image.shape[2]):
                result[y_min:y_max+1, x_min:x_max+1, c] = np.where(
                    region_mask,
                    low_res_array[:, :, c],
                    masked_region[:, :, c]
                )
        
        return result.astype(np.uint8)
    
    def flip_region(self, 
                   image: np.ndarray, 
                   mask: np.ndarray) -> np.ndarray:
        """Flip masked region upside down"""
        result = image.copy()
        
        # Get masked region bounds
        y_indices, x_indices = np.where(mask)
        if len(y_indices) == 0:
            return result
        
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        # Extract masked region
        masked_region = image[y_min:y_max+1, x_min:x_max+1]
        region_mask = mask[y_min:y_max+1, x_min:x_max+1]
        
        # Flip the region upside down
        flipped_region = np.flipud(masked_region)
        
        # Apply flipped region only to masked area
        for c in range(image.shape[2]):
            result[y_min:y_max+1, x_min:x_max+1, c] = np.where(
                region_mask,
                flipped_region[:, :, c],
                masked_region[:, :, c]
            )
        
        return result.astype(np.uint8)
    
    def redact_region(self, 
                     image: np.ndarray, 
                     mask: np.ndarray) -> np.ndarray:
        """Redact (black/white out) masked region of image"""
        redacted_image = image.copy()
        redacted_image[mask] = self.redaction_color
        return redacted_image
    
    @staticmethod
    def _process_single_worker(args: Tuple) -> Tuple[str, bool]:
        """
        Static method for multiprocessing - processes a single image
        
        Args:
            args: Tuple containing (sample, dataset_dir, config_dict)
            
        Returns:
            Tuple of (image_path, success_status)
        """
        sample, dataset_dir, config_dict = args
        
        # Extract config
        level = config_dict['level']
        perturbation_type = config_dict['perturbation_type']
        output_dir = Path(config_dict['output_dir'])
        word_bbox_map = config_dict.get('word_bbox_map', {})
        debug = config_dict.get('debug', False)
        
        # Create PerturbationConfig object from dict
        config = PerturbationConfig(
            perturbation_type=config_dict['perturbation_type'],
            level=config_dict['level'],
            ratio=config_dict.get('ratio', config_dict.get('noise_ratio', 0.2)),  # Support both for backward compatibility
            noise_std=config_dict.get('noise_std', 50.0),
            blur_kernel=config_dict.get('blur_kernel', 5),
            resolution_scale=config_dict.get('resolution_scale', 0.5),
            redaction_color=config_dict.get('redaction_color', 'black')
        )
        
        # Get image path
        page_info = sample.get('page_info', {})
        image_path = page_info.get('image_path', '')
        
        if not image_path:
            return (image_path, False)
        
        # Construct full path
        if not os.path.isabs(image_path):
            full_image_path = dataset_dir / 'images' / image_path
        else:
            full_image_path = Path(image_path)
        
        if not full_image_path.exists():
            if debug:
                print(f"Warning: Image not found: {full_image_path}")
            return (image_path, False)
        
        # Load image
        try:
            image = Image.open(full_image_path).convert('RGB')
            image_array = np.array(image)
        except Exception as e:
            if debug:
                print(f"Error loading image {full_image_path}: {e}")
            return (image_path, False)
        
        # Process image based on level
        
        # Process image based on level
        try:
            if level == 'page':
                noisy_image = AdversarialSplitCreator._apply_perturbation_to_page_static(
                    image_array, config
                )
            elif level == 'word':
                image_name = os.path.basename(image_path)
                noisy_image = AdversarialSplitCreator._apply_perturbation_word_level_static(
                    image_array, image_name, word_bbox_map, config, debug
                )
            else:  # block level
                noisy_image = AdversarialSplitCreator._apply_perturbation_block_level_static(
                    image_array, sample, config
                )
            
            # Save the noisy image
            output_path = output_dir / 'images' / os.path.basename(image_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(noisy_image).save(output_path)
            
            return (image_path, True)
            
        except Exception as e:
            if debug:
                print(f"Error processing image {image_path}: {e}")
            return (image_path, False)
    
    @staticmethod
    def _apply_perturbation_to_page_static(image: np.ndarray, config: PerturbationConfig) -> np.ndarray:
        """Static version of page-level perturbation application"""
        if config.perturbation_type == 'noise':
            noise = np.random.normal(0, config.noise_std, image.shape)
            noisy_image = np.clip(image + noise, 0, 255).astype(np.uint8)
            return noisy_image
        elif config.perturbation_type == 'blur':
            # Apply blur to entire image
            image_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            blurred_cv = cv2.GaussianBlur(image_cv, (config.blur_kernel, config.blur_kernel), 0)
            blurred = cv2.cvtColor(blurred_cv, cv2.COLOR_BGR2RGB)
            return blurred.astype(np.uint8)
        elif config.perturbation_type == 'resolution':
            # Reduce resolution of entire image
            pil_image = Image.fromarray(image)
            height, width = image.shape[:2]
            new_height = int(height * config.resolution_scale)
            new_width = int(width * config.resolution_scale)
            small_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            low_res_image = small_image.resize((width, height), Image.Resampling.NEAREST)
            return np.array(low_res_image).astype(np.uint8)
        elif config.perturbation_type == 'flip':
            # Flip entire image upside down
            return np.flipud(image).astype(np.uint8)
        else:  # redaction
            redacted_image = np.full_like(image, 0 if config.redaction_color == 'black' else 255)
            return redacted_image
    
    @staticmethod
    def _apply_perturbation_word_level_static(image: np.ndarray, image_name: str, 
                                             word_bbox_map: dict, config: PerturbationConfig,
                                             debug: bool) -> np.ndarray:
        """Static version of word-level noise addition"""
        if image_name not in word_bbox_map:
            if debug:
                print(f"Warning: No word bboxes found for {image_name}, copying original")
            return image
        
        word_data = word_bbox_map[image_name]
        polys = word_data['polys']
        texts = word_data['texts']
        
        if not polys:
            if debug:
                print(f"Warning: No polys in word data for {image_name}")
            return image
        
        # Chinese punctuation marks
        chinese_punctuation = '，。！？；：""''『』【】《》〈〉（）、·…—'
        
        # Filter out whitespace and punctuation
        valid_indices = []
        for i, text in enumerate(texts):
            if text.strip() and not all(c in string.whitespace + string.punctuation + chinese_punctuation for c in text):
                valid_indices.append(i)
        
        if not valid_indices:
            if debug:
                print(f"Warning: No valid text words found for {image_name}")
            return image
        
        # Randomly select valid word polygons
        num_to_perturb = max(1, int(len(valid_indices) * config.ratio))
        num_to_perturb = min(num_to_perturb, len(valid_indices))
        selected_indices = random.sample(valid_indices, num_to_perturb)
        selected_polys = [polys[i] for i in selected_indices]
        
        # Create combined mask
        combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=bool)
        for poly in selected_polys:
            mask = AdversarialSplitCreator._create_polygon_mask_static(image.shape[:2], poly)
            combined_mask |= mask
        
        if not combined_mask.any():
            if debug:
                print(f"Warning: Empty mask for {image_name}")
            return image
        
        # Apply perturbation based on type
        if config.perturbation_type == 'noise':
            return AdversarialSplitCreator._add_gaussian_noise_to_region_static(
                image, combined_mask, config.noise_std
            )
        elif config.perturbation_type == 'blur':
            return AdversarialSplitCreator._apply_blur_to_region_static(
                image, combined_mask, config.blur_kernel
            )
        elif config.perturbation_type == 'resolution':
            return AdversarialSplitCreator._reduce_resolution_to_region_static(
                image, combined_mask, config.resolution_scale
            )
        elif config.perturbation_type == 'flip':
            return AdversarialSplitCreator._flip_region_static(image, combined_mask)
        else:  # redaction
            redaction_color = 0 if config.redaction_color == 'black' else 255
            return AdversarialSplitCreator._redact_region_static(image, combined_mask, redaction_color)
    
    @staticmethod
    def _apply_perturbation_block_level_static(image: np.ndarray, sample: dict, 
                                              config: PerturbationConfig) -> np.ndarray:
        """Static version of block-level noise addition"""
        layout_dets = sample.get('layout_dets', [])
        
        if not layout_dets:
            return image
        
        # Collect all polygons, excluding figures and abandon types
        all_polys = []
        excluded_types = {'figure', 'abandon'}
        
        for det in layout_dets:
            category_type = det.get('category_type', '')
            if category_type in excluded_types:
                continue
            
            poly = det.get('poly', [])
            if poly and len(poly) >= 3:
                all_polys.append(poly)
        
        if not all_polys:
            return image
        
        # Randomly select polygons
        num_to_perturb = max(1, int(len(all_polys) * config.ratio))
        selected_polys = random.sample(all_polys, num_to_perturb)
        
        # Create combined mask
        combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=bool)
        for poly in selected_polys:
            mask = AdversarialSplitCreator._create_polygon_mask_static(image.shape[:2], poly)
            combined_mask |= mask
        
        # Apply perturbation based on type
        if config.perturbation_type == 'noise':
            return AdversarialSplitCreator._add_gaussian_noise_to_region_static(
                image, combined_mask, config.noise_std
            )
        elif config.perturbation_type == 'blur':
            return AdversarialSplitCreator._apply_blur_to_region_static(
                image, combined_mask, config.blur_kernel
            )
        elif config.perturbation_type == 'resolution':
            return AdversarialSplitCreator._reduce_resolution_to_region_static(
                image, combined_mask, config.resolution_scale
            )
        elif config.perturbation_type == 'flip':
            return AdversarialSplitCreator._flip_region_static(image, combined_mask)
        else:  # redaction
            redaction_color = 0 if config.redaction_color == 'black' else 255
            return AdversarialSplitCreator._redact_region_static(image, combined_mask, redaction_color)
    
    @staticmethod
    def _create_polygon_mask_static(image_shape: Tuple[int, int], poly: List) -> np.ndarray:
        """Static version of polygon mask creation"""
        height, width = image_shape
        
        # Handle different polygon formats
        if len(poly) == 4 and all(isinstance(p, (int, float)) for p in poly):
            # Bounding box format
            mask = np.zeros((height, width), dtype=np.uint8)
            xmin, ymin, xmax, ymax = int(poly[0]), int(poly[1]), int(poly[2]), int(poly[3])
            mask[ymin:ymax, xmin:xmax] = 255
            return mask > 0
        
        # For complex polygons, use PIL
        mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask)
        
        if poly and isinstance(poly[0], (list, tuple)):
            polygon_points = [(int(p[0]), int(p[1])) for p in poly]
        else:
            polygon_points = [(int(poly[i]), int(poly[i+1])) for i in range(0, len(poly), 2)]
        
        draw.polygon(polygon_points, fill=255)
        return np.array(mask) > 0
    
    @staticmethod
    def _add_gaussian_noise_to_region_static(image: np.ndarray, mask: np.ndarray, 
                                           noise_std: float) -> np.ndarray:
        """Static version of Gaussian noise addition"""
        noise = np.random.normal(0, noise_std, image.shape)
        
        noisy_image = image.copy()
        for c in range(image.shape[2]):
            noisy_image[:, :, c] = np.where(
                mask,
                np.clip(image[:, :, c] + noise[:, :, c], 0, 255),
                image[:, :, c]
            )
        
        return noisy_image.astype(np.uint8)
    
    @staticmethod
    def _redact_region_static(image: np.ndarray, mask: np.ndarray, 
                             redaction_color: int) -> np.ndarray:
        """Static version of redaction"""
        redacted_image = image.copy()
        redacted_image[mask] = redaction_color
        return redacted_image
    
    @staticmethod
    def _apply_blur_to_region_static(image: np.ndarray, mask: np.ndarray, 
                                    blur_kernel: int) -> np.ndarray:
        """Static version of blur application"""
        # Convert PIL Image to OpenCV format
        image_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Apply Gaussian blur
        blurred_cv = cv2.GaussianBlur(image_cv, (blur_kernel, blur_kernel), 0)
        
        # Convert back to RGB
        blurred = cv2.cvtColor(blurred_cv, cv2.COLOR_BGR2RGB)
        
        # Apply blur only to masked region
        result = image.copy()
        for c in range(image.shape[2]):
            result[:, :, c] = np.where(mask, blurred[:, :, c], image[:, :, c])
        
        return result.astype(np.uint8)
    
    @staticmethod
    def _reduce_resolution_to_region_static(image: np.ndarray, mask: np.ndarray, 
                                          resolution_scale: float) -> np.ndarray:
        """Static version of resolution reduction"""
        height, width = image.shape[:2]
        
        # Create a copy of the image
        result = image.copy()
        
        # Get masked region bounds
        y_indices, x_indices = np.where(mask)
        if len(y_indices) == 0:
            return result
        
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        # Extract masked region
        masked_region = image[y_min:y_max+1, x_min:x_max+1]
        region_mask = mask[y_min:y_max+1, x_min:x_max+1]
        
        # Reduce resolution
        new_height = int(masked_region.shape[0] * resolution_scale)
        new_width = int(masked_region.shape[1] * resolution_scale)
        
        if new_height > 0 and new_width > 0:
            # Downsample and upsample
            pil_region = Image.fromarray(masked_region)
            small_region = pil_region.resize((new_width, new_height), Image.Resampling.LANCZOS)
            low_res_region = small_region.resize((masked_region.shape[1], masked_region.shape[0]), Image.Resampling.NEAREST)
            low_res_array = np.array(low_res_region)
            
            # Apply low resolution only to masked area
            for c in range(image.shape[2]):
                result[y_min:y_max+1, x_min:x_max+1, c] = np.where(
                    region_mask,
                    low_res_array[:, :, c],
                    masked_region[:, :, c]
                )
        
        return result.astype(np.uint8)
    
    @staticmethod
    def _flip_region_static(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Static version of flip upside down"""
        result = image.copy()
        
        # Get masked region bounds
        y_indices, x_indices = np.where(mask)
        if len(y_indices) == 0:
            return result
        
        y_min, y_max = y_indices.min(), y_indices.max()
        x_min, x_max = x_indices.min(), x_indices.max()
        
        # Extract masked region
        masked_region = image[y_min:y_max+1, x_min:x_max+1]
        region_mask = mask[y_min:y_max+1, x_min:x_max+1]
        
        # Flip the region upside down
        flipped_region = np.flipud(masked_region)
        
        # Apply flipped region only to masked area
        for c in range(image.shape[2]):
            result[y_min:y_max+1, x_min:x_max+1, c] = np.where(
                region_mask,
                flipped_region[:, :, c],
                masked_region[:, :, c]
            )
        
        return result.astype(np.uint8)
    
    def _create_metadata(self, samples: List[Dict], success_count: int, 
                        failed_images: List[str], limit: int = None):
        """
        Create metadata.json file with split information
        
        Args:
            samples: List of all samples processed
            success_count: Number of successfully processed images
            failed_images: List of failed image paths
            limit: Limit applied to processing (if any)
        """
        import sys
        
        # Create compact metadata without per-image information
        metadata = {
            "split_info": {
                "creation_time": datetime.datetime.now().isoformat(),
                "script_version": "2.0.0",
                "python_version": sys.version.split()[0],
                "total_samples": len(samples),
                "processed_samples": len(samples) if not limit else min(limit, len(samples)),
                "successful_samples": success_count,
                "failed_samples": len(failed_images),
                "success_rate": success_count / len(samples) if samples else 0.0
            },
            "configuration": asdict(self.config),
            "paths": {
                "dataset_json": self.dataset_json,
                "word_bbox_json": self.word_bbox_json if self.level == 'word' else None,
                "output_directory": str(self.output_dir),
                "images_directory": str(self.images_dir)
            },
            "processing_info": {
                "num_workers_used": self.num_workers,
                "use_threading": self.use_threading,
                "cpu_count": mp.cpu_count()
            },
            "statistics": {
                "total_images_in_output": len(list(self.images_dir.glob('*'))) if self.images_dir.exists() else 0,
                "output_directory_size_mb": self._get_directory_size_mb(self.images_dir),
                "failed_count": len(failed_images)
            }
        }
        
        # Add word-level stats if applicable
        if self.level == 'word':
            metadata["word_level_stats"] = {
                "total_word_bboxes_loaded": len(self.word_bbox_map)
            }
        
        # Save metadata
        metadata_path = self.output_dir / 'metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"Metadata saved to: {metadata_path}")
        
        # Print summary statistics
        print(f"\n=== Split Summary ===")
        print(f"Success rate: {metadata['split_info']['success_rate']:.2%}")
        print(f"Output directory size: {metadata['statistics']['output_directory_size_mb']:.1f} MB")
        if failed_images:
            print(f"Failed images: {len(failed_images)}")
    
    def _get_directory_size_mb(self, directory: Path) -> float:
        """Calculate directory size in MB"""
        if not directory.exists():
            return 0.0
        
        total_size = 0
        for file_path in directory.rglob('*'):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        
        return total_size / (1024 * 1024)  # Convert to MB
    
    def process_image(self, sample: Dict, dataset_dir: Path) -> bool:
        """
        Process a single image and create adversarial version
        
        Args:
            sample: Sample from OmniDocBench.json
            dataset_dir: Base directory of the dataset
            
        Returns:
            True if successful, False otherwise
        """
        # Get image path
        page_info = sample.get('page_info', {})
        image_path = page_info.get('image_path', '')
        
        if not image_path:
            return False
        
        # Construct full path
        if not os.path.isabs(image_path):
            full_image_path = dataset_dir / 'images' / image_path
        else:
            full_image_path = Path(image_path)
        
        if not full_image_path.exists():
            print(f"Warning: Image not found: {full_image_path}")
            return False
        
        # Load image
        try:
            image = Image.open(full_image_path).convert('RGB')
            image_array = np.array(image)
        except Exception as e:
            print(f"Error loading image {full_image_path}: {e}")
            return False
        
        # Handle different perturbation levels
        if self.level == 'page':
            # Page level: perturb entire page
            noisy_image = self._add_noise_to_page(image_array)
        elif self.level == 'word':
            # Word level: use word bboxes
            image_name = os.path.basename(image_path)
            noisy_image = self._add_noise_word_level(image_array, image_name)
        else:  # block level
            # Block level: use layout_dets from OmniDocBench
            noisy_image = self._add_noise_block_level(image_array, sample)
        
        # Save the noisy image
        output_path = self.images_dir / os.path.basename(image_path)
        Image.fromarray(noisy_image).save(output_path)
        
        return True
    
    def _add_noise_to_page(self, image: np.ndarray) -> np.ndarray:
        """Add noise or redaction to entire page"""
        if self.perturbation_type == 'noise':
            noise = np.random.normal(0, self.noise_std, image.shape)
            noisy_image = np.clip(image + noise, 0, 255).astype(np.uint8)
            return noisy_image
        else:  # redaction
            # For page-level redaction, fill entire page
            redacted_image = np.full_like(image, self.redaction_color)
            return redacted_image
        return noisy_image
    
    def _add_noise_word_level(self, image: np.ndarray, image_name: str) -> np.ndarray:
        """Add noise to word-level bounding boxes"""
        if image_name not in self.word_bbox_map:
            print(f"Warning: No word bboxes found for {image_name}, copying original")
            return image
        
        word_data = self.word_bbox_map[image_name]
        polys = word_data['polys']
        texts = word_data['texts']
        
        if not polys:
            print(f"Warning: No polys in word data for {image_name}")
            return image
        
        # Chinese punctuation marks
        chinese_punctuation = '，。！？；：""''『』【】《》〈〉（）、·…—'
        
        # Filter out whitespace and punctuation (both ASCII and Chinese)
        valid_indices = []
        for i, text in enumerate(texts):
            # Skip if text is only whitespace or punctuation
            if text.strip() and not all(c in string.whitespace + string.punctuation + chinese_punctuation for c in text):
                valid_indices.append(i)
        
        if not valid_indices:
            print(f"Warning: No valid text words found for {image_name} (all whitespace/punctuation)")
            return image
        
        # Randomly select valid word polygons to add noise to
        num_to_noise = max(1, int(len(valid_indices) * self.ratio))
        num_to_noise = min(num_to_noise, len(valid_indices))
        selected_indices = random.sample(valid_indices, num_to_noise)
        selected_polys = [polys[i] for i in selected_indices]
        selected_texts = [texts[i] for i in selected_indices]
        
        if self.debug:
            print(f"  Image: {image_name}, Total words: {len(polys)}, Valid words: {len(valid_indices)}, Noising: {num_to_noise}")
            print(f"  Words being perturbed: {selected_texts[:10]}")  # Show first 10
        
        # Create combined mask
        combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=bool)
        for poly in selected_polys:
            mask = self.create_polygon_mask(image.shape[:2], poly)
            combined_mask |= mask
        
        # Check if mask is not empty
        if not combined_mask.any():
            print(f"Warning: Empty mask for {image_name}, no perturbation will be applied")
            return image
        
        # Apply perturbation to masked region
        if self.perturbation_type == 'noise':
            return self.add_gaussian_noise_to_region(image, combined_mask)
        else:  # redaction
            return self.redact_region(image, combined_mask)
    
    def _add_noise_block_level(self, image: np.ndarray, sample: Dict) -> np.ndarray:
        """Add noise to block-level bounding boxes from layout_dets"""
        layout_dets = sample.get('layout_dets', [])
        
        if not layout_dets:
            return image
        
        # Collect all polygons, excluding figures and abandon types
        all_polys = []
        excluded_types = {'figure', 'abandon'}
        
        for det in layout_dets:
            category_type = det.get('category_type', '')
            # Skip figures and abandon types
            if category_type in excluded_types:
                continue
            
            poly = det.get('poly', [])
            if poly and len(poly) >= 3:  # Valid polygon
                all_polys.append(poly)
        
        if not all_polys:
            return image
        
        # Randomly select polygons to add noise to
        num_to_noise = max(1, int(len(all_polys) * self.ratio))
        selected_polys = random.sample(all_polys, num_to_noise)
        
        # Create combined mask
        combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=bool)
        for poly in selected_polys:
            mask = self.create_polygon_mask(image.shape[:2], poly)
            combined_mask |= mask
        
        # Apply perturbation
        if self.perturbation_type == 'noise':
            return self.add_gaussian_noise_to_region(image, combined_mask)
        else:  # redaction
            return self.redact_region(image, combined_mask)
    
    def create_adversarial_split(self, limit: int = None):
        """
        Create adversarial split for the dataset
        
        Args:
            limit: Maximum number of images to process (None for all)
        """
        print("Loading dataset...")
        samples = self.load_dataset()
        print(f"Found {len(samples)} samples")
        
        if limit:
            samples = samples[:limit]
            print(f"Processing first {len(samples)} samples (limit applied)")
        
        dataset_dir = Path(self.dataset_json).parent
        
        print(f"\nCreating adversarial images...")
        print(f"Perturbation type: {self.perturbation_type}")
        print(f"Perturbation level: {self.level}")
        print(f"Output directory: {self.images_dir}")
        print(f"Number of workers: {self.num_workers}")
        if self.level != 'page':
            print(f"Perturbation ratio: {self.ratio * 100:.0f}%")
        if self.perturbation_type == 'noise':
            print(f"Noise std: {self.noise_std}")
        else:
            print(f"Redaction color: {'black' if self.redaction_color == 0 else 'white'}")
        print()
        
        # Prepare config for workers (convert to dict for serialization)
        config_dict = asdict(self.config)
        # Add additional fields needed for processing
        config_dict.update({
            'output_dir': str(self.output_dir),
            'debug': self.debug
        })
        
        # For word-level, pre-filter word_bbox_map to only include needed images
        if self.level == 'word':
            # Get list of image names we'll process
            image_names_needed = set()
            for sample in samples:
                page_info = sample.get('page_info', {})
                image_path = page_info.get('image_path', '')
                if image_path:
                    image_names_needed.add(os.path.basename(image_path))
            
            # Load only needed word bboxes
            print(f"Loading word bboxes for {len(image_names_needed)} images...")
            with open(self.word_bbox_json, 'r') as f:
                all_word_results = json.load(f)
            
            filtered_word_bbox_map = {}
            for result in all_word_results:
                image_name = result['image_name']
                if image_name in image_names_needed:
                    filtered_word_bbox_map[image_name] = {
                        'polys': result.get('polys', []),
                        'texts': result.get('texts', [])
                    }
            
            config_dict['word_bbox_map'] = filtered_word_bbox_map
            print(f"Filtered word bbox map size: {len(filtered_word_bbox_map)} entries")
        else:
            config_dict['word_bbox_map'] = {}
        
        # Prepare arguments for workers
        worker_args = [(sample, dataset_dir, config_dict) for sample in samples]
        
        # Use multiprocessing or threading
        success_count = 0
        failed_images = []
        
        # Adjust number of workers
        actual_workers = min(self.num_workers, len(samples))
        cpu_count = mp.cpu_count()
        max_recommended = max(1, cpu_count // 4)
        
        if not self.max_workers and actual_workers > max_recommended:
            print(f"Note: Limiting to {max_recommended} workers (quarter of {cpu_count} CPU cores)")
            print(f"      Use --max-workers to allow more workers")
            actual_workers = max_recommended
        
        print(f"Processing with {actual_workers} workers ({'threads' if self.use_threading else 'processes'})...")
        
        # Choose executor type
        executor_class = ThreadPoolExecutor if self.use_threading else ProcessPoolExecutor
        
        with executor_class(max_workers=actual_workers) as executor:
            # Submit all tasks
            future_to_sample = {
                executor.submit(AdversarialSplitCreator._process_single_worker, args): args[0] 
                for args in worker_args
            }
            
            # Process completed tasks with progress bar
            with tqdm(total=len(samples), desc="Processing images") as pbar:
                for future in as_completed(future_to_sample):
                    try:
                        image_path, success = future.result()
                        if success:
                            success_count += 1
                        else:
                            failed_images.append(image_path)
                    except Exception as e:
                        sample = future_to_sample[future]
                        image_path = sample.get('page_info', {}).get('image_path', 'unknown')
                        failed_images.append(image_path)
                        if self.debug:
                            print(f"Error processing {image_path}: {e}")
                    
                    pbar.update(1)
        
        print(f"\nSuccessfully processed: {success_count}/{len(samples)} images")
        if failed_images:
            print(f"Failed images: {len(failed_images)}")
            if self.debug and len(failed_images) <= 10:
                print(f"Failed image paths: {failed_images}")
        print(f"Adversarial images saved to: {self.images_dir}")
        
        # Create metadata file
        self._create_metadata(samples, success_count, failed_images, limit)


def main():
    parser = argparse.ArgumentParser(
        description='Create adversarial split of OmniDocBench with Gaussian noise',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Block-level noise perturbation (default, using layout_dets from OmniDocBench.json)
  python adv/create_adversarial.py --level block --limit 10
  
  # Word-level blur perturbation (using word_bbox_results.json)
  python adv/create_adversarial.py --level word --type blur --word-bbox-json data/OmniDocBench/word_bbox_results.json --limit 10
  
  # Page-level resolution reduction (entire page)
  python adv/create_adversarial.py --level page --type resolution --resolution-scale 0.3 --limit 10
  
  # Block-level flip perturbation with custom parameters
  python adv/create_adversarial.py --level block --type flip --ratio 0.4 --limit 10
  
  # Word-level redaction with threading
  python adv/create_adversarial.py --level word --type redaction --use-threading --num-workers 32 --limit 10
  
  # Custom output directory with blur kernel
  python adv/create_adversarial.py --level block --type blur --blur-kernel 7 --output-dir data/OmniDocBench-blur
        """
    )
    
    # Dataset options
    parser.add_argument('--dataset-json',
                       default='data/OmniDocBench/OmniDocBench.json',
                       help='Path to OmniDocBench.json (default: data/OmniDocBench/OmniDocBench.json)')
    parser.add_argument('--word-bbox-json',
                       default='data/OmniDocBench/word_bbox_results.json',
                       help='Path to word_bbox_results.json (required for word level)')
    parser.add_argument('--output-dir',
                       default='data/OmniDocBench',
                       help='Base output directory (default: data/OmniDocBench, will append -type-level)')
    
    # Perturbation level
    parser.add_argument('--level',
                       choices=['block', 'word', 'page'],
                       default='block',
                       help='Perturbation level: block (layout_dets), word (word bboxes), or page (entire image)')
    
    # Perturbation type
    parser.add_argument('--type',
                       choices=['noise', 'blur', 'resolution', 'flip', 'redaction'],
                       default='noise',
                       help='Perturbation type: noise (Gaussian noise), blur (Gaussian blur), resolution (reduce PPI), flip (upside-down), or redaction (black/white out)')
    
    # Perturbation parameters
    parser.add_argument('--ratio',
                       type=float,
                       default=0.2,
                       help='Ratio of elements to perturb (default: 0.2 = 20%%, ignored for page level)')
    parser.add_argument('--noise-std',
                       type=float,
                       default=50.0,
                       help='Standard deviation for Gaussian noise (default: 50.0, only for noise type)')
    
    # Legacy support for --noise-ratio (deprecated)
    parser.add_argument('--noise-ratio',
                       type=float,
                       dest='ratio',
                       help=argparse.SUPPRESS)  # Hidden, maps to --ratio
    
    # Blur parameters
    parser.add_argument('--blur-kernel',
                       type=int,
                       default=5,
                       help='Kernel size for Gaussian blur (default: 5, must be odd, only for blur type)')
    
    # Resolution parameters
    parser.add_argument('--resolution-scale',
                       type=float,
                       default=0.5,
                       help='Scale factor for resolution reduction (default: 0.5, only for resolution type)')
    
    # Redaction parameters
    parser.add_argument('--redaction-color',
                       choices=['black', 'white'],
                       default='black',
                       help='Color for redaction (default: black, only for redaction type)')
    
    # Processing options
    parser.add_argument('--limit', '-l',
                       type=int,
                       help='Maximum number of images to process (for debugging)')
    parser.add_argument('--seed',
                       type=int,
                       default=42,
                       help='Random seed for reproducibility (default: 42)')
    parser.add_argument('--debug',
                       action='store_true',
                       help='Enable debug output')
    parser.add_argument('--num-workers',
                       type=int,
                       default=None,
                       help='Number of worker processes/threads (default: min(quarter of CPU cores, 16))')
    parser.add_argument('--use-threading',
                       action='store_true',
                       help='Use threading instead of multiprocessing (better for I/O bound tasks)')
    parser.add_argument('--max-workers',
                       action='store_true',
                       help='Allow using more than quarter of CPU cores (use with caution)')
    
    args = parser.parse_args()
    
    # Create adversarial split
    creator = AdversarialSplitCreator(
        dataset_json=args.dataset_json,
        word_bbox_json=args.word_bbox_json if args.level == 'word' else None,
        output_dir=args.output_dir,
        level=args.level,
        perturbation_type=args.type,
        ratio=args.ratio,
        noise_std=args.noise_std,
        blur_kernel=args.blur_kernel,
        resolution_scale=args.resolution_scale,
        redaction_color=args.redaction_color,
        seed=args.seed,
        debug=args.debug,
        num_workers=args.num_workers,
        use_threading=args.use_threading,
        max_workers=args.max_workers
    )
    
    creator.create_adversarial_split(limit=args.limit)
    
    return 0


if __name__ == '__main__':
    exit(main())
