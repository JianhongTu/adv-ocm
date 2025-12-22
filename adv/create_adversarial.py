#!/usr/bin/env python3
"""
Adversarial Split Creator for OmniDocBench

This script creates adversarial versions of OmniDocBench images by adding
Gaussian noise to randomly selected polygon regions.
"""

import json
import os
import argparse
import random
import string
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm


class AdversarialSplitCreator:
    """Create adversarial splits with Gaussian noise or redaction on polygon regions"""
    
    def __init__(self, 
                 dataset_json: str,
                 word_bbox_json: str = None,
                 output_dir: str = 'data/OmniDocBench',
                 level: str = 'block',
                 perturbation_type: str = 'noise',
                 noise_ratio: float = 0.2,
                 noise_std: float = 50.0,
                 redaction_color: str = 'black',
                 seed: int = 42,
                 debug: bool = False):
        """
        Initialize the adversarial split creator
        
        Args:
            dataset_json: Path to OmniDocBench.json
            word_bbox_json: Path to word_bbox_results.json (required for word level)
            output_dir: Base output directory (default: data/OmniDocBench)
            level: Perturbation level ('block', 'word', or 'page')
            perturbation_type: Type of perturbation ('noise' or 'redaction')
            noise_ratio: Ratio of polygons to add noise to (default: 0.2 = 20%)
            noise_std: Standard deviation for Gaussian noise (default: 50.0)
            redaction_color: Color for redaction ('black' or 'white', default: 'black')
            seed: Random seed for reproducibility
            debug: Enable debug output (default: False)
        """
        self.dataset_json = dataset_json
        self.word_bbox_json = word_bbox_json
        # Create output directory name based on perturbation type and level
        # e.g., OmniDocBench-noise-word, OmniDocBench-redaction-block
        output_suffix = f"{perturbation_type}-{level}"
        self.output_dir = Path(f"{output_dir}-{output_suffix}")
        self.images_dir = self.output_dir / 'images'
        self.level = level
        self.perturbation_type = perturbation_type
        self.noise_ratio = noise_ratio
        self.noise_std = noise_std
        self.redaction_color = 0 if redaction_color == 'black' else 255
        self.debug = debug
        
        # Validate level
        if level not in ['block', 'word', 'page']:
            raise ValueError(f"Invalid level: {level}. Must be 'block', 'word', or 'page'")
        
        if level == 'word' and not word_bbox_json:
            raise ValueError("word_bbox_json is required for word-level perturbation")
        
        # Set random seed
        random.seed(seed)
        np.random.seed(seed)
        
        # Create output directories
        self.images_dir.mkdir(parents=True, exist_ok=True)
        
        # Load word bboxes if word level
        self.word_bbox_map = {}
        if level == 'word':
            self._load_word_bboxes()
    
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
    
    def redact_region(self, 
                     image: np.ndarray, 
                     mask: np.ndarray) -> np.ndarray:
        """Redact (black/white out) masked region of image"""
        redacted_image = image.copy()
        redacted_image[mask] = self.redaction_color
        return redacted_image
    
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
        num_to_noise = max(1, int(len(valid_indices) * self.noise_ratio))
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
        num_to_noise = max(1, int(len(all_polys) * self.noise_ratio))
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
        if self.level != 'page':
            print(f"Noise ratio: {self.noise_ratio * 100:.0f}%")
        if self.perturbation_type == 'noise':
            print(f"Noise std: {self.noise_std}")
        else:
            print(f"Redaction color: {'black' if self.redaction_color == 0 else 'white'}")
        print()
        
        success_count = 0
        for sample in tqdm(samples, desc="Processing images"):
            if self.process_image(sample, dataset_dir):
                success_count += 1
        
        print(f"\nSuccessfully processed: {success_count}/{len(samples)} images")
        print(f"Adversarial images saved to: {self.images_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Create adversarial split of OmniDocBench with Gaussian noise',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Block-level perturbation (default, using layout_dets from OmniDocBench.json)
  python adv/create_adversarial.py --level block --limit 10
  
  # Word-level perturbation (using word_bbox_results.json)
  python adv/create_adversarial.py --level word --word-bbox-json data/OmniDocBench/word_bbox_results.json --limit 10
  
  # Page-level perturbation (entire page)
  python adv/create_adversarial.py --level page --limit 10
  
  # Custom noise parameters
  python adv/create_adversarial.py --level word --noise-ratio 0.3 --noise-std 75.0
  
  # Custom output directory
  python adv/create_adversarial.py --level block --output-dir data/OmniDocBench-noisy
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
                       choices=['noise', 'redaction'],
                       default='noise',
                       help='Perturbation type: noise (Gaussian noise) or redaction (black/white out)')
    
    # Noise parameters
    parser.add_argument('--noise-ratio',
                       type=float,
                       default=0.2,
                       help='Ratio of polygons to add noise to (default: 0.2 = 20%%, ignored for page level)')
    parser.add_argument('--noise-std',
                       type=float,
                       default=50.0,
                       help='Standard deviation for Gaussian noise (default: 50.0, only for noise type)')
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
    
    args = parser.parse_args()
    
    # Create adversarial split
    creator = AdversarialSplitCreator(
        dataset_json=args.dataset_json,
        word_bbox_json=args.word_bbox_json if args.level == 'word' else None,
        output_dir=args.output_dir,
        level=args.level,
        perturbation_type=args.type,
        noise_ratio=args.noise_ratio,
        noise_std=args.noise_std,
        redaction_color=args.redaction_color,
        seed=args.seed,
        debug=args.debug
    )
    
    creator.create_adversarial_split(limit=args.limit)
    
    return 0


if __name__ == '__main__':
    exit(main())
