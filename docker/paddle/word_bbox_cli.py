#!/usr/bin/env python3
"""
PaddleOCR Word-Level Bounding Box CLI Tool

This script performs OCR with word-level bounding box extraction using PaddleOCR.
Supports single image inference, directory batch processing, and configurable output.
"""

import json
import os
import argparse
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from paddleocr import PaddleOCR


class WordBBoxExtractor:
    """Extract word-level bounding boxes using PaddleOCR"""
    
    def __init__(self, lang='en', verbose=False, visualize=False, viz_output_dir='output'):
        """
        Initialize PaddleOCR with word-level detection settings
        
        Args:
            lang: Language code ('ch', 'en', etc.)
            verbose: Enable verbose output
            visualize: Enable visualization output
            viz_output_dir: Directory for visualization outputs
        """
        self.verbose = verbose
        self.visualize = visualize
        self.viz_output_dir = Path(viz_output_dir)
        
        if self.visualize:
            self.viz_output_dir.mkdir(parents=True, exist_ok=True)
            print(f"Visualization output directory: {self.viz_output_dir}")
        
        self.ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            return_word_box=True,
            lang=lang,
        )
        
    def process_image(self, image_path: str) -> Optional[Dict]:
        """
        Process a single image and return PaddleOCR's raw result
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing image info and word-level results, or None on error
        """
        if not os.path.exists(image_path):
            print(f"Error: Image not found: {image_path}")
            return None
            
        try:
            result = self.ocr.predict(input=image_path)
            
            if not result:
                if self.verbose:
                    print(f"No OCR result for: {image_path}")
                return None
            
            res = result[0]
            
            # Extract word-level poly and text
            word_boxes = res.get('text_word_boxes') or []
            word_texts = res.get('text_word') or []
            
            # Flatten to parallel arrays
            polys = []
            texts = []
            for line_words, line_boxes in zip(word_texts, word_boxes):
                for word_text, word_box in zip(line_words, line_boxes):
                    if word_text and word_text.strip():
                        # Convert numpy to list
                        if isinstance(word_box, np.ndarray):
                            word_box = word_box.tolist()
                        polys.append(word_box)
                        texts.append(word_text.strip())
            
            result_data = {
                'image_path': image_path,
                'image_name': os.path.basename(image_path),
                'word_count': len(texts),
                'polys': polys,
                'texts': texts
            }
            
            # Save visualization if enabled
            if self.visualize:
                for res_obj in result:
                    if self.verbose:
                        res_obj.print()
                    # Save visualization image
                    res_obj.save_to_img(str(self.viz_output_dir))
            
            return result_data
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def process_from_dataset(self, 
                            dataset_json: str,
                            limit: Optional[int] = None) -> List[Dict]:
        """
        Process images listed in the OmniDocBench dataset JSON
        
        Args:
            dataset_json: Path to OmniDocBench.json file
            limit: Maximum number of images to process (None for all)
            
        Returns:
            List of results from processed images
        """
        if not os.path.exists(dataset_json):
            print(f"Error: Dataset file not found: {dataset_json}")
            print("\nPlease download the OmniDocBench dataset first.")
            print("You can use: bash scripts/prepare_dataset.sh")
            return []
        
        try:
            with open(dataset_json, 'r') as f:
                data = json.load(f)
            
            # Handle both list and dict structures
            if isinstance(data, list):
                samples = data
            elif isinstance(data, dict):
                samples = data.get('samples', data.get('data', []))
            else:
                print(f"Error: Unexpected JSON structure in {dataset_json}")
                return []
            
            print(f"Loaded {len(samples)} samples from dataset")
            
            # Extract image paths from samples
            image_paths = []
            dataset_dir = os.path.dirname(dataset_json)
            images_dir = os.path.join(dataset_dir, 'images')
            
            for sample in samples:
                page_info = sample.get('page_info', {})
                image_path = page_info.get('image_path', '')
                
                if image_path:
                    # Handle both absolute and relative paths
                    if os.path.isabs(image_path):
                        full_path = image_path
                    else:
                        # Try images subdirectory first
                        full_path = os.path.join(images_dir, image_path)
                        # If not found, try dataset_dir directly
                        if not os.path.exists(full_path):
                            full_path = os.path.join(dataset_dir, image_path)
                    
                    if os.path.exists(full_path):
                        image_paths.append(full_path)
                    elif self.verbose:
                        print(f"Warning: Image not found: {full_path}")
            
            print(f"Found {len(image_paths)} valid images")
            
            if limit:
                image_paths = image_paths[:limit]
                print(f"Processing first {len(image_paths)} images (limit applied)")
            
            results = []
            for i, img_path in enumerate(image_paths, 1):
                print(f"Processing [{i}/{len(image_paths)}]: {os.path.basename(img_path)}")
                result = self.process_image(img_path)
                if result:
                    results.append(result)
            
            return results
            
        except json.JSONDecodeError as e:
            print(f"Error: Failed to parse JSON file: {e}")
            return []
        except Exception as e:
            print(f"Error processing dataset: {e}")
            return []


def save_results(results: List[Dict], output_dir: str = 'data/OmniDocBench/', output_name: str = 'word_bbox_results.json'):
    """
    Save aggregated results to JSON file
    
    Args:
        results: List of OCR results (word-level poly and text)
        output_dir: Output directory
        output_name: Output filename
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = output_dir / output_name
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nAggregated results saved to: {output_path}")
    print(f"Total images processed: {len(results)}")
    
    # Print summary statistics
    total_words = sum(r['word_count'] for r in results)
    print(f"Total words detected: {total_words}")
    if results:
        avg_words = total_words / len(results)
        print(f"Average words per image: {avg_words:.1f}")


def print_sample_result(result: Dict):
    """Print a sample result for debugging"""
    print("\n" + "="*60)
    print("Sample Result:")
    print("="*60)
    print(f"Image: {result['image_name']}")
    print(f"Word count: {result['word_count']}")
    print("\nFirst 5 words:")
    texts = result.get('texts', [])
    polys = result.get('polys', [])
    for i in range(min(5, len(texts))):
        print(f"  {i+1}. '{texts[i]}' at {polys[i][:2]}")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='PaddleOCR Word-Level Bounding Box Extraction CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images from dataset
  python word_bbox_cli.py --dataset
  
  # Process first 10 images from dataset
  python word_bbox_cli.py --dataset --limit 10
  
  # Process single image
  python word_bbox_cli.py --image path/to/image.png
  
  # Process with custom output location
  python word_bbox_cli.py --dataset --output-dir ./results --output-name my_results.json
  
  # Process with English language model
  python word_bbox_cli.py --dataset --lang en --limit 5
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--dataset', 
                           action='store_true',
                           help='Process images from data/OmniDocBench/OmniDocBench.json')
    input_group.add_argument('--image', '-i', 
                           help='Path to single image file')
    
    # Dataset options
    parser.add_argument('--dataset-path',
                       default='data/OmniDocBench/OmniDocBench.json',
                       help='Path to OmniDocBench.json (default: data/OmniDocBench/OmniDocBench.json)')
    
    # Output options
    parser.add_argument('--output-dir', '-o', 
                       default='data/OmniDocBench/',
                       help='Output directory for results (default: data/OmniDocBench/)')
    parser.add_argument('--output-name', '-n',
                       default='word_bbox_results.json',
                       help='Output JSON filename (default: word_bbox_results.json)')
    
    # Processing options
    parser.add_argument('--limit', '-l', 
                       type=int,
                       help='Maximum number of images to process (for dataset mode)')
    parser.add_argument('--lang', 
                       default='ch',
                       choices=['ch', 'en', 'korean', 'japan', 'chinese_cht', 'ta', 'te', 'ka', 'latin', 'arabic', 'cyrillic', 'devanagari'],
                       help='Language for OCR (default: ch)')
    
    # Other options
    parser.add_argument('--verbose', '-v', 
                       action='store_true',
                       help='Enable verbose output')
    parser.add_argument('--show-sample', '-s',
                       action='store_true',
                       help='Print sample result after processing')
    parser.add_argument('--visualize', '--viz',
                       action='store_true',
                       help='Save visualization images with bounding boxes to output directory')
    
    args = parser.parse_args()
    
    # Initialize extractor
    print(f"Initializing PaddleOCR (language: {args.lang})...")
    if args.visualize:
        print(f"Visualization enabled: images will be saved to {args.output_dir}")
    extractor = WordBBoxExtractor(
        lang=args.lang, 
        verbose=args.verbose,
        visualize=args.visualize,
        viz_output_dir=args.output_dir
    )
    
    results = []
    
    # Process input
    if args.image:
        print(f"\nProcessing single image: {args.image}")
        result = extractor.process_image(args.image)
        if result:
            results.append(result)
    
    elif args.dataset:
        print(f"\nProcessing dataset: {args.dataset_path}")
        if args.limit:
            print(f"Limit: {args.limit} images")
        results = extractor.process_from_dataset(args.dataset_path, limit=args.limit)
    
    # Save results
    if results:
        # Save aggregated results only
        save_results(results, args.output_dir, args.output_name)
        
        # Show sample if requested
        if args.show_sample and results:
            print_sample_result(results[0])
    else:
        print("\nNo results to save. Please check your input.")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
