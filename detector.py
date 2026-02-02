"""
================================================================================
AERIAL OBJECT DETECTOR - Complete Self-Contained Module
================================================================================

A simple, production-ready detector for aerial/satellite images.
Everything you need in ONE file - code, instructions, and examples.

Author: Detection Pipeline Team
Date: January 2026
Version: 1.0

================================================================================
QUICK START
================================================================================

1. DETECT OBJECTS IN A SINGLE IMAGE:
   
   python detector.py --image "path/to/image.png"

2. DETECT OBJECTS IN A FOLDER:
   
   python detector.py --folder "data/images" --output "results"

3. EVALUATE AGAINST GROUND TRUTH:
   
   python detector.py --folder "data/images" --gt "data/ground_truth" --evaluate

4. USE IN YOUR CODE:

   from detector import detect, detect_batch
   
   # Single image
   results = detect("image.png")
   
   # Multiple images
   results = detect_batch("images/", output_dir="results/")

================================================================================
WHAT THIS DETECTOR DOES
================================================================================

Detects static physical objects in aerial/satellite images:
- Buildings, structures
- Trees, vegetation
- Vehicles, poles
- Any obstacle with distinct edges

OUTPUT FORMAT (ready for spatial analysis):
{
    "bbox": [x, y, width, height],  # Bounding box
    "area": 1250,                    # Pixel area
    "confidence": 0.72,              # Detection confidence
    "category": "obstacle"           # Object type
}

================================================================================
WHY THIS APPROACH?
================================================================================

We tested 4 methods. Edge Detection won:

| Model           | F1 Score | Why                                    |
|-----------------|----------|----------------------------------------|
| Edge Detection  | 0.6032   | ★ Best - edges work well top-down     |
| Classical CV    | 0.5745   | Good but slightly lower precision      |
| YOLO v8         | 0.0076   | Failed - trained on ground-level data  |
| Contour         | 0.0182   | Too many false positives               |

================================================================================
"""

import cv2
import numpy as np
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


# ==============================================================================
# CONFIGURATION - Tune these parameters if needed
# ==============================================================================

@dataclass
class Config:
    """Detection parameters. Adjust these to tune performance."""
    
    # Edge detection
    canny_low: int = 50          # Lower threshold (increase = fewer edges)
    canny_high: int = 150        # Upper threshold (increase = fewer edges)
    
    # Morphology
    kernel_size: int = 5         # Dilation/closing kernel size
    dilate_iterations: int = 2   # How much to expand edges
    
    # Filtering
    min_area: int = 100          # Minimum object size in pixels
    max_area_ratio: float = 0.5  # Max object size as ratio of image
    
    # Preprocessing
    clahe_clip: float = 2.0      # Contrast enhancement strength
    clahe_grid: Tuple[int, int] = (8, 8)  # CLAHE tile size
    blur_size: int = 5           # Gaussian blur kernel size


# Default configuration
DEFAULT_CONFIG = Config()


# ==============================================================================
# CORE FUNCTIONS
# ==============================================================================

def load_image(path: str) -> np.ndarray:
    """
    Load image from file path.
    
    Args:
        path: Path to image file (PNG, JPG, TIFF supported)
    
    Returns:
        BGR image as numpy array
    
    Raises:
        FileNotFoundError: If image cannot be loaded
    """
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return img


def preprocess(image: np.ndarray, config: Config = DEFAULT_CONFIG) -> np.ndarray:
    """
    Preprocess image for detection.
    
    Pipeline:
    1. Grayscale conversion
    2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    3. Gaussian blur to reduce noise
    
    Args:
        image: BGR input image
        config: Detection configuration
    
    Returns:
        Preprocessed grayscale image
    """
    # Step 1: Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Step 2: Enhance contrast with CLAHE
    # This helps detect objects in shadowy areas
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip, 
        tileGridSize=config.clahe_grid
    )
    enhanced = clahe.apply(gray)
    
    # Step 3: Reduce noise with Gaussian blur
    blurred = cv2.GaussianBlur(
        enhanced, 
        (config.blur_size, config.blur_size), 
        0
    )
    
    return blurred


def detect_objects(
    image: np.ndarray, 
    config: Config = DEFAULT_CONFIG
) -> List[Dict]:
    """
    Detect objects using edge detection + contour analysis.
    
    Why edge detection for aerial images?
    - Structures have distinct edges from top-down view
    - Works regardless of object color/texture
    - Simple, fast, and interpretable
    
    Args:
        image: Preprocessed grayscale image
        config: Detection configuration
    
    Returns:
        List of detections, each with bbox, area, confidence, category
    """
    h, w = image.shape[:2]
    max_area = h * w * config.max_area_ratio
    
    # Step 1: Canny edge detection
    edges = cv2.Canny(image, config.canny_low, config.canny_high)
    
    # Step 2: Dilate to connect nearby edge fragments
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, 
        (config.kernel_size, config.kernel_size)
    )
    dilated = cv2.dilate(edges, kernel, iterations=config.dilate_iterations)
    
    # Step 3: Close small gaps
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)
    
    # Step 4: Find contours
    contours, _ = cv2.findContours(
        closed, 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    # Step 5: Extract detections
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter by size
        if area < config.min_area or area > max_area:
            continue
        
        # Get bounding box
        x, y, bw, bh = cv2.boundingRect(contour)
        
        # Calculate confidence from shape regularity
        # More circular/regular shapes = higher confidence
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        confidence = min(0.9, 0.5 + circularity * 0.4)
        
        detections.append({
            'bbox': [int(x), int(y), int(bw), int(bh)],
            'area': int(area),
            'confidence': round(confidence, 3),
            'category': 'obstacle'
        })
    
    return detections


# ==============================================================================
# HIGH-LEVEL API - Use these in your code
# ==============================================================================

def detect(
    image_path: str, 
    config: Config = DEFAULT_CONFIG,
    save_visualization: bool = False
) -> Dict:
    """
    Detect objects in a single image.
    
    Args:
        image_path: Path to image file
        config: Detection configuration
        save_visualization: If True, save annotated image
    
    Returns:
        Dict with 'image', 'detections', 'count'
    
    Example:
        result = detect("aerial_photo.png")
        print(f"Found {result['count']} objects")
        for det in result['detections']:
            print(f"  {det['bbox']} conf={det['confidence']}")
    """
    # Load and process
    image = load_image(image_path)
    processed = preprocess(image, config)
    detections = detect_objects(processed, config)
    
    # Save visualization if requested
    if save_visualization:
        viz = visualize(image, detections)
        viz_path = Path(image_path).stem + "_detected.png"
        cv2.imwrite(viz_path, viz)
    
    return {
        'image': str(image_path),
        'detections': detections,
        'count': len(detections)
    }


def detect_batch(
    input_dir: str,
    output_dir: Optional[str] = None,
    config: Config = DEFAULT_CONFIG,
    save_visualizations: bool = True
) -> Dict:
    """
    Detect objects in all images in a folder.
    
    Args:
        input_dir: Folder containing images
        output_dir: Folder to save results (optional)
        config: Detection configuration
        save_visualizations: Save annotated images
    
    Returns:
        Dict with 'total_images', 'total_detections', 'results'
    
    Example:
        results = detect_batch("data/images", output_dir="results")
        print(f"Processed {results['total_images']} images")
        print(f"Found {results['total_detections']} total objects")
    """
    input_path = Path(input_dir)
    
    # Find all images
    extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
    images = [f for f in input_path.iterdir() if f.suffix.lower() in extensions]
    
    if not images:
        print(f"No images found in {input_dir}")
        return {'total_images': 0, 'total_detections': 0, 'results': []}
    
    # Setup output
    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
    
    # Process each image
    all_results = []
    total_detections = 0
    
    print(f"\nProcessing {len(images)} images...")
    print("-" * 50)
    
    for i, img_path in enumerate(images, 1):
        try:
            result = detect(str(img_path), config)
            all_results.append(result)
            total_detections += result['count']
            
            print(f"[{i}/{len(images)}] {img_path.name}: {result['count']} detections")
            
            # Save outputs
            if output_dir:
                # Save JSON
                json_path = out_path / f"{img_path.stem}_detections.json"
                with open(json_path, 'w') as f:
                    json.dump(result, f, indent=2)
                
                # Save visualization
                if save_visualizations:
                    image = load_image(str(img_path))
                    viz = visualize(image, result['detections'])
                    viz_path = out_path / f"{img_path.stem}_viz.png"
                    cv2.imwrite(str(viz_path), viz)
                    
        except Exception as e:
            print(f"[{i}/{len(images)}] {img_path.name}: ERROR - {e}")
            all_results.append({'image': str(img_path), 'error': str(e)})
    
    print("-" * 50)
    print(f"Total: {total_detections} detections in {len(images)} images")
    
    return {
        'total_images': len(images),
        'total_detections': total_detections,
        'results': all_results
    }


# ==============================================================================
# EVALUATION
# ==============================================================================

def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """Calculate Intersection over Union between two boxes [x, y, w, h]."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union_area = w1 * h1 + w2 * h2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def evaluate(
    detections: List[Dict], 
    ground_truth: List[Dict], 
    iou_threshold: float = 0.5
) -> Dict:
    """
    Evaluate detections against ground truth.
    
    Args:
        detections: List of detected objects
        ground_truth: List of actual objects
        iou_threshold: Minimum IoU to count as match
    
    Returns:
        Dict with TP, FP, FN, precision, recall, f1_score
    """
    if not ground_truth:
        return {'TP': 0, 'FP': len(detections), 'FN': 0, 
                'precision': 0, 'recall': 0, 'f1_score': 0}
    
    if not detections:
        return {'TP': 0, 'FP': 0, 'FN': len(ground_truth),
                'precision': 0, 'recall': 0, 'f1_score': 0}
    
    gt_matched = [False] * len(ground_truth)
    tp = 0
    
    for det in detections:
        best_iou, best_idx = 0, -1
        
        for idx, gt in enumerate(ground_truth):
            if gt_matched[idx]:
                continue
            iou = calculate_iou(det['bbox'], gt['bbox'])
            if iou > best_iou:
                best_iou, best_idx = iou, idx
        
        if best_iou >= iou_threshold and best_idx >= 0:
            tp += 1
            gt_matched[best_idx] = True
    
    fp = len(detections) - tp
    fn = sum(1 for m in gt_matched if not m)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'TP': tp, 'FP': fp, 'FN': fn,
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1_score': round(f1, 4)
    }


# ==============================================================================
# VISUALIZATION
# ==============================================================================

def visualize(image: np.ndarray, detections: List[Dict]) -> np.ndarray:
    """
    Draw bounding boxes on image.
    
    Args:
        image: Original BGR image
        detections: List of detections
    
    Returns:
        Annotated image
    """
    viz = image.copy()
    
    for det in detections:
        x, y, w, h = det['bbox']
        conf = det['confidence']
        
        # Color based on confidence (green=high, red=low)
        color = (0, int(255 * conf), int(255 * (1 - conf)))
        
        # Draw box
        cv2.rectangle(viz, (x, y), (x + w, y + h), color, 2)
        
        # Draw label
        label = f"{conf:.2f}"
        cv2.putText(viz, label, (x, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return viz


# ==============================================================================
# COMMAND LINE INTERFACE
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Aerial Object Detector",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python detector.py --image photo.png
  python detector.py --folder data/images --output results
  python detector.py --folder data/images --gt ground_truth --evaluate
        """
    )
    
    parser.add_argument('--image', type=str, help='Single image path')
    parser.add_argument('--folder', type=str, help='Folder of images')
    parser.add_argument('--output', type=str, help='Output folder for results')
    parser.add_argument('--gt', type=str, help='Ground truth folder (for evaluation)')
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation')
    parser.add_argument('--min-area', type=int, default=100, help='Minimum object area')
    parser.add_argument('--no-viz', action='store_true', help='Skip visualizations')
    
    args = parser.parse_args()
    
    # Configure
    config = Config(min_area=args.min_area)
    
    if args.image:
        # Single image mode
        result = detect(args.image, config, save_visualization=not args.no_viz)
        print(f"\nFound {result['count']} objects in {args.image}")
        for det in result['detections']:
            print(f"  bbox={det['bbox']}, conf={det['confidence']:.2f}")
    
    elif args.folder:
        # Batch mode
        results = detect_batch(
            args.folder, 
            output_dir=args.output,
            config=config,
            save_visualizations=not args.no_viz
        )
        
        # Evaluation if ground truth provided
        if args.evaluate and args.gt:
            print("\nEvaluating against ground truth...")
            gt_path = Path(args.gt)
            
            total_tp, total_fp, total_fn = 0, 0, 0
            
            for res in results['results']:
                if 'error' in res:
                    continue
                
                img_name = Path(res['image']).stem
                gt_file = gt_path / f"{img_name}_gt.json"
                
                if gt_file.exists():
                    with open(gt_file) as f:
                        gt_data = json.load(f)
                    gt_annots = gt_data.get('annotations', [])
                    
                    metrics = evaluate(res['detections'], gt_annots)
                    total_tp += metrics['TP']
                    total_fp += metrics['FP']
                    total_fn += metrics['FN']
            
            # Final metrics
            precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
            recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            print("\n" + "=" * 50)
            print("EVALUATION RESULTS")
            print("=" * 50)
            print(f"True Positives:  {total_tp}")
            print(f"False Positives: {total_fp}")
            print(f"False Negatives: {total_fn}")
            print(f"Precision:       {precision:.4f}")
            print(f"Recall:          {recall:.4f}")
            print(f"F1 Score:        {f1:.4f}")
            print("=" * 50)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
