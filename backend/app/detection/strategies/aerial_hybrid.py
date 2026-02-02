"""
Aerial-Optimized Hybrid Detection Strategy

Combines multiple approaches optimized for aerial/satellite imagery:
1. SAHI (Sliced Aided Hyper Inference) for small object detection
2. Adaptive thresholding for structure detection
3. Edge-based detection for obstacles
4. Morphological analysis for vegetation/obstacles

Note: Standard YOLO performs poorly on aerial imagery because:
- It's trained on ground-level COCO images
- Aerial images have different scale/perspective
- Objects appear smaller and from top-down view

This strategy uses classical CV methods optimized for aerial imagery
until a custom-trained aerial model is available.
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
import json


@dataclass 
class AerialConfig:
    """Configuration for aerial detection"""
    # Slicing for small objects
    slice_size: int = 256
    overlap_ratio: float = 0.25
    
    # Detection thresholds
    edge_low: int = 30
    edge_high: int = 100
    
    min_area: int = 100
    max_area_ratio: float = 0.4
    
    # Structure detection
    adaptive_block_size: int = 11
    adaptive_c: int = 2
    
    # Confidence settings
    base_confidence: float = 0.6
    nms_threshold: float = 0.4


class AerialDetector:
    """
    Multi-method aerial image detector
    
    Methods:
    1. Multi-scale edge detection
    2. Adaptive thresholding for structures
    3. Color-based segmentation
    4. Morphological obstacle detection
    5. SAHI-style sliced inference
    """
    
    def __init__(self, config: Optional[AerialConfig] = None):
        self.config = config or AerialConfig()
        
    def detect_edges_multiscale(self, image: np.ndarray) -> List[Dict]:
        """Multi-scale edge detection for various object sizes"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        h, w = gray.shape
        max_area = h * w * self.config.max_area_ratio
        
        detections = []
        
        # Apply at multiple scales
        scales = [1.0, 0.75, 0.5]
        
        for scale in scales:
            if scale != 1.0:
                scaled = cv2.resize(gray, None, fx=scale, fy=scale)
            else:
                scaled = gray
            
            # Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(scaled, (5, 5), 0)
            
            # Canny edge detection
            edges = cv2.Canny(
                blurred, 
                self.config.edge_low, 
                self.config.edge_high
            )
            
            # Dilate to connect nearby edges
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            edges = cv2.dilate(edges, kernel, iterations=2)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Scale back area
                scaled_area = area / (scale ** 2)
                
                if scaled_area < self.config.min_area or scaled_area > max_area:
                    continue
                
                x, y, bw, bh = cv2.boundingRect(contour)
                
                # Scale coordinates back
                x = int(x / scale)
                y = int(y / scale)
                bw = int(bw / scale)
                bh = int(bh / scale)
                
                # Calculate confidence based on contour properties
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
                
                confidence = min(0.9, self.config.base_confidence + circularity * 0.2)
                
                detections.append({
                    'bbox': [x, y, bw, bh],
                    'area': scaled_area,
                    'confidence': confidence,
                    'category': 'edge_object',
                    'method': 'edge_multiscale'
                })
        
        return detections
    
    def detect_structures(self, image: np.ndarray) -> List[Dict]:
        """Detect structures using adaptive thresholding"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        h, w = gray.shape
        max_area = h * w * self.config.max_area_ratio
        
        detections = []
        
        # Adaptive threshold
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.config.adaptive_block_size,
            self.config.adaptive_c
        )
        
        # Clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < self.config.min_area * 2 or area > max_area:
                continue
            
            x, y, bw, bh = cv2.boundingRect(contour)
            
            # Prefer rectangular structures
            rect_area = bw * bh
            extent = area / rect_area if rect_area > 0 else 0
            
            confidence = min(0.85, self.config.base_confidence + extent * 0.15)
            
            detections.append({
                'bbox': [x, y, bw, bh],
                'area': area,
                'confidence': confidence,
                'category': 'structure',
                'method': 'adaptive_threshold'
            })
        
        return detections
    
    def detect_vegetation(self, image: np.ndarray) -> List[Dict]:
        """Detect vegetation using color segmentation"""
        if len(image.shape) != 3:
            return []
        
        h, w = image.shape[:2]
        max_area = h * w * self.config.max_area_ratio
        
        detections = []
        
        # Convert to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Green vegetation mask
        lower_green = np.array([35, 30, 30])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Brown/earth tones (potential obstacles)
        lower_brown = np.array([10, 50, 50])
        upper_brown = np.array([25, 255, 200])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        
        for mask, category in [(green_mask, 'vegetation'), (brown_mask, 'earth_feature')]:
            # Clean up mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if area < self.config.min_area * 3 or area > max_area:
                    continue
                
                x, y, bw, bh = cv2.boundingRect(contour)
                
                detections.append({
                    'bbox': [x, y, bw, bh],
                    'area': area,
                    'confidence': 0.7,
                    'category': category,
                    'method': 'color_segmentation'
                })
        
        return detections
    
    def detect_sliced(self, image: np.ndarray) -> List[Dict]:
        """SAHI-style sliced detection for small objects"""
        h, w = image.shape[:2]
        
        step = int(self.config.slice_size * (1 - self.config.overlap_ratio))
        detections = []
        
        for y in range(0, h, step):
            for x in range(0, w, step):
                # Extract slice
                y1, y2 = y, min(y + self.config.slice_size, h)
                x1, x2 = x, min(x + self.config.slice_size, w)
                
                slice_img = image[y1:y2, x1:x2]
                
                if slice_img.shape[0] < 50 or slice_img.shape[1] < 50:
                    continue
                
                # Run edge detection on slice
                slice_dets = self._detect_on_slice(slice_img, x1, y1)
                detections.extend(slice_dets)
        
        return detections
    
    def _detect_on_slice(
        self, 
        slice_img: np.ndarray, 
        offset_x: int, 
        offset_y: int
    ) -> List[Dict]:
        """Detection on a single slice"""
        if len(slice_img.shape) == 3:
            gray = cv2.cvtColor(slice_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = slice_img
        
        detections = []
        
        # Apply Laplacian for edge detection
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = np.uint8(np.absolute(laplacian))
        
        _, thresh = cv2.threshold(laplacian, 30, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.dilate(thresh, kernel, iterations=1)
        
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < 50 or area > self.config.slice_size ** 2 * 0.5:
                continue
            
            x, y, bw, bh = cv2.boundingRect(contour)
            
            detections.append({
                'bbox': [x + offset_x, y + offset_y, bw, bh],
                'area': area,
                'confidence': 0.65,
                'category': 'small_object',
                'method': 'sliced_detection'
            })
        
        return detections
    
    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """Run all detection methods and merge results"""
        all_detections = []
        
        # Method 1: Multi-scale edge detection
        edge_dets = self.detect_edges_multiscale(image)
        all_detections.extend(edge_dets)
        
        # Method 2: Structure detection
        struct_dets = self.detect_structures(image)
        all_detections.extend(struct_dets)
        
        # Method 3: Vegetation/color detection
        veg_dets = self.detect_vegetation(image)
        all_detections.extend(veg_dets)
        
        # Method 4: Sliced detection for small objects
        slice_dets = self.detect_sliced(image)
        all_detections.extend(slice_dets)
        
        # Apply NMS to remove duplicates
        merged = self._nms(all_detections)
        
        return {
            'detections': merged,
            'model': 'aerial_hybrid',
            'total_detections': len(merged),
            'breakdown': {
                'edge': len(edge_dets),
                'structure': len(struct_dets),
                'vegetation': len(veg_dets),
                'sliced': len(slice_dets)
            }
        }
    
    def _nms(self, detections: List[Dict]) -> List[Dict]:
        """Non-maximum suppression"""
        if not detections:
            return []
        
        # Sort by confidence
        detections = sorted(
            detections, 
            key=lambda x: x.get('confidence', 0), 
            reverse=True
        )
        
        keep = []
        
        while detections:
            best = detections.pop(0)
            keep.append(best)
            
            remaining = []
            for det in detections:
                iou = self._calculate_iou(best['bbox'], det['bbox'])
                if iou < self.config.nms_threshold:
                    remaining.append(det)
            
            detections = remaining
        
        return keep
    
    def _calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate IoU"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Intersection
        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(x1 + w1, x2 + w2)
        inter_y2 = min(y1 + h1, y2 + h2)
        
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        
        # Union
        union_area = w1 * h1 + w2 * h2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0


def evaluate_aerial_detector(
    input_dir: str = "data/images",
    output_dir: str = "data/pipeline_output"
) -> Dict[str, Any]:
    """Evaluate aerial detector"""
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    gt_dir = output_path / "ground_truth"
    
    # Create output directory
    det_dir = output_path / "detections_aerial_hybrid"
    det_dir.mkdir(parents=True, exist_ok=True)
    
    # Find images
    image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
    images = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]
    
    print(f"\n{'=' * 60}")
    print("AERIAL HYBRID DETECTOR EVALUATION")
    print(f"{'=' * 60}")
    print(f"Images: {len(images)}")
    print(f"Output: {det_dir}")
    print(f"{'=' * 60}\n")
    
    detector = AerialDetector()
    
    total_tp, total_fp, total_fn = 0, 0, 0
    
    for i, image_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {image_path.name}", end=" ")
        
        image = cv2.imread(str(image_path))
        if image is None:
            print("- Error")
            continue
        
        # Run detection
        result = detector.detect(image)
        
        # Save detections
        det_path = det_dir / f"{image_path.stem}_detections.json"
        with open(det_path, 'w') as f:
            json.dump(result, f, indent=2)
        
        # Load ground truth
        gt_path = gt_dir / f"{image_path.stem}_gt.json"
        if gt_path.exists():
            with open(gt_path) as f:
                gt_data = json.load(f)
            
            gt_annotations = gt_data.get('annotations', [])
            
            # Match detections
            tp, fp, fn = match_detections(
                result['detections'],
                gt_annotations,
                iou_threshold=0.5
            )
            
            total_tp += tp
            total_fp += fp
            total_fn += fn
            
            print(f"→ {len(result['detections'])} dets (TP:{tp} FP:{fp} FN:{fn})")
        else:
            print(f"→ {len(result['detections'])} detections")
    
    # Calculate metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    results = {
        'model': 'aerial_hybrid',
        'aggregate_metrics': {
            'TP': total_tp,
            'FP': total_fp,
            'FN': total_fn,
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4)
        }
    }
    
    print(f"\n{'=' * 60}")
    print("AERIAL HYBRID DETECTOR RESULTS")
    print(f"{'=' * 60}")
    print(f"┌─────────────────────────────────────────────────────────┐")
    print(f"│  Model: Aerial Hybrid (Edge + Structure + Color + SAHI)│")
    print(f"├─────────────────────────────────────────────────────────┤")
    print(f"│  True Positives (TP):   {total_tp:>8}                        │")
    print(f"│  False Positives (FP):  {total_fp:>8}                        │")
    print(f"│  False Negatives (FN):  {total_fn:>8}                        │")
    print(f"├─────────────────────────────────────────────────────────┤")
    print(f"│  Precision:             {precision:>8.4f}                        │")
    print(f"│  Recall:                {recall:>8.4f}                        │")
    print(f"│  F1 Score:              {f1:>8.4f}                        │")
    print(f"└─────────────────────────────────────────────────────────┘")
    print(f"{'=' * 60}\n")
    
    # Save results
    results_path = output_path / "aerial_hybrid_evaluation.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    return results


def match_detections(
    detections: List[Dict],
    ground_truth: List[Dict],
    iou_threshold: float = 0.5
) -> Tuple[int, int, int]:
    """Match detections to ground truth"""
    if not ground_truth:
        return 0, len(detections), 0
    if not detections:
        return 0, 0, len(ground_truth)
    
    gt_matched = [False] * len(ground_truth)
    tp = 0
    
    for det in detections:
        det_bbox = det.get('bbox', [0, 0, 0, 0])
        best_iou = 0
        best_idx = -1
        
        for gt_idx, gt in enumerate(ground_truth):
            if gt_matched[gt_idx]:
                continue
            
            gt_bbox = gt.get('bbox', [0, 0, 0, 0])
            
            # Calculate IoU
            x1, y1, w1, h1 = det_bbox
            x2, y2, w2, h2 = gt_bbox
            
            inter_x1 = max(x1, x2)
            inter_y1 = max(y1, y2)
            inter_x2 = min(x1 + w1, x2 + w2)
            inter_y2 = min(y1 + h1, y2 + h2)
            
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            union_area = w1 * h1 + w2 * h2 - inter_area
            
            iou = inter_area / union_area if union_area > 0 else 0
            
            if iou > best_iou:
                best_iou = iou
                best_idx = gt_idx
        
        if best_iou >= iou_threshold and best_idx >= 0:
            tp += 1
            gt_matched[best_idx] = True
    
    fp = len(detections) - tp
    fn = sum(1 for m in gt_matched if not m)
    
    return tp, fp, fn


if __name__ == "__main__":
    results = evaluate_aerial_detector(
        input_dir="data/images",
        output_dir="data/pipeline_output"
    )
