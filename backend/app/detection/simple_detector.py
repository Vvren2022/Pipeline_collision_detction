"""
Simple Object Detector for Aerial/Satellite Images
===================================================
Clean, debuggable implementation without over-engineering.

Author: Detection Pipeline Team
Date: January 2026
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple


def load_image(path: str) -> np.ndarray:
    """Load image from path."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    return img


def preprocess(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for better detection.
    
    Steps:
    1. Convert to grayscale
    2. Apply CLAHE for contrast enhancement
    3. Gaussian blur to reduce noise
    """
    # Step 1: Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Step 2: CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Step 3: Blur to reduce noise
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    
    return blurred


def detect_objects(image: np.ndarray, min_area: int = 100) -> List[Dict]:
    """
    Detect objects using edge detection + contour analysis.
    
    Why this approach?
    - YOLO fails on aerial images (trained on ground-level COCO data)
    - Edge detection works well for detecting structures from top-down view
    - Simple, fast, and interpretable
    
    Args:
        image: Preprocessed grayscale image
        min_area: Minimum contour area to consider (filters noise)
    
    Returns:
        List of detections with bbox, area, confidence
    """
    # Edge detection using Canny
    edges = cv2.Canny(image, 50, 150)
    
    # Dilate edges to connect nearby fragments
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edges, kernel, iterations=2)
    
    # Close small gaps
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter small noise
        if area < min_area:
            continue
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        # Calculate confidence based on shape regularity
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        
        # More regular shapes = higher confidence
        confidence = min(0.9, 0.5 + circularity * 0.4)
        
        detections.append({
            'bbox': [x, y, w, h],
            'area': area,
            'confidence': round(confidence, 3),
            'category': 'obstacle'
        })
    
    return detections


def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """Calculate Intersection over Union between two boxes [x, y, w, h]."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Intersection coordinates
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    # Intersection area
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    
    # Union area
    union_area = w1 * h1 + w2 * h2 - inter_area
    
    return inter_area / union_area if union_area > 0 else 0


def evaluate(detections: List[Dict], ground_truth: List[Dict], iou_threshold: float = 0.5) -> Dict:
    """
    Evaluate detections against ground truth.
    
    Returns:
        Dict with TP, FP, FN, precision, recall, f1
    """
    if not ground_truth:
        return {'TP': 0, 'FP': len(detections), 'FN': 0}
    
    if not detections:
        return {'TP': 0, 'FP': 0, 'FN': len(ground_truth)}
    
    gt_matched = [False] * len(ground_truth)
    tp = 0
    
    for det in detections:
        best_iou = 0
        best_idx = -1
        
        for idx, gt in enumerate(ground_truth):
            if gt_matched[idx]:
                continue
            
            iou = calculate_iou(det['bbox'], gt['bbox'])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        
        if best_iou >= iou_threshold and best_idx >= 0:
            tp += 1
            gt_matched[best_idx] = True
    
    fp = len(detections) - tp
    fn = sum(1 for m in gt_matched if not m)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'TP': tp,
        'FP': fp,
        'FN': fn,
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1_score': round(f1, 4)
    }


# ============================================================
# MAIN PIPELINE - Easy to debug, step by step
# ============================================================

def run_detection(image_path: str) -> List[Dict]:
    """
    Run full detection pipeline on single image.
    
    Debug tip: Add print statements at each step to trace issues.
    """
    # Step 1: Load
    image = load_image(image_path)
    # print(f"Loaded: {image.shape}")
    
    # Step 2: Preprocess
    processed = preprocess(image)
    # print(f"Preprocessed: {processed.shape}")
    
    # Step 3: Detect
    detections = detect_objects(processed)
    # print(f"Found {len(detections)} objects")
    
    return detections


if __name__ == "__main__":
    # Quick test
    import sys
    
    if len(sys.argv) > 1:
        path = sys.argv[1]
        dets = run_detection(path)
        print(f"Detections: {len(dets)}")
        for d in dets[:5]:
            print(f"  - bbox={d['bbox']}, conf={d['confidence']}")
    else:
        print("Usage: python simple_detector.py <image_path>")
