"""
Model Evaluation Module
Confusion Matrix, Precision, Recall, F1 for Detection Models
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field
import cv2


@dataclass
class ConfusionMatrix:
    """Confusion matrix for object detection"""
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_negatives: int = 0  # Not typically used in object detection
    
    @property
    def precision(self) -> float:
        """Precision = TP / (TP + FP)"""
        total = self.true_positives + self.false_positives
        return self.true_positives / total if total > 0 else 0.0
    
    @property
    def recall(self) -> float:
        """Recall = TP / (TP + FN)"""
        total = self.true_positives + self.false_negatives
        return self.true_positives / total if total > 0 else 0.0
    
    @property
    def f1_score(self) -> float:
        """F1 = 2 * (Precision * Recall) / (Precision + Recall)"""
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    
    @property
    def accuracy(self) -> float:
        """Accuracy for detection"""
        total = self.true_positives + self.false_positives + self.false_negatives
        return self.true_positives / total if total > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'TP': self.true_positives,
            'FP': self.false_positives,
            'FN': self.false_negatives,
            'TN': self.true_negatives,
            'precision': round(self.precision, 4),
            'recall': round(self.recall, 4),
            'f1_score': round(self.f1_score, 4),
            'accuracy': round(self.accuracy, 4)
        }


def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    Boxes are in format [x, y, width, height]
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to [x1, y1, x2, y2] format
    box1_coords = [x1, y1, x1 + w1, y1 + h1]
    box2_coords = [x2, y2, x2 + w2, y2 + h2]
    
    # Calculate intersection
    inter_x1 = max(box1_coords[0], box2_coords[0])
    inter_y1 = max(box1_coords[1], box2_coords[1])
    inter_x2 = min(box1_coords[2], box2_coords[2])
    inter_y2 = min(box1_coords[3], box2_coords[3])
    
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height
    
    # Calculate union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def match_detections_to_ground_truth(
    detections: List[Dict],
    ground_truth: List[Dict],
    iou_threshold: float = 0.5
) -> Tuple[int, int, int]:
    """
    Match detections to ground truth annotations.
    
    Returns:
        Tuple of (true_positives, false_positives, false_negatives)
    """
    if not ground_truth:
        return 0, len(detections), 0
    
    if not detections:
        return 0, 0, len(ground_truth)
    
    # Track which GT boxes have been matched
    gt_matched = [False] * len(ground_truth)
    
    true_positives = 0
    false_positives = 0
    
    for det in detections:
        det_bbox = det.get('bbox', [0, 0, 0, 0])
        best_iou = 0
        best_gt_idx = -1
        
        for gt_idx, gt in enumerate(ground_truth):
            if gt_matched[gt_idx]:
                continue
            
            gt_bbox = gt.get('bbox', [0, 0, 0, 0])
            iou = calculate_iou(det_bbox, gt_bbox)
            
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold and best_gt_idx >= 0:
            true_positives += 1
            gt_matched[best_gt_idx] = True
        else:
            false_positives += 1
    
    # Count unmatched ground truth as false negatives
    false_negatives = sum(1 for matched in gt_matched if not matched)
    
    return true_positives, false_positives, false_negatives


class ModelEvaluator:
    """Evaluate detection models against ground truth"""
    
    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        self.results = {}
    
    def evaluate_single_image(
        self,
        detections: List[Dict],
        ground_truth: List[Dict],
        model_name: str = "default"
    ) -> ConfusionMatrix:
        """Evaluate a single image"""
        tp, fp, fn = match_detections_to_ground_truth(
            detections, ground_truth, self.iou_threshold
        )
        
        return ConfusionMatrix(
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn
        )
    
    def evaluate_dataset(
        self,
        detections_dir: Path,
        ground_truth_dir: Path,
        model_name: str = "default"
    ) -> Dict[str, Any]:
        """Evaluate all images in dataset"""
        det_dir = Path(detections_dir)
        gt_dir = Path(ground_truth_dir)
        
        # Aggregate confusion matrix
        total_cm = ConfusionMatrix()
        per_image_results = []
        
        # Find detection files
        det_files = list(det_dir.glob("*_detections.json"))
        
        for det_file in det_files:
            image_name = det_file.stem.replace("_detections", "")
            gt_file = gt_dir / f"{image_name}_gt.json"
            
            if not gt_file.exists():
                continue
            
            # Load detections
            with open(det_file) as f:
                det_data = json.load(f)
            
            # Load ground truth
            with open(gt_file) as f:
                gt_data = json.load(f)
            
            detections = det_data.get('detections', [])
            ground_truth = gt_data.get('annotations', [])
            
            # Evaluate
            cm = self.evaluate_single_image(detections, ground_truth, model_name)
            
            # Accumulate
            total_cm.true_positives += cm.true_positives
            total_cm.false_positives += cm.false_positives
            total_cm.false_negatives += cm.false_negatives
            
            per_image_results.append({
                'image': image_name,
                'metrics': cm.to_dict()
            })
        
        return {
            'model': model_name,
            'iou_threshold': self.iou_threshold,
            'total_images': len(per_image_results),
            'aggregate_metrics': total_cm.to_dict(),
            'per_image_results': per_image_results
        }


def print_confusion_matrix_report(results: Dict[str, Any]):
    """Print formatted confusion matrix report"""
    print("\n" + "=" * 70)
    print(f"CONFUSION MATRIX REPORT - {results['model'].upper()}")
    print("=" * 70)
    
    metrics = results['aggregate_metrics']
    
    print(f"\nIoU Threshold: {results['iou_threshold']}")
    print(f"Total Images: {results['total_images']}")
    
    print("\n┌─────────────────────────────────────────────────────────────────┐")
    print("│                    CONFUSION MATRIX                             │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  True Positives (TP):   {metrics['TP']:>8}                            │")
    print(f"│  False Positives (FP):  {metrics['FP']:>8}                            │")
    print(f"│  False Negatives (FN):  {metrics['FN']:>8}                            │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print("│                    METRICS                                      │")
    print("├─────────────────────────────────────────────────────────────────┤")
    print(f"│  Precision:             {metrics['precision']:>8.4f}                            │")
    print(f"│  Recall:                {metrics['recall']:>8.4f}                            │")
    print(f"│  F1 Score:              {metrics['f1_score']:>8.4f}                            │")
    print(f"│  Accuracy:              {metrics['accuracy']:>8.4f}                            │")
    print("└─────────────────────────────────────────────────────────────────┘")
    
    # Visual confusion matrix
    print("\n                    Predicted")
    print("                  Pos     Neg")
    print(f"          Pos   [{metrics['TP']:>5}] [{metrics['FN']:>5}]   Actual")
    print(f"          Neg   [{metrics['FP']:>5}] [  -  ]")
    
    print("\n" + "=" * 70)


def compare_models(model_results: List[Dict[str, Any]]):
    """Compare multiple models"""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Model':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'TP':>8} {'FP':>8} {'FN':>8}")
    print("-" * 70)
    
    for result in model_results:
        m = result['aggregate_metrics']
        print(f"{result['model']:<20} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1_score']:>10.4f} {m['TP']:>8} {m['FP']:>8} {m['FN']:>8}")
    
    print("-" * 70)
    
    # Find best model
    best_f1 = max(model_results, key=lambda x: x['aggregate_metrics']['f1_score'])
    print(f"\n★ Best F1 Score: {best_f1['model']} ({best_f1['aggregate_metrics']['f1_score']:.4f})")
    
    print("=" * 70)
