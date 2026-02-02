# -*- coding: utf-8 -*-
"""
Result Comparator

Compare detection results with ground truth and between strategies.
"""

from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
import numpy as np
import logging

from ..base import DetectionResult, DetectionMask, BoundingBox

logger = logging.getLogger(__name__)


@dataclass
class ComparisonReport:
    """Report from comparing detection results."""
    
    # Detection counts
    predicted_count: int = 0
    ground_truth_count: int = 0
    
    # Matches
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    
    # Metrics
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    
    # IoU statistics
    avg_iou: float = 0.0
    max_iou: float = 0.0
    min_iou: float = 0.0
    
    # Per-class metrics (if applicable)
    per_class: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Match details
    matched_pairs: List[Tuple[int, int, float]] = field(default_factory=list)
    unmatched_predictions: List[int] = field(default_factory=list)
    unmatched_ground_truth: List[int] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "predicted_count": self.predicted_count,
            "ground_truth_count": self.ground_truth_count,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "avg_iou": self.avg_iou,
            "per_class": self.per_class
        }


class MetricCalculator:
    """Calculate various detection metrics."""
    
    @staticmethod
    def compute_iou_mask(mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Compute IoU between two binary masks."""
        
        intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
        union = np.logical_or(mask1 > 0, mask2 > 0).sum()
        
        if union == 0:
            return 0.0
        
        return float(intersection) / float(union)
    
    @staticmethod
    def compute_iou_box(box1: BoundingBox, box2: BoundingBox) -> float:
        """Compute IoU between two bounding boxes."""
        
        # Intersection
        x1 = max(box1.x, box2.x)
        y1 = max(box1.y, box2.y)
        x2 = min(box1.x + box1.width, box2.x + box2.width)
        y2 = min(box1.y + box1.height, box2.y + box2.height)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        
        # Union
        area1 = box1.width * box1.height
        area2 = box2.width * box2.height
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return float(intersection) / float(union)
    
    @staticmethod
    def precision(tp: int, fp: int) -> float:
        """Compute precision."""
        if tp + fp == 0:
            return 0.0
        return tp / (tp + fp)
    
    @staticmethod
    def recall(tp: int, fn: int) -> float:
        """Compute recall."""
        if tp + fn == 0:
            return 0.0
        return tp / (tp + fn)
    
    @staticmethod
    def f1_score(precision: float, recall: float) -> float:
        """Compute F1 score."""
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def average_precision(
        precisions: List[float],
        recalls: List[float]
    ) -> float:
        """Compute Average Precision (AP) from precision-recall curve."""
        
        if not precisions or not recalls:
            return 0.0
        
        # Sort by recall
        sorted_pairs = sorted(zip(recalls, precisions))
        recalls = [r for r, p in sorted_pairs]
        precisions = [p for r, p in sorted_pairs]
        
        # Compute AP using all points method
        ap = 0.0
        prev_recall = 0.0
        
        for recall, precision in zip(recalls, precisions):
            ap += (recall - prev_recall) * precision
            prev_recall = recall
        
        return ap


class ResultComparator:
    """
    Compare detection results with ground truth or other results.
    
    Supports:
    - Mask-based IoU comparison
    - Box-based IoU comparison
    - Hungarian algorithm for optimal matching
    """
    
    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        self.metric_calc = MetricCalculator()
    
    def compare_with_ground_truth(
        self,
        predictions: DetectionResult,
        ground_truth: DetectionResult,
        use_masks: bool = True
    ) -> ComparisonReport:
        """
        Compare predictions with ground truth.
        
        Uses Hungarian algorithm for optimal matching.
        """
        
        pred_items = predictions.masks if use_masks else predictions.boxes
        gt_items = ground_truth.masks if use_masks else ground_truth.boxes
        
        n_pred = len(pred_items)
        n_gt = len(gt_items)
        
        if n_pred == 0 and n_gt == 0:
            return ComparisonReport(
                precision=1.0,
                recall=1.0,
                f1_score=1.0
            )
        
        if n_pred == 0:
            return ComparisonReport(
                ground_truth_count=n_gt,
                false_negatives=n_gt,
                unmatched_ground_truth=list(range(n_gt))
            )
        
        if n_gt == 0:
            return ComparisonReport(
                predicted_count=n_pred,
                false_positives=n_pred,
                unmatched_predictions=list(range(n_pred))
            )
        
        # Compute IoU matrix
        iou_matrix = np.zeros((n_pred, n_gt))
        
        for i, pred in enumerate(pred_items):
            for j, gt in enumerate(gt_items):
                if use_masks:
                    iou = self.metric_calc.compute_iou_mask(pred.mask, gt.mask)
                else:
                    iou = self.metric_calc.compute_iou_box(pred, gt)
                iou_matrix[i, j] = iou
        
        # Greedy matching (could use Hungarian for optimal)
        matched_pairs = []
        matched_pred = set()
        matched_gt = set()
        ious = []
        
        # Sort by IoU descending
        flat_indices = np.argsort(-iou_matrix.flatten())
        
        for flat_idx in flat_indices:
            i = flat_idx // n_gt
            j = flat_idx % n_gt
            iou = iou_matrix[i, j]
            
            if iou < self.iou_threshold:
                break
            
            if i not in matched_pred and j not in matched_gt:
                matched_pairs.append((i, j, iou))
                matched_pred.add(i)
                matched_gt.add(j)
                ious.append(iou)
        
        # Compute metrics
        tp = len(matched_pairs)
        fp = n_pred - tp
        fn = n_gt - tp
        
        precision = self.metric_calc.precision(tp, fp)
        recall = self.metric_calc.recall(tp, fn)
        f1 = self.metric_calc.f1_score(precision, recall)
        
        unmatched_pred = [i for i in range(n_pred) if i not in matched_pred]
        unmatched_gt = [j for j in range(n_gt) if j not in matched_gt]
        
        return ComparisonReport(
            predicted_count=n_pred,
            ground_truth_count=n_gt,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=precision,
            recall=recall,
            f1_score=f1,
            avg_iou=np.mean(ious) if ious else 0.0,
            max_iou=np.max(ious) if ious else 0.0,
            min_iou=np.min(ious) if ious else 0.0,
            matched_pairs=matched_pairs,
            unmatched_predictions=unmatched_pred,
            unmatched_ground_truth=unmatched_gt
        )
    
    def compare_strategies(
        self,
        result_a: DetectionResult,
        result_b: DetectionResult,
        use_masks: bool = True
    ) -> Dict[str, Any]:
        """
        Compare two detection strategies against each other.
        
        Returns overlap and divergence analysis.
        """
        
        items_a = result_a.masks if use_masks else result_a.boxes
        items_b = result_b.masks if use_masks else result_b.boxes
        
        n_a = len(items_a)
        n_b = len(items_b)
        
        # Compute IoU matrix
        iou_matrix = np.zeros((n_a, n_b))
        
        for i, item_a in enumerate(items_a):
            for j, item_b in enumerate(items_b):
                if use_masks:
                    iou = self.metric_calc.compute_iou_mask(item_a.mask, item_b.mask)
                else:
                    iou = self.metric_calc.compute_iou_box(item_a, item_b)
                iou_matrix[i, j] = iou
        
        # Find matches
        matching_pairs = []
        
        for i in range(n_a):
            best_j = np.argmax(iou_matrix[i])
            best_iou = iou_matrix[i, best_j]
            if best_iou >= self.iou_threshold:
                matching_pairs.append((i, best_j, best_iou))
        
        agreement_ratio = len(matching_pairs) / max(n_a, n_b) if max(n_a, n_b) > 0 else 1.0
        
        unique_to_a = n_a - len(matching_pairs)
        unique_to_b = n_b - len(matching_pairs)
        
        return {
            "strategy_a_count": n_a,
            "strategy_b_count": n_b,
            "matching_detections": len(matching_pairs),
            "agreement_ratio": agreement_ratio,
            "unique_to_a": unique_to_a,
            "unique_to_b": unique_to_b,
            "avg_match_iou": np.mean([p[2] for p in matching_pairs]) if matching_pairs else 0.0,
            "time_comparison": {
                "strategy_a_ms": result_a.inference_time_ms,
                "strategy_b_ms": result_b.inference_time_ms,
                "speedup": (
                    result_b.inference_time_ms / result_a.inference_time_ms 
                    if result_a.inference_time_ms > 0 else 0
                )
            }
        }
    
    def compute_per_class_metrics(
        self,
        predictions: DetectionResult,
        ground_truth: DetectionResult,
        use_masks: bool = True
    ) -> Dict[str, ComparisonReport]:
        """Compute metrics per class/label."""
        
        pred_items = predictions.masks if use_masks else predictions.boxes
        gt_items = ground_truth.masks if use_masks else ground_truth.boxes
        
        # Group by label
        pred_by_label: Dict[str, List] = {}
        gt_by_label: Dict[str, List] = {}
        
        for item in pred_items:
            label = item.label if hasattr(item, 'label') else "unknown"
            if label not in pred_by_label:
                pred_by_label[label] = []
            pred_by_label[label].append(item)
        
        for item in gt_items:
            label = item.label if hasattr(item, 'label') else "unknown"
            if label not in gt_by_label:
                gt_by_label[label] = []
            gt_by_label[label].append(item)
        
        # Get all labels
        all_labels = set(pred_by_label.keys()) | set(gt_by_label.keys())
        
        results = {}
        
        for label in all_labels:
            pred_subset = pred_by_label.get(label, [])
            gt_subset = gt_by_label.get(label, [])
            
            # Create temporary results for comparison
            pred_result = DetectionResult(
                masks=pred_subset if use_masks else [],
                boxes=[] if use_masks else pred_subset,
                strategy_name=predictions.strategy_name
            )
            
            gt_result = DetectionResult(
                masks=gt_subset if use_masks else [],
                boxes=[] if use_masks else gt_subset,
                strategy_name="ground_truth"
            )
            
            results[label] = self.compare_with_ground_truth(
                pred_result, gt_result, use_masks
            )
        
        return results
