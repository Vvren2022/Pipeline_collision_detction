# -*- coding: utf-8 -*-
"""
Non-Maximum Suppression (NMS) Post-Processors

Remove overlapping detections, keeping the most confident.
"""

from typing import Dict, Any, Optional, List
import numpy as np
import logging

from .base import PostProcessor
from ..base import DetectionResult, DetectionMask, BoundingBox

logger = logging.getLogger(__name__)


class NMSProcessor(PostProcessor):
    """
    Standard Non-Maximum Suppression.
    
    Removes overlapping detections, keeping the one with highest confidence.
    Critical for removing duplicates from ensemble/SAHI slicing.
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.5,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="nms", config=config)
        self.iou_threshold = iou_threshold
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Apply NMS to boxes and masks."""
        
        nms_boxes = self._nms_boxes(result.boxes)
        nms_masks = self._nms_masks(result.masks)
        
        return DetectionResult(
            masks=nms_masks,
            boxes=nms_boxes,
            strategy_name=result.strategy_name,
            prompts_used=result.prompts_used,
            inference_time_ms=result.inference_time_ms,
            timestamp=result.timestamp,
            image_width=result.image_width,
            image_height=result.image_height,
            image_path=result.image_path,
            crs=result.crs,
            transform=result.transform,
            metadata={
                **result.metadata,
                "nms": {
                    "iou_threshold": self.iou_threshold,
                    "boxes_before": len(result.boxes),
                    "boxes_after": len(nms_boxes),
                    "masks_before": len(result.masks),
                    "masks_after": len(nms_masks),
                }
            }
        )
    
    def _nms_boxes(self, boxes: List[BoundingBox]) -> List[BoundingBox]:
        """Apply NMS to bounding boxes."""
        if not boxes:
            return []
        
        # Sort by confidence (descending)
        sorted_boxes = sorted(boxes, key=lambda b: b.confidence, reverse=True)
        
        kept = []
        while sorted_boxes:
            # Keep highest confidence box
            best = sorted_boxes.pop(0)
            kept.append(best)
            
            # Remove overlapping boxes
            sorted_boxes = [
                b for b in sorted_boxes
                if self._calculate_iou_boxes(best, b) < self.iou_threshold
            ]
        
        return kept
    
    def _nms_masks(self, masks: List[DetectionMask]) -> List[DetectionMask]:
        """Apply NMS to masks based on IoU."""
        if not masks:
            return []
        
        sorted_masks = sorted(masks, key=lambda m: m.confidence, reverse=True)
        
        kept = []
        while sorted_masks:
            best = sorted_masks.pop(0)
            kept.append(best)
            
            sorted_masks = [
                m for m in sorted_masks
                if self._calculate_iou_masks(best.mask, m.mask) < self.iou_threshold
            ]
        
        return kept
    
    def _calculate_iou_boxes(self, box1: BoundingBox, box2: BoundingBox) -> float:
        """Calculate IoU between two bounding boxes."""
        x1 = max(box1.x1, box2.x1)
        y1 = max(box1.y1, box2.y1)
        x2 = min(box1.x2, box2.x2)
        y2 = min(box1.y2, box2.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = box1.area + box2.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_iou_masks(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """Calculate IoU between two binary masks."""
        # Ensure same shape
        if mask1.shape != mask2.shape:
            return 0.0
        
        intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
        union = np.logical_or(mask1 > 0, mask2 > 0).sum()
        
        return intersection / union if union > 0 else 0.0


class SoftNMSProcessor(PostProcessor):
    """
    Soft Non-Maximum Suppression.
    
    Instead of removing overlapping boxes, reduces their confidence.
    Preserves more detections in dense scenes.
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.5,
        sigma: float = 0.5,
        score_threshold: float = 0.1,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="soft_nms", config=config)
        self.iou_threshold = iou_threshold
        self.sigma = sigma
        self.score_threshold = score_threshold
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Apply Soft-NMS to boxes."""
        
        soft_nms_boxes = self._soft_nms_boxes(result.boxes)
        
        return DetectionResult(
            masks=result.masks,  # Keep masks unchanged
            boxes=soft_nms_boxes,
            strategy_name=result.strategy_name,
            prompts_used=result.prompts_used,
            inference_time_ms=result.inference_time_ms,
            timestamp=result.timestamp,
            image_width=result.image_width,
            image_height=result.image_height,
            image_path=result.image_path,
            crs=result.crs,
            transform=result.transform,
            metadata={
                **result.metadata,
                "soft_nms": {
                    "sigma": self.sigma,
                    "boxes_before": len(result.boxes),
                    "boxes_after": len(soft_nms_boxes),
                }
            }
        )
    
    def _soft_nms_boxes(self, boxes: List[BoundingBox]) -> List[BoundingBox]:
        """Apply Soft-NMS using Gaussian penalty."""
        if not boxes:
            return []
        
        # Convert to mutable list with scores
        box_data = [
            {"box": b, "score": b.confidence}
            for b in boxes
        ]
        
        # Process boxes
        for i in range(len(box_data)):
            # Find max score
            max_idx = i
            for j in range(i + 1, len(box_data)):
                if box_data[j]["score"] > box_data[max_idx]["score"]:
                    max_idx = j
            
            # Swap
            box_data[i], box_data[max_idx] = box_data[max_idx], box_data[i]
            
            # Decay overlapping scores
            for j in range(i + 1, len(box_data)):
                iou = self._calculate_iou(
                    box_data[i]["box"], box_data[j]["box"]
                )
                
                if iou > 0:
                    # Gaussian decay
                    weight = np.exp(-(iou * iou) / self.sigma)
                    box_data[j]["score"] *= weight
        
        # Filter by score threshold and create new boxes
        result_boxes = []
        for bd in box_data:
            if bd["score"] >= self.score_threshold:
                old_box = bd["box"]
                new_box = BoundingBox(
                    x1=old_box.x1, y1=old_box.y1,
                    x2=old_box.x2, y2=old_box.y2,
                    confidence=bd["score"],  # Updated score
                    label=old_box.label
                )
                result_boxes.append(new_box)
        
        return result_boxes
    
    def _calculate_iou(self, box1: BoundingBox, box2: BoundingBox) -> float:
        """Calculate IoU between boxes."""
        x1 = max(box1.x1, box2.x1)
        y1 = max(box1.y1, box2.y1)
        x2 = min(box1.x2, box2.x2)
        y2 = min(box1.y2, box2.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = box1.area + box2.area - intersection
        
        return intersection / union if union > 0 else 0.0


class ClassAwareNMSProcessor(PostProcessor):
    """
    Class-Aware NMS.
    
    Applies NMS separately for each class/label.
    Prevents cross-class suppression.
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.5,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="class_aware_nms", config=config)
        self.iou_threshold = iou_threshold
        self._nms = NMSProcessor(iou_threshold=iou_threshold)
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Apply class-aware NMS."""
        
        # Group by label
        boxes_by_label: Dict[str, List[BoundingBox]] = {}
        for box in result.boxes:
            label = box.label or "unknown"
            if label not in boxes_by_label:
                boxes_by_label[label] = []
            boxes_by_label[label].append(box)
        
        masks_by_label: Dict[str, List[DetectionMask]] = {}
        for mask in result.masks:
            label = mask.label or "unknown"
            if label not in masks_by_label:
                masks_by_label[label] = []
            masks_by_label[label].append(mask)
        
        # Apply NMS per class
        nms_boxes = []
        for label, boxes in boxes_by_label.items():
            nms_boxes.extend(self._nms._nms_boxes(boxes))
        
        nms_masks = []
        for label, masks in masks_by_label.items():
            nms_masks.extend(self._nms._nms_masks(masks))
        
        return DetectionResult(
            masks=nms_masks,
            boxes=nms_boxes,
            strategy_name=result.strategy_name,
            prompts_used=result.prompts_used,
            inference_time_ms=result.inference_time_ms,
            timestamp=result.timestamp,
            image_width=result.image_width,
            image_height=result.image_height,
            image_path=result.image_path,
            crs=result.crs,
            transform=result.transform,
            metadata={
                **result.metadata,
                "class_aware_nms": {
                    "iou_threshold": self.iou_threshold,
                    "classes": list(boxes_by_label.keys())
                }
            }
        )
