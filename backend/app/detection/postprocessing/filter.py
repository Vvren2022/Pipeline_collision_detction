# -*- coding: utf-8 -*-
"""
Filtering Post-Processors

Filter detections by confidence, area, aspect ratio, etc.
"""

from typing import Dict, Any, Optional, List
import logging

from .base import PostProcessor
from ..base import DetectionResult, DetectionMask, BoundingBox

logger = logging.getLogger(__name__)


class ConfidenceFilter(PostProcessor):
    """
    Filter detections by confidence threshold.
    
    Removes detections with confidence below threshold.
    Key improvement over old fixed 0.24 threshold.
    """
    
    def __init__(
        self,
        min_confidence: float = 0.35,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="confidence_filter", config=config)
        self.min_confidence = min_confidence
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Filter by confidence threshold."""
        
        filtered_masks = [
            m for m in result.masks
            if m.confidence >= self.min_confidence
        ]
        
        filtered_boxes = [
            b for b in result.boxes
            if b.confidence >= self.min_confidence
        ]
        
        return DetectionResult(
            masks=filtered_masks,
            boxes=filtered_boxes,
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
                "confidence_filter": {
                    "min_confidence": self.min_confidence,
                    "removed": result.num_detections - len(filtered_masks)
                }
            }
        )
    
    def set_threshold(self, threshold: float) -> None:
        """Update confidence threshold."""
        self.min_confidence = threshold


class AreaFilter(PostProcessor):
    """
    Filter detections by area (in pixels).
    
    Removes detections that are too small (noise) or too large (background).
    """
    
    def __init__(
        self,
        min_area: int = 100,
        max_area: int = 10000000,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="area_filter", config=config)
        self.min_area = min_area
        self.max_area = max_area
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Filter by area."""
        
        filtered_masks = []
        for mask in result.masks:
            area = mask.area_pixels
            if self.min_area <= area <= self.max_area:
                filtered_masks.append(mask)
        
        filtered_boxes = []
        for box in result.boxes:
            area = box.area
            if self.min_area <= area <= self.max_area:
                filtered_boxes.append(box)
        
        return DetectionResult(
            masks=filtered_masks,
            boxes=filtered_boxes,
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
                "area_filter": {
                    "min_area": self.min_area,
                    "max_area": self.max_area,
                    "removed": result.num_detections - len(filtered_masks)
                }
            }
        )


class AspectRatioFilter(PostProcessor):
    """
    Filter detections by aspect ratio.
    
    Removes detections with extreme aspect ratios (likely errors).
    """
    
    def __init__(
        self,
        min_ratio: float = 0.1,
        max_ratio: float = 10.0,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="aspect_ratio_filter", config=config)
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Filter by aspect ratio."""
        
        filtered_boxes = []
        for box in result.boxes:
            if box.height == 0:
                continue
            ratio = box.width / box.height
            if self.min_ratio <= ratio <= self.max_ratio:
                filtered_boxes.append(box)
        
        # Keep masks that correspond to kept boxes (by index)
        # If no box correspondence, keep all masks
        filtered_masks = result.masks  # Keep all masks for now
        
        return DetectionResult(
            masks=filtered_masks,
            boxes=filtered_boxes,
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
                "aspect_ratio_filter": {
                    "min_ratio": self.min_ratio,
                    "max_ratio": self.max_ratio
                }
            }
        )


class LabelFilter(PostProcessor):
    """
    Filter detections by label/class.
    
    Keep only detections matching specified labels.
    """
    
    def __init__(
        self,
        allowed_labels: List[str],
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="label_filter", config=config)
        self.allowed_labels = [l.lower() for l in allowed_labels]
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Filter by label."""
        
        filtered_masks = [
            m for m in result.masks
            if m.label.lower() in self.allowed_labels
        ]
        
        filtered_boxes = [
            b for b in result.boxes
            if b.label.lower() in self.allowed_labels
        ]
        
        return DetectionResult(
            masks=filtered_masks,
            boxes=filtered_boxes,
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
                "label_filter": {"allowed": self.allowed_labels}
            }
        )


class CompositeFilter(PostProcessor):
    """
    Combine multiple filters.
    
    Applies filters in sequence.
    """
    
    def __init__(
        self,
        filters: Optional[List[PostProcessor]] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="composite_filter", config=config)
        self.filters = filters or []
    
    def add_filter(self, filter_processor: PostProcessor) -> None:
        """Add a filter to the composite."""
        self.filters.append(filter_processor)
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Apply all filters in sequence."""
        current = result
        for f in self.filters:
            if f.enabled:
                current = f.process(current)
        return current
