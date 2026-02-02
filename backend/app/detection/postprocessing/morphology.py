# -*- coding: utf-8 -*-
"""
Morphological Operations Post-Processor

Apply morphological operations to clean up detection masks.
"""

from typing import Dict, Any, Optional, List
import numpy as np
import logging

from .base import PostProcessor
from ..base import DetectionResult, DetectionMask

logger = logging.getLogger(__name__)


class MorphologyProcessor(PostProcessor):
    """
    Apply morphological operations to detection masks.
    
    Operations:
    - Opening: Removes small noise (erosion then dilation)
    - Closing: Fills small holes (dilation then erosion)
    - Dilation: Expands mask boundaries
    - Erosion: Shrinks mask boundaries
    """
    
    def __init__(
        self,
        operations: Optional[List[str]] = None,
        kernel_size: int = 3,
        iterations: int = 1,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="morphology", config=config)
        self.operations = operations or ["close", "open"]
        self.kernel_size = kernel_size
        self.iterations = iterations
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Apply morphological operations to all masks."""
        import cv2
        
        processed_masks = []
        
        for mask in result.masks:
            processed = self._process_mask(mask.mask, cv2)
            
            processed_masks.append(DetectionMask(
                mask=processed,
                confidence=mask.confidence,
                label=mask.label,
                area_pixels=int(np.sum(processed > 0))
            ))
        
        return DetectionResult(
            masks=processed_masks,
            boxes=result.boxes,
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
                "morphology": {
                    "operations": self.operations,
                    "kernel_size": self.kernel_size,
                    "iterations": self.iterations
                }
            }
        )
    
    def _process_mask(self, mask: np.ndarray, cv2) -> np.ndarray:
        """Apply morphological operations to a single mask."""
        
        # Ensure uint8
        processed = (mask > 0).astype(np.uint8) * 255
        
        # Create kernel
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (self.kernel_size, self.kernel_size)
        )
        
        # Apply operations in order
        for op in self.operations:
            op_lower = op.lower()
            
            if op_lower == "open" or op_lower == "opening":
                processed = cv2.morphologyEx(
                    processed, cv2.MORPH_OPEN, kernel, 
                    iterations=self.iterations
                )
            
            elif op_lower == "close" or op_lower == "closing":
                processed = cv2.morphologyEx(
                    processed, cv2.MORPH_CLOSE, kernel,
                    iterations=self.iterations
                )
            
            elif op_lower == "dilate" or op_lower == "dilation":
                processed = cv2.dilate(
                    processed, kernel, 
                    iterations=self.iterations
                )
            
            elif op_lower == "erode" or op_lower == "erosion":
                processed = cv2.erode(
                    processed, kernel,
                    iterations=self.iterations
                )
            
            elif op_lower == "gradient":
                processed = cv2.morphologyEx(
                    processed, cv2.MORPH_GRADIENT, kernel
                )
        
        # Convert back to binary
        return (processed > 127).astype(np.uint8)


class HoleFillProcessor(PostProcessor):
    """
    Fill holes in detection masks.
    
    Uses flood fill from edges to identify and fill internal holes.
    """
    
    def __init__(
        self,
        min_hole_area: int = 10,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="hole_fill", config=config)
        self.min_hole_area = min_hole_area
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Fill holes in all masks."""
        import cv2
        
        filled_masks = []
        
        for mask in result.masks:
            filled = self._fill_holes(mask.mask, cv2)
            
            filled_masks.append(DetectionMask(
                mask=filled,
                confidence=mask.confidence,
                label=mask.label,
                area_pixels=int(np.sum(filled > 0))
            ))
        
        return DetectionResult(
            masks=filled_masks,
            boxes=result.boxes,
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
                "hole_fill": {"min_hole_area": self.min_hole_area}
            }
        )
    
    def _fill_holes(self, mask: np.ndarray, cv2) -> np.ndarray:
        """Fill holes in a single mask."""
        
        # Ensure uint8
        binary = (mask > 0).astype(np.uint8) * 255
        
        # Find contours
        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if hierarchy is None:
            return (binary > 127).astype(np.uint8)
        
        # Fill internal contours (holes)
        filled = binary.copy()
        for i, (contour, hier) in enumerate(zip(contours, hierarchy[0])):
            # hier = [next, prev, child, parent]
            # If has parent (hier[3] >= 0), it's a hole
            if hier[3] >= 0:
                area = cv2.contourArea(contour)
                if area >= self.min_hole_area:
                    cv2.drawContours(filled, [contour], -1, 255, -1)
        
        return (filled > 127).astype(np.uint8)


class NoiseRemovalProcessor(PostProcessor):
    """
    Remove small isolated regions (noise) from masks.
    
    Keeps only connected components above minimum area.
    """
    
    def __init__(
        self,
        min_component_area: int = 50,
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name="noise_removal", config=config)
        self.min_component_area = min_component_area
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Remove noise from all masks."""
        import cv2
        
        cleaned_masks = []
        
        for mask in result.masks:
            cleaned = self._remove_noise(mask.mask, cv2)
            
            # Only keep mask if it still has content
            if np.sum(cleaned > 0) > 0:
                cleaned_masks.append(DetectionMask(
                    mask=cleaned,
                    confidence=mask.confidence,
                    label=mask.label,
                    area_pixels=int(np.sum(cleaned > 0))
                ))
        
        return DetectionResult(
            masks=cleaned_masks,
            boxes=result.boxes,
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
                "noise_removal": {
                    "min_component_area": self.min_component_area,
                    "masks_removed": len(result.masks) - len(cleaned_masks)
                }
            }
        )
    
    def _remove_noise(self, mask: np.ndarray, cv2) -> np.ndarray:
        """Remove small connected components from mask."""
        
        binary = (mask > 0).astype(np.uint8)
        
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        
        # Create output mask keeping only large components
        cleaned = np.zeros_like(binary)
        
        for i in range(1, num_labels):  # Skip background (0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= self.min_component_area:
                cleaned[labels == i] = 1
        
        return cleaned
