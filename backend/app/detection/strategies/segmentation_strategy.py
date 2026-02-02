# -*- coding: utf-8 -*-
"""
Segmentation Strategy for Detection Engine

Integrates the segmentation model into the existing strategy pattern.
This allows the segmentation model to be used alongside other detection strategies.

Author: Viren
Date: January 2026
"""

import logging
import time
from typing import List, Dict, Any, Optional, Union
import numpy as np

from ..base import DetectionStrategy, DetectionResult, DetectionMask, BoundingBox
from ..segmentation import (
    SegmentationModelConfig,
    SegmentationInference,
    format_detection_output,
)

logger = logging.getLogger(__name__)


class SegmentationStrategy(DetectionStrategy):
    """
    Segmentation-based detection strategy.
    
    Uses a fine-tuned segmentation model to detect:
    - Trees
    - Buildings
    - Fences (if available)
    
    Model outputs ONLY appearance-based detections.
    No trunk/foundation/pipeline proximity information.
    
    Usage:
        strategy = SegmentationStrategy(model_path="./models/best.pt")
        result = strategy.detect("image.jpg", prompts=["tree", "building"])
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[SegmentationModelConfig] = None,
        **kwargs
    ):
        """
        Initialize segmentation strategy.
        
        Args:
            model_path: Path to trained model weights
            config: Model configuration
            **kwargs: Additional configuration
        """
        super().__init__(name="segmentation", config=kwargs)
        self.model_path = model_path
        self.seg_config = config or SegmentationModelConfig()
        self._inference: Optional[SegmentationInference] = None
    
    def load_model(self) -> None:
        """Load the segmentation model."""
        logger.info("Loading segmentation model...")
        
        self._inference = SegmentationInference(
            model_path=self.model_path,
            config=self.seg_config,
        )
        self._inference.load_model()
        self._is_loaded = True
        
        logger.info("Segmentation model loaded successfully")
    
    def unload_model(self) -> None:
        """Unload model to free memory."""
        if self._inference:
            self._inference.unload_model()
        self._inference = None
        self._is_loaded = False
        logger.info("Segmentation model unloaded")
    
    def detect(
        self,
        image: Union[str, np.ndarray],
        prompts: List[str],
        **kwargs
    ) -> DetectionResult:
        """
        Run segmentation-based detection.
        
        Args:
            image: Image path or numpy array
            prompts: Object types to detect (e.g., ["tree", "building"])
            **kwargs: Additional parameters
            
        Returns:
            DetectionResult with masks and boxes
        """
        start_time = time.time()
        
        # Ensure model is loaded
        self.ensure_loaded()
        
        # Get image_id from kwargs or generate
        image_id = kwargs.get("image_id")
        if image_id is None:
            if isinstance(image, str):
                from pathlib import Path
                image_id = Path(image).stem
            else:
                image_id = f"img_{int(time.time())}"
        
        # Run inference
        output = self._inference.predict(image, image_id=image_id)
        
        # Filter by requested prompts/types
        if prompts:
            output = output.filter_by_type(prompts)
        
        # Convert to DetectionResult format for compatibility with other modules
        result = self._convert_to_detection_result(output, image, start_time)
        
        logger.info(
            f"[{self.name}] Detection complete: {result.num_detections} objects "
            f"in {result.inference_time_ms:.1f}ms"
        )
        
        return result
    
    def _convert_to_detection_result(
        self,
        output,
        image: Union[str, np.ndarray],
        start_time: float,
    ) -> DetectionResult:
        """
        Convert DetectionOutput to DetectionResult for compatibility.
        
        This allows the segmentation model to work with the existing
        spatial/intersection modules.
        """
        import cv2
        
        # Load image if path
        if isinstance(image, str):
            img = cv2.imread(image)
            img_shape = img.shape
            image_path = image
        else:
            img_shape = image.shape
            image_path = None
        
        masks = []
        boxes = []
        
        for obj in output.objects:
            # Create mask from polygon
            mask_array = self._polygon_to_mask(
                obj.polygon_coords,
                (img_shape[0], img_shape[1])
            )
            
            masks.append(DetectionMask(
                mask=mask_array,
                confidence=obj.confidence,
                label=obj.object_type,
                area_pixels=obj.area_pixels or int(np.sum(mask_array > 0)),
            ))
            
            # Create bounding box
            if obj.bbox:
                x, y, w, h = obj.bbox
                boxes.append(BoundingBox(
                    x1=x,
                    y1=y,
                    x2=x + w,
                    y2=y + h,
                    confidence=obj.confidence,
                    label=obj.object_type,
                ))
        
        inference_time_ms = (time.time() - start_time) * 1000
        
        return DetectionResult(
            masks=masks,
            boxes=boxes,
            strategy_name=self.name,
            prompts_used=[obj.object_type for obj in output.objects],
            inference_time_ms=inference_time_ms,
            image_width=img_shape[1],
            image_height=img_shape[0],
            image_path=image_path,
            metadata={
                "model_name": self.seg_config.get_model_name(),
                "original_output": output.to_dict(),
            }
        )
    
    def _polygon_to_mask(
        self,
        polygon: List[List[float]],
        shape: tuple,
    ) -> np.ndarray:
        """Convert polygon coordinates to binary mask."""
        import cv2
        
        mask = np.zeros(shape[:2], dtype=np.uint8)
        
        if not polygon:
            return mask
        
        # Convert to numpy array
        pts = np.array(polygon, dtype=np.int32)
        
        # Fill polygon
        cv2.fillPoly(mask, [pts], 1)
        
        return mask
    
    def get_supported_prompts(self) -> List[str]:
        """Get supported object types."""
        return self.seg_config.classes
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "confidence_threshold": self.seg_config.confidence_threshold,
            "iou_threshold": self.seg_config.iou_threshold,
            "max_detections": self.seg_config.max_detections,
        }
    
    def get_formatted_output(
        self,
        image: Union[str, np.ndarray],
        prompts: List[str] = ["tree", "building"],
        image_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get detection output in the REQUIRED format.
        
        This is the format specified in the task requirements:
        {
          "image_id": "img_0123",
          "objects": [
            {
              "object_id": "tree_001",
              "type": "tree",
              "confidence": 0.88,
              "geometry": {
                "type": "Polygon",
                "coordinates": [...]
              }
            }
          ]
        }
        
        Args:
            image: Image path or array
            prompts: Object types to detect
            image_id: Optional image identifier
            
        Returns:
            Dict in required format
        """
        self.ensure_loaded()
        
        output = self._inference.predict(image, image_id=image_id)
        
        if prompts:
            output = output.filter_by_type(prompts)
        
        return output.to_dict()


# ============================================================================
# Registration with ModelRegistry
# ============================================================================

def register_segmentation_strategy(
    registry,
    model_path: Optional[str] = None,
    config: Optional[SegmentationModelConfig] = None,
) -> None:
    """
    Register segmentation strategy with the model registry.
    
    Args:
        registry: ModelRegistry instance
        model_path: Path to trained model
        config: Model configuration
    """
    strategy = SegmentationStrategy(model_path=model_path, config=config)
    registry.register("segmentation", strategy)
    logger.info("Segmentation strategy registered with registry")
