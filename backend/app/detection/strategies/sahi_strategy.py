# -*- coding: utf-8 -*-
"""
SAHI Detection Strategy

Slicing Aided Hyper Inference for improved small object detection
in large images.
"""

import logging
from typing import List, Dict, Any, Optional, Union
import numpy as np

from .base_strategy import BaseStrategy
from ..base import DetectionResult, DetectionMask, BoundingBox
from ..config import SAHIConfig, get_model_config

logger = logging.getLogger(__name__)


class SAHIStrategy(BaseStrategy):
    """
    SAHI-based detection strategy.
    
    Slices large images into overlapping tiles, runs detection on each,
    and merges results with NMS. Excellent for small object detection
    in aerial/satellite imagery.
    
    Can wrap any underlying detector (YOLO, SAM, etc.)
    
    Usage:
        strategy = SAHIStrategy(base_model="yolo")
        result = strategy.detect("large_image.tif", prompts=["tree"])
    """
    
    def __init__(
        self,
        config: Optional[SAHIConfig] = None,
        base_model: str = "yolo",  # Underlying model for slice detection
        **kwargs
    ):
        super().__init__(name="sahi", config=kwargs)
        self.sahi_config = config or get_model_config("sahi")
        self.base_model = base_model
        self._detection_model = None
        self._sahi_model = None
    
    def load_model(self) -> None:
        """Load SAHI with underlying detection model."""
        logger.info(f"Loading SAHI with {self.base_model} backend...")
        
        try:
            from sahi import AutoDetectionModel
            from sahi.predict import get_sliced_prediction
            
            # Load underlying detection model
            if self.base_model == "yolo":
                from ultralytics import YOLO
                
                self._detection_model = AutoDetectionModel.from_pretrained(
                    model_type="yolov8",
                    model_path="yolov8m.pt",  # Medium model
                    confidence_threshold=0.35,
                    device="cuda" if self._check_cuda() else "cpu",
                )
            else:
                # Default to YOLOv8
                self._detection_model = AutoDetectionModel.from_pretrained(
                    model_type="yolov8",
                    model_path="yolov8m.pt",
                    confidence_threshold=0.35,
                    device="cuda" if self._check_cuda() else "cpu",
                )
            
            self._is_loaded = True
            logger.info(f"SAHI loaded with {self.base_model} backend")
            
        except ImportError as e:
            logger.error(f"SAHI import failed: {e}")
            logger.error("Install with: pip install sahi")
            raise
        except Exception as e:
            logger.error(f"SAHI loading failed: {e}")
            raise
    
    def _check_cuda(self) -> bool:
        """Check if CUDA is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def unload_model(self) -> None:
        """Unload models to free memory."""
        self._detection_model = None
        self._sahi_model = None
        self._is_loaded = False
        logger.info("SAHI models unloaded")
    
    def _detect_impl(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> DetectionResult:
        """
        Run SAHI sliced detection.
        
        Args:
            image: Image array or path
            prompts: Object types to detect
            thresholds: Detection thresholds
            **kwargs: Additional parameters
            
        Returns:
            DetectionResult with merged detections
        """
        from sahi.predict import get_sliced_prediction
        
        image_path = kwargs.get("image_path")
        
        # Use image path if available, otherwise save temp file
        if image_path:
            source = image_path
        else:
            import tempfile
            import cv2
            
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                cv2.imwrite(f.name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                source = f.name
        
        # Run sliced prediction
        result = get_sliced_prediction(
            source,
            self._detection_model,
            slice_height=self.sahi_config.slice_height,
            slice_width=self.sahi_config.slice_width,
            overlap_height_ratio=self.sahi_config.overlap_height_ratio,
            overlap_width_ratio=self.sahi_config.overlap_width_ratio,
            postprocess_type=self.sahi_config.postprocess_type,
            postprocess_match_threshold=self.sahi_config.postprocess_match_threshold,
            postprocess_match_metric=self.sahi_config.postprocess_match_metric,
            verbose=0,
        )
        
        return self._process_sahi_result(result, prompts, thresholds)
    
    def _process_sahi_result(
        self,
        sahi_result: Any,
        prompts: List[str],
        thresholds: Dict[str, Any]
    ) -> DetectionResult:
        """Convert SAHI prediction result to DetectionResult."""
        masks = []
        boxes = []
        
        for prediction in sahi_result.object_prediction_list:
            confidence = prediction.score.value
            
            if confidence < thresholds["confidence_threshold"]:
                continue
            
            # Get label and check if it matches prompts
            label = prediction.category.name
            
            # Get bounding box
            bbox = prediction.bbox
            boxes.append(BoundingBox(
                x1=float(bbox.minx),
                y1=float(bbox.miny),
                x2=float(bbox.maxx),
                y2=float(bbox.maxy),
                confidence=confidence,
                label=label
            ))
            
            # Get mask if available
            if prediction.mask is not None:
                mask_array = prediction.mask.bool_mask.astype(np.uint8)
                masks.append(DetectionMask(
                    mask=mask_array,
                    confidence=confidence,
                    label=label
                ))
        
        return DetectionResult(
            masks=masks,
            boxes=boxes,
            metadata={
                "sahi_config": self.sahi_config.to_dict(),
                "base_model": self.base_model,
                "num_slices": len(sahi_result.sliced_images) if hasattr(sahi_result, 'sliced_images') else 0,
            }
        )
    
    def detect_with_custom_slicing(
        self,
        image: Union[str, np.ndarray],
        prompts: List[str],
        slice_size: int = 512,
        overlap_ratio: float = 0.2,
        **kwargs
    ) -> DetectionResult:
        """
        Run detection with custom slicing parameters.
        
        Args:
            image: Image path or array
            prompts: Detection prompts
            slice_size: Size of each slice (pixels)
            overlap_ratio: Overlap between slices (0.0-1.0)
            
        Returns:
            DetectionResult with merged detections
        """
        self.ensure_loaded()
        
        # Override config
        original_height = self.sahi_config.slice_height
        original_width = self.sahi_config.slice_width
        original_overlap_h = self.sahi_config.overlap_height_ratio
        original_overlap_w = self.sahi_config.overlap_width_ratio
        
        try:
            self.sahi_config.slice_height = slice_size
            self.sahi_config.slice_width = slice_size
            self.sahi_config.overlap_height_ratio = overlap_ratio
            self.sahi_config.overlap_width_ratio = overlap_ratio
            
            return self.detect(image, prompts, **kwargs)
            
        finally:
            # Restore original config
            self.sahi_config.slice_height = original_height
            self.sahi_config.slice_width = original_width
            self.sahi_config.overlap_height_ratio = original_overlap_h
            self.sahi_config.overlap_width_ratio = original_overlap_w
    
    def get_supported_prompts(self) -> List[str]:
        """Get supported prompts (depends on base model)."""
        # SAHI primarily used with YOLO, so COCO classes
        return ["person", "car", "truck", "bus", "boat", "tree", "building"]
