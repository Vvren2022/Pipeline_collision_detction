# -*- coding: utf-8 -*-
"""
YOLOv8 Detection Strategy

Fast object detection using Ultralytics YOLOv8.
Provides:
- Fast inference for known object classes
- Segmentation support (YOLOv8-seg)
- Pre-trained on COCO + easy fine-tuning
"""

import logging
from typing import List, Dict, Any, Optional, Union
import numpy as np

from .base_strategy import BaseStrategy
from ..base import DetectionResult, DetectionMask, BoundingBox
from ..config import YOLOConfig, get_model_config

logger = logging.getLogger(__name__)


# COCO class mapping for trees/buildings (approximate)
COCO_CLASS_MAPPING = {
    "tree": [None],  # Not in COCO - needs custom model or use potted plant (58)
    "building": [None],  # Not directly in COCO
    "person": [0],
    "car": [2],
    "truck": [7],
    "bus": [5],
    "boat": [8],
    "bench": [13],
    "plant": [58],  # potted plant
    "umbrella": [25],
}


class YOLOStrategy(BaseStrategy):
    """
    YOLOv8-based detection strategy.
    
    Best for:
    - Fast initial scans
    - Known object classes with COCO pre-training
    - Custom fine-tuned models for tree/building detection
    
    Note: For aerial tree/building detection, a fine-tuned model
    is recommended as COCO doesn't have these classes.
    
    Usage:
        strategy = YOLOStrategy()
        result = strategy.detect("image.jpg", prompts=["tree", "building"])
    """
    
    def __init__(
        self,
        config: Optional[YOLOConfig] = None,
        custom_model_path: Optional[str] = None,
        **kwargs
    ):
        super().__init__(name="yolo", config=kwargs)
        self.yolo_config = config or get_model_config("yolo")
        self.custom_model_path = custom_model_path
        self._model = None
    
    def load_model(self) -> None:
        """Load YOLOv8 model."""
        logger.info("Loading YOLOv8 model...")
        
        try:
            from ultralytics import YOLO
            
            # Use custom model if provided
            if self.custom_model_path:
                model_path = self.custom_model_path
                logger.info(f"Loading custom model: {model_path}")
            else:
                model_path = self.yolo_config.model_size.value
                logger.info(f"Loading pre-trained model: {model_path}")
            
            self._model = YOLO(model_path)
            self._is_loaded = True
            
            logger.info(f"YOLOv8 loaded: {model_path}")
            
        except ImportError as e:
            logger.error(f"Ultralytics import failed: {e}")
            logger.error("Install with: pip install ultralytics")
            raise
        except Exception as e:
            logger.error(f"YOLO loading failed: {e}")
            raise
    
    def unload_model(self) -> None:
        """Unload model to free memory."""
        self._model = None
        self._is_loaded = False
        logger.info("YOLOv8 model unloaded")
    
    def _detect_impl(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> DetectionResult:
        """
        Run YOLOv8 detection.
        
        Args:
            image: Image array (RGB)
            prompts: Object types to detect (mapped to COCO classes)
            thresholds: Detection thresholds
            **kwargs: Additional YOLO parameters
            
        Returns:
            DetectionResult with detections
        """
        # Map prompts to COCO class IDs
        class_filter = self._map_prompts_to_classes(prompts)
        
        # Run YOLO inference
        results = self._model(
            image,
            conf=thresholds["confidence_threshold"],
            iou=thresholds["nms_threshold"],
            classes=class_filter if class_filter else None,
            imgsz=self.yolo_config.imgsz,
            half=self.yolo_config.half_precision,
            max_det=self.yolo_config.max_detections,
            verbose=False,
        )
        
        return self._process_results(results, prompts, thresholds)
    
    def _map_prompts_to_classes(self, prompts: List[str]) -> Optional[List[int]]:
        """
        Map text prompts to COCO class IDs.
        
        Returns None if using custom model (detect all classes).
        """
        if self.custom_model_path:
            # Custom models have their own class definitions
            return None
        
        class_ids = []
        for prompt in prompts:
            prompt_lower = prompt.lower()
            if prompt_lower in COCO_CLASS_MAPPING:
                ids = COCO_CLASS_MAPPING[prompt_lower]
                if ids and ids[0] is not None:
                    class_ids.extend(ids)
        
        # If no valid COCO classes, return None (detect all)
        return class_ids if class_ids else None
    
    def _process_results(
        self,
        results: Any,
        prompts: List[str],
        thresholds: Dict[str, Any]
    ) -> DetectionResult:
        """Process YOLO results into DetectionResult."""
        masks = []
        boxes = []
        
        for result in results:
            # Get class names
            names = result.names if hasattr(result, 'names') else {}
            
            # Process boxes
            if result.boxes is not None:
                for i, box in enumerate(result.boxes):
                    # Get box coordinates
                    xyxy = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    
                    # Get label
                    label = names.get(class_id, f"class_{class_id}")
                    
                    # Map back to prompt if using custom model
                    if self.custom_model_path:
                        label = self._map_class_to_prompt(label, prompts)
                    
                    # Filter by confidence
                    if confidence >= thresholds["confidence_threshold"]:
                        boxes.append(BoundingBox(
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3]),
                            confidence=confidence,
                            label=label
                        ))
            
            # Process segmentation masks (if available)
            if hasattr(result, 'masks') and result.masks is not None:
                for i, mask in enumerate(result.masks.data):
                    mask_array = mask.cpu().numpy().astype(np.uint8)
                    
                    # Get corresponding box info
                    if result.boxes is not None and i < len(result.boxes):
                        confidence = float(result.boxes.conf[i])
                        class_id = int(result.boxes.cls[i])
                        label = names.get(class_id, f"class_{class_id}")
                        
                        if self.custom_model_path:
                            label = self._map_class_to_prompt(label, prompts)
                    else:
                        confidence = 0.5
                        label = prompts[0] if prompts else "object"
                    
                    if confidence >= thresholds["confidence_threshold"]:
                        masks.append(DetectionMask(
                            mask=mask_array,
                            confidence=confidence,
                            label=label
                        ))
        
        return DetectionResult(
            masks=masks,
            boxes=boxes,
            metadata={
                "model": self.yolo_config.model_size.value,
                "custom_model": self.custom_model_path is not None,
            }
        )
    
    def _map_class_to_prompt(self, class_name: str, prompts: List[str]) -> str:
        """Map model class name back to user prompt."""
        class_lower = class_name.lower()
        
        for prompt in prompts:
            if prompt.lower() in class_lower or class_lower in prompt.lower():
                return prompt
        
        return class_name
    
    def detect_batch(
        self,
        images: List[Union[str, np.ndarray]],
        prompts: List[str],
        **kwargs
    ) -> List[DetectionResult]:
        """
        Run batch detection on multiple images.
        
        Args:
            images: List of image paths or arrays
            prompts: Text prompts for detection
            
        Returns:
            List of DetectionResult, one per image
        """
        self.ensure_loaded()
        
        thresholds = self._get_thresholds(prompts, kwargs)
        class_filter = self._map_prompts_to_classes(prompts)
        
        # Run batch inference
        results = self._model(
            images,
            conf=thresholds["confidence_threshold"],
            iou=thresholds["nms_threshold"],
            classes=class_filter,
            imgsz=self.yolo_config.imgsz,
            half=self.yolo_config.half_precision,
            max_det=self.yolo_config.max_detections,
            verbose=False,
        )
        
        # Process each result
        detection_results = []
        for result in results:
            det_result = self._process_results([result], prompts, thresholds)
            det_result.strategy_name = self.name
            det_result.prompts_used = prompts
            detection_results.append(det_result)
        
        return detection_results
    
    def get_supported_prompts(self) -> List[str]:
        """Get supported prompts based on model."""
        if self.custom_model_path:
            # Custom model - prompts depend on training
            return ["tree", "building", "vegetation", "structure"]
        
        # COCO classes (subset relevant to geospatial)
        return ["person", "car", "truck", "bus", "boat", "bench", "plant"]
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded model."""
        if not self._is_loaded:
            return {"loaded": False}
        
        info = {
            "loaded": True,
            "model_size": self.yolo_config.model_size.value,
            "custom_model": self.custom_model_path,
        }
        
        if self._model and hasattr(self._model, 'names'):
            info["classes"] = list(self._model.names.values())
            info["num_classes"] = len(self._model.names)
        
        return info
