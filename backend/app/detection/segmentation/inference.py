# -*- coding: utf-8 -*-
"""
Segmentation Model Inference

Runs inference using trained segmentation model.
Outputs in the REQUIRED format for downstream processing.

Model learns ONLY object appearance:
- Trees (crowns/canopy from aerial view)
- Buildings (rooftops from aerial view)
- Fences (if available)

Model does NOT output:
- Trunk positions (determined separately by spatial module)
- Pipeline proximity (determined by intersection calculation)
- Risk levels (determined by risk assessment module)

Author: Viren
Date: January 2026
"""

import time
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np

from .model_config import SegmentationModelConfig, SUPPORTED_CLASSES, ModelArchitecture
from .output_formatter import (
    DetectionOutput,
    DetectedObject,
    format_detection_output,
    mask_to_polygon,
)

logger = logging.getLogger(__name__)


class SegmentationInference:
    """
    Inference pipeline for segmentation model.
    
    This class handles:
    1. Loading the trained model
    2. Running inference on images
    3. Post-processing masks
    4. Formatting output in REQUIRED format
    
    Usage:
        inference = SegmentationInference(model_path="./models/best.pt")
        output = inference.predict("image.jpg")
        output.save_json("detections.json")
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[SegmentationModelConfig] = None,
    ):
        """
        Initialize inference pipeline.
        
        Args:
            model_path: Path to trained model weights
            config: Model configuration
        """
        self.model_path = model_path
        self.config = config or SegmentationModelConfig()
        self._model = None
        self._is_loaded = False
    
    def load_model(self) -> None:
        """Load the segmentation model."""
        if self._is_loaded:
            return
        
        logger.info(f"Loading segmentation model from: {self.model_path}")
        
        try:
            if self.config.architecture == ModelArchitecture.YOLOV8_SEG:
                self._load_yolo_model()
            elif self.config.architecture == ModelArchitecture.SAM:
                self._load_sam_model()
            else:
                raise ValueError(f"Unsupported architecture: {self.config.architecture}")
            
            self._is_loaded = True
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _load_yolo_model(self) -> None:
        """Load YOLOv8 segmentation model."""
        try:
            from ultralytics import YOLO
            
            if self.model_path:
                self._model = YOLO(self.model_path)
            else:
                # Use pretrained model for initial testing
                model_name = self.config.get_yolo_model_path()
                self._model = YOLO(model_name)
                logger.warning(f"No model_path provided, using pretrained: {model_name}")
                
        except ImportError:
            logger.error("ultralytics not installed. Install with: pip install ultralytics")
            raise
    
    def _load_sam_model(self) -> None:
        """Load SAM model (placeholder for future implementation)."""
        raise NotImplementedError("SAM model support coming soon")
    
    def predict(
        self,
        image: Union[str, np.ndarray, Path],
        image_id: Optional[str] = None,
    ) -> DetectionOutput:
        """
        Run prediction on a single image.
        
        Args:
            image: Image path or numpy array
            image_id: Optional identifier for the image
            
        Returns:
            DetectionOutput in REQUIRED format
        """
        # Ensure model is loaded
        if not self._is_loaded:
            self.load_model()
        
        start_time = time.time()
        
        # Generate image_id if not provided
        if image_id is None:
            if isinstance(image, (str, Path)):
                image_id = Path(image).stem
            else:
                image_id = f"img_{int(time.time())}"
        
        # Run inference based on architecture
        if self.config.architecture == ModelArchitecture.YOLOV8_SEG:
            output = self._predict_yolo(image, image_id, start_time)
        else:
            raise ValueError(f"Unsupported architecture: {self.config.architecture}")
        
        return output
    
    def _predict_yolo(
        self,
        image: Union[str, np.ndarray, Path],
        image_id: str,
        start_time: float,
    ) -> DetectionOutput:
        """Run YOLOv8 segmentation inference."""
        
        # Run YOLO inference
        results = self._model(
            image,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            max_det=self.config.max_detections,
            imgsz=self.config.image_size,
            verbose=False,
        )
        
        # Process results
        masks = []
        labels = []
        confidences = []
        
        for result in results:
            # Get image shape
            img_shape = result.orig_shape
            
            # Get class names
            names = result.names if hasattr(result, 'names') else {}
            
            # Process segmentation masks
            if hasattr(result, 'masks') and result.masks is not None:
                for i, mask in enumerate(result.masks.data):
                    mask_array = mask.cpu().numpy()
                    
                    # Resize mask to original image size if needed
                    if mask_array.shape != img_shape[:2]:
                        import cv2
                        mask_array = cv2.resize(
                            mask_array.astype(np.uint8),
                            (img_shape[1], img_shape[0]),
                            interpolation=cv2.INTER_NEAREST
                        )
                    
                    # Get class info
                    if result.boxes is not None and i < len(result.boxes):
                        class_id = int(result.boxes[i].cls[0])
                        conf = float(result.boxes[i].conf[0])
                        label = names.get(class_id, f"class_{class_id}")
                        
                        # Map to supported classes
                        label = self._map_to_supported_class(label)
                        
                        if label and conf >= self.config.confidence_threshold:
                            masks.append(mask_array)
                            labels.append(label)
                            confidences.append(conf)
        
        # Calculate inference time
        inference_time_ms = (time.time() - start_time) * 1000
        
        # Format output in REQUIRED format
        output = format_detection_output(
            masks=masks,
            labels=labels,
            confidences=confidences,
            image_id=image_id,
            image_shape=img_shape if 'img_shape' in locals() else None,
            simplify_tolerance=self.config.mask_simplify_tolerance,
            min_area=self.config.min_mask_area,
            model_name=self.config.get_model_name(),
            inference_time_ms=inference_time_ms,
        )
        
        logger.info(
            f"Detection complete: {len(output.objects)} objects in {inference_time_ms:.1f}ms"
        )
        
        return output
    
    def _map_to_supported_class(self, label: str) -> Optional[str]:
        """
        Map model class label to supported classes.
        
        This handles mapping from COCO classes or custom classes
        to our target classes (tree, building, fence).
        """
        label_lower = label.lower()
        
        # Direct match
        if label_lower in SUPPORTED_CLASSES:
            return label_lower
        
        # Common mappings
        mappings = {
            # Tree-related
            "plant": "tree",
            "potted plant": "tree",
            "tree trunk": None,  # Explicitly exclude trunks
            
            # Building-related
            "house": "building",
            "structure": "building",
            "roof": "building",
            
            # Fence-related
            "wall": "fence",
            "barrier": "fence",
        }
        
        return mappings.get(label_lower)
    
    def predict_batch(
        self,
        images: List[Union[str, np.ndarray, Path]],
        image_ids: Optional[List[str]] = None,
    ) -> List[DetectionOutput]:
        """
        Run prediction on multiple images.
        
        Args:
            images: List of image paths or arrays
            image_ids: Optional list of identifiers
            
        Returns:
            List of DetectionOutput objects
        """
        if image_ids is None:
            image_ids = [None] * len(images)
        
        outputs = []
        for image, image_id in zip(images, image_ids):
            output = self.predict(image, image_id)
            outputs.append(output)
        
        return outputs
    
    def unload_model(self) -> None:
        """Unload model to free memory."""
        self._model = None
        self._is_loaded = False
        logger.info("Model unloaded")
    
    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._is_loaded


# ============================================================================
# Convenience Functions
# ============================================================================

def run_inference(
    image_path: str,
    model_path: str,
    output_path: Optional[str] = None,
    config: Optional[SegmentationModelConfig] = None,
) -> DetectionOutput:
    """
    Convenience function to run inference on a single image.
    
    Args:
        image_path: Path to input image
        model_path: Path to trained model
        output_path: Optional path to save JSON output
        config: Optional model configuration
        
    Returns:
        DetectionOutput in REQUIRED format
    
    Example:
        >>> output = run_inference(
        ...     image_path="aerial_image.jpg",
        ...     model_path="./models/segmentation_best.pt",
        ...     output_path="./detections/output.json"
        ... )
    """
    inference = SegmentationInference(model_path=model_path, config=config)
    output = inference.predict(image_path)
    
    if output_path:
        output.save_json(output_path)
        logger.info(f"Output saved to: {output_path}")
    
    return output


def run_batch_inference(
    image_dir: str,
    model_path: str,
    output_dir: str,
    config: Optional[SegmentationModelConfig] = None,
    extensions: List[str] = [".jpg", ".jpeg", ".png", ".tif", ".tiff"],
) -> List[DetectionOutput]:
    """
    Run inference on all images in a directory.
    
    Args:
        image_dir: Directory containing images
        model_path: Path to trained model
        output_dir: Directory to save JSON outputs
        config: Optional model configuration
        extensions: Image file extensions to process
        
    Returns:
        List of DetectionOutput objects
    """
    from pathlib import Path
    
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all images
    images = []
    for ext in extensions:
        images.extend(image_dir.glob(f"*{ext}"))
        images.extend(image_dir.glob(f"*{ext.upper()}"))
    
    if not images:
        logger.warning(f"No images found in {image_dir}")
        return []
    
    logger.info(f"Processing {len(images)} images...")
    
    inference = SegmentationInference(model_path=model_path, config=config)
    outputs = []
    
    for image_path in images:
        output = inference.predict(str(image_path))
        
        # Save JSON output
        output_path = output_dir / f"{image_path.stem}_detections.json"
        output.save_json(output_path)
        
        outputs.append(output)
    
    logger.info(f"Processed {len(outputs)} images. Outputs saved to {output_dir}")
    
    return outputs
