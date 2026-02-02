# -*- coding: utf-8 -*-
"""
Base Strategy Implementation

Provides shared functionality for all detection strategies.
"""

import time
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np

from ..base import DetectionStrategy, DetectionResult, BoundingBox, DetectionMask
from ..config import get_default_config, get_threshold_for_object
from ..preprocessing import (
    PreprocessingPipeline,
    PreprocessingConfig,
    ObstaclePreprocessor,
)

logger = logging.getLogger(__name__)


class BaseStrategy(DetectionStrategy):
    """
    Base implementation with shared functionality for all strategies.
    
    Provides:
    - Timing measurement
    - Image loading/preprocessing
    - Result standardization
    - Error handling
    """
    
    def __init__(
        self,
        name: str,
        config: Optional[Dict[str, Any]] = None,
        preprocessing_config: Optional[PreprocessingConfig] = None,
        preprocessor: Optional[PreprocessingPipeline] = None
    ):
        super().__init__(name=name, config=config)
        self.default_config = get_default_config()
        
        # Initialize preprocessing
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.preprocessor = preprocessor
        
        # Create default preprocessor if config is enabled
        if self.preprocessing_config.enabled and self.preprocessor is None:
            self._init_default_preprocessor()
    
    def detect(
        self,
        image: Union[str, np.ndarray],
        prompts: List[str],
        **kwargs
    ) -> DetectionResult:
        """
        Run detection with timing and error handling.
        
        Args:
            image: Path to image or numpy array
            prompts: Text prompts for detection
            **kwargs: Additional parameters
            
        Returns:
            DetectionResult with detections
        """
        start_time = time.time()
        
        try:
            # Ensure model is loaded
            self.ensure_loaded()
            
            # Load/preprocess image
            image_array, image_path, image_shape = self._prepare_image(image)
            
            # Get thresholds for prompts
            thresholds = self._get_thresholds(prompts, kwargs)
            
            # Run strategy-specific detection
            result = self._detect_impl(image_array, prompts, thresholds, **kwargs)
            
            # Set metadata
            result.strategy_name = self.name
            result.prompts_used = prompts
            result.image_path = image_path
            result.image_height, result.image_width = image_shape[:2]
            result.inference_time_ms = (time.time() - start_time) * 1000
            
            logger.info(
                f"[{self.name}] Detection complete: {result.num_detections} objects "
                f"in {result.inference_time_ms:.1f}ms"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"[{self.name}] Detection failed: {e}")
            raise
    
    def _detect_impl(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> DetectionResult:
        """
        Strategy-specific detection implementation.
        
        Override this method in subclasses.
        """
        raise NotImplementedError("Subclasses must implement _detect_impl")
    
    def _init_default_preprocessor(self) -> None:
        """Initialize default obstacle preprocessor based on config."""
        self.preprocessor = PreprocessingPipeline(name="default_preprocessing")
        
        # Add ObstaclePreprocessor which combines multiple techniques
        self.preprocessor.add(
            ObstaclePreprocessor(
                enable_denoising=True,
                enable_shadow_removal=self.preprocessing_config.enable_shadow_removal,
                enable_contrast_enhancement=self.preprocessing_config.enable_clahe,
                enable_edge_enhancement=self.preprocessing_config.enable_edge_enhancement,
                denoise_strength=10.0,
                shadow_removal_strength=0.3,
                contrast_clip_limit=self.preprocessing_config.clahe_clip_limit,
                edge_strength=self.preprocessing_config.edge_strength,
            )
        )
        
        logger.info(f"[{self.name}] Initialized default preprocessing pipeline")
    
    def _prepare_image(
        self,
        image: Union[str, np.ndarray],
        apply_preprocessing: bool = True
    ) -> tuple[np.ndarray, Optional[str], tuple]:
        """
        Prepare image for detection.
        
        Args:
            image: Path or array
            apply_preprocessing: Whether to apply preprocessing pipeline
            
        Returns:
            (image_array, image_path, shape)
        """
        import cv2
        
        image_path = None
        
        if isinstance(image, str):
            image_path = str(image)
            
            # Check if GeoTIFF
            if image_path.lower().endswith(('.tif', '.tiff')):
                image_array = self._load_geotiff(image_path)
            else:
                image_array = cv2.imread(image_path)
                if image_array is not None:
                    image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
            
            if image_array is None:
                raise ValueError(f"Could not load image: {image_path}")
                
        elif isinstance(image, np.ndarray):
            image_array = image
        else:
            raise TypeError(f"Image must be str or ndarray, got {type(image)}")
        
        # Apply preprocessing if enabled
        if apply_preprocessing and self.preprocessing_config.enabled and self.preprocessor:
            preprocess_start = time.time()
            image_array = self.preprocessor.process(image_array)
            preprocess_time = (time.time() - preprocess_start) * 1000
            logger.debug(f"[{self.name}] Preprocessing took {preprocess_time:.1f}ms")
        
        return image_array, image_path, image_array.shape
    
    def _load_geotiff(self, path: str) -> np.ndarray:
        """Load GeoTIFF image."""
        try:
            import rasterio
            
            with rasterio.open(path) as src:
                # Read as RGB (first 3 bands)
                if src.count >= 3:
                    image = np.dstack([src.read(i) for i in range(1, 4)])
                else:
                    image = src.read(1)
                    image = np.stack([image] * 3, axis=-1)
                
                return image
                
        except ImportError:
            logger.warning("rasterio not installed, falling back to cv2")
            import cv2
            return cv2.imread(path)
    
    def _get_thresholds(
        self,
        prompts: List[str],
        kwargs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get threshold configuration for prompts."""
        
        # Check for explicit threshold overrides
        confidence = kwargs.get("confidence_threshold")
        
        # Get threshold config for first prompt (primary object type)
        primary_prompt = prompts[0] if prompts else "default"
        threshold_config = get_threshold_for_object(primary_prompt, confidence)
        
        return {
            "confidence_threshold": threshold_config.confidence_threshold,
            "box_threshold": kwargs.get("box_threshold", threshold_config.box_threshold),
            "text_threshold": kwargs.get("text_threshold", threshold_config.text_threshold),
            "nms_threshold": kwargs.get("nms_threshold", threshold_config.nms_threshold),
            "min_area": kwargs.get("min_area", threshold_config.min_area_pixels),
            "max_area": kwargs.get("max_area", threshold_config.max_area_pixels),
        }
    
    def _create_mask(
        self,
        mask_array: np.ndarray,
        confidence: float,
        label: str
    ) -> DetectionMask:
        """Create DetectionMask from array."""
        return DetectionMask(
            mask=mask_array,
            confidence=confidence,
            label=label
        )
    
    def _create_box(
        self,
        coords: List[float],
        confidence: float,
        label: str
    ) -> BoundingBox:
        """Create BoundingBox from coordinates."""
        return BoundingBox.from_list(coords, confidence=confidence, label=label)
    
    def get_supported_prompts(self) -> List[str]:
        """Get recommended prompts for this strategy."""
        return ["tree", "building", "vegetation", "structure", "road", "water"]
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "confidence_threshold": 0.35,
            "box_threshold": 0.35,
            "text_threshold": 0.25,
            "nms_threshold": 0.5,
            "max_detections": 500,
        }
