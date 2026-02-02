# -*- coding: utf-8 -*-
"""
LangSAM Detection Strategy (Legacy Support)

Wrapper for LangSAM (GroundingDINO + SAM) providing backward compatibility
with the original detection pipeline.
"""

import logging
from typing import List, Dict, Any, Optional, Union
import numpy as np

from .base_strategy import BaseStrategy
from ..base import DetectionResult, DetectionMask, BoundingBox
from ..config import LangSAMConfig, get_model_config

logger = logging.getLogger(__name__)


class LangSAMStrategy(BaseStrategy):
    """
    LangSAM-based detection strategy (legacy).
    
    Provides backward compatibility with original pipeline while
    supporting enhanced thresholds and post-processing.
    
    Note: For new development, prefer SAMGeoStrategy which provides
    native geospatial support with the same underlying models.
    
    Usage:
        strategy = LangSAMStrategy()
        result = strategy.detect("image.jpg", prompts=["tree", "building"])
    """
    
    def __init__(
        self,
        config: Optional[LangSAMConfig] = None,
        **kwargs
    ):
        super().__init__(name="langsam", config=kwargs)
        self.langsam_config = config or get_model_config("langsam")
        self._model = None
    
    def load_model(self) -> None:
        """Load LangSAM model."""
        logger.info("Loading LangSAM model...")
        
        try:
            from lang_sam import LangSAM
            
            self._model = LangSAM()
            self._is_loaded = True
            
            logger.info("LangSAM loaded successfully")
            
        except ImportError as e:
            logger.error(f"LangSAM import failed: {e}")
            logger.error("Install with: pip install lang-sam")
            
            # Try fallback to samgeo's text_sam
            try:
                from samgeo.text_sam import LangSAM as SamGeoLangSAM
                
                self._model = SamGeoLangSAM()
                self._is_loaded = True
                logger.info("Loaded LangSAM via samgeo.text_sam")
                
            except ImportError:
                raise ImportError(
                    "Neither lang-sam nor samgeo is installed. "
                    "Install with: pip install lang-sam OR pip install segment-geospatial"
                )
        except Exception as e:
            logger.error(f"LangSAM loading failed: {e}")
            raise
    
    def unload_model(self) -> None:
        """Unload model to free memory."""
        self._model = None
        self._is_loaded = False
        logger.info("LangSAM model unloaded")
    
    def _detect_impl(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> DetectionResult:
        """
        Run LangSAM detection.
        
        Args:
            image: Image array (RGB)
            prompts: Text prompts for detection
            thresholds: Detection thresholds
            **kwargs: Additional parameters
            
        Returns:
            DetectionResult with masks and boxes
        """
        from PIL import Image
        
        # Convert to PIL Image if needed
        if isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image)
        else:
            pil_image = image
        
        masks = []
        boxes = []
        
        for prompt in prompts:
            logger.debug(f"Detecting: {prompt}")
            
            try:
                # Run LangSAM prediction
                # Use enhanced thresholds instead of old fixed 0.24
                result_masks, result_boxes, phrases, logits = self._model.predict(
                    pil_image,
                    prompt,
                    box_threshold=thresholds["box_threshold"],
                    text_threshold=thresholds["text_threshold"],
                )
                
                # Process results
                if result_masks is not None and len(result_masks) > 0:
                    for i, mask in enumerate(result_masks):
                        # Get confidence from logits
                        confidence = float(logits[i]) if i < len(logits) else 0.5
                        
                        if confidence >= thresholds["confidence_threshold"]:
                            # Convert mask to numpy
                            if hasattr(mask, 'numpy'):
                                mask_array = mask.numpy().astype(np.uint8)
                            else:
                                mask_array = np.array(mask).astype(np.uint8)
                            
                            # Handle 3D masks (squeeze if needed)
                            if mask_array.ndim == 3:
                                mask_array = mask_array.squeeze()
                            
                            masks.append(DetectionMask(
                                mask=mask_array,
                                confidence=confidence,
                                label=prompt
                            ))
                
                # Process boxes
                if result_boxes is not None and len(result_boxes) > 0:
                    for i, box in enumerate(result_boxes):
                        confidence = float(logits[i]) if i < len(logits) else 0.5
                        
                        if confidence >= thresholds["confidence_threshold"]:
                            # Convert box tensor to list
                            if hasattr(box, 'tolist'):
                                box_coords = box.tolist()
                            else:
                                box_coords = list(box)
                            
                            boxes.append(BoundingBox(
                                x1=float(box_coords[0]),
                                y1=float(box_coords[1]),
                                x2=float(box_coords[2]),
                                y2=float(box_coords[3]),
                                confidence=confidence,
                                label=prompt
                            ))
                            
            except Exception as e:
                logger.error(f"LangSAM detection failed for '{prompt}': {e}")
                continue
        
        return DetectionResult(
            masks=masks,
            boxes=boxes,
            metadata={
                "model": "langsam",
                "box_threshold": thresholds["box_threshold"],
                "text_threshold": thresholds["text_threshold"],
            }
        )
    
    def detect_with_image_path(
        self,
        image_path: str,
        prompts: List[str],
        **kwargs
    ) -> DetectionResult:
        """
        Detect using image path (loads image internally).
        
        Convenience method for file-based detection.
        """
        from PIL import Image
        
        self.ensure_loaded()
        
        image = Image.open(image_path)
        image_array = np.array(image)
        
        thresholds = self._get_thresholds(prompts, kwargs)
        result = self._detect_impl(image_array, prompts, thresholds, **kwargs)
        
        result.strategy_name = self.name
        result.prompts_used = prompts
        result.image_path = image_path
        result.image_height, result.image_width = image_array.shape[:2]
        
        return result
    
    def get_supported_prompts(self) -> List[str]:
        """Get recommended prompts for LangSAM."""
        return [
            "tree", "trees", "tree canopy",
            "building", "buildings", "house",
            "vegetation", "green vegetation",
            "structure", "infrastructure",
            "road", "path", "street",
            "water", "river", "pond"
        ]
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration (enhanced from old 0.24 thresholds)."""
        return {
            "confidence_threshold": 0.35,  # Raised from 0.24
            "box_threshold": 0.35,         # Raised from 0.24
            "text_threshold": 0.25,        # Raised from 0.24
            "nms_threshold": 0.5,
            "max_detections": 500,
        }
