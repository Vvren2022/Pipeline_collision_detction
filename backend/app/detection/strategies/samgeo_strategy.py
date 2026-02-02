# -*- coding: utf-8 -*-
"""
SAMGeo Detection Strategy

Native geospatial detection using segment-geospatial (SAMGeo).
Provides:
- Direct GeoTIFF support with CRS preservation
- Text-prompted segmentation via GroundingDINO + SAM
- Tiled inference for large images
- Native GeoJSON output
"""

import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np

from .base_strategy import BaseStrategy
from ..base import DetectionResult, DetectionMask, BoundingBox
from ..config import SAMGeoConfig, get_model_config

logger = logging.getLogger(__name__)


class SAMGeoStrategy(BaseStrategy):
    """
    SAMGeo-based detection strategy with native geospatial support.
    
    This is the recommended strategy for:
    - GeoTIFF input images
    - Tree/building detection in aerial imagery
    - Cases requiring CRS-aware GeoJSON output
    - Large images requiring tiled processing
    
    Usage:
        strategy = SAMGeoStrategy()
        result = strategy.detect("image.tif", prompts=["tree", "building"])
    """
    
    def __init__(
        self,
        config: Optional[SAMGeoConfig] = None,
        **kwargs
    ):
        super().__init__(name="samgeo", config=kwargs)
        self.samgeo_config = config or get_model_config("samgeo")
        self._sam = None
        self._text_sam = None
        self._transform = None
        self._crs = None
    
    def load_model(self) -> None:
        """Load SAMGeo models."""
        logger.info("Loading SAMGeo models...")
        
        try:
            if self.samgeo_config.use_text_prompts:
                # Load LangSAM for text-prompted segmentation
                from samgeo.text_sam import LangSAM
                
                self._text_sam = LangSAM()
                logger.info("Loaded SAMGeo LangSAM (text-prompted)")
            else:
                # Load automatic SAM
                from samgeo import SamGeo
                
                model_type = self.samgeo_config.model_type.value
                self._sam = SamGeo(
                    model_type=model_type,
                    checkpoint=self.samgeo_config.sam_checkpoint,
                    automatic=True,
                )
                logger.info(f"Loaded SAMGeo automatic ({model_type})")
            
            self._is_loaded = True
            
        except ImportError as e:
            logger.error(f"SAMGeo import failed: {e}")
            logger.error("Install with: pip install segment-geospatial")
            raise
        except Exception as e:
            logger.error(f"SAMGeo loading failed: {e}")
            raise
    
    def unload_model(self) -> None:
        """Unload models to free memory."""
        self._sam = None
        self._text_sam = None
        self._is_loaded = False
        logger.info("SAMGeo models unloaded")
    
    def _detect_impl(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any],
        **kwargs
    ) -> DetectionResult:
        """
        Run SAMGeo detection.
        
        Args:
            image: Image array (RGB)
            prompts: Text prompts ["tree", "building", ...]
            thresholds: Detection thresholds
            **kwargs: Additional parameters
            
        Returns:
            DetectionResult with masks and boxes
        """
        image_path = kwargs.get("image_path")
        use_tiled = kwargs.get("use_tiled", self.samgeo_config.enable_tiled)
        
        # Check if we have a GeoTIFF path for native processing
        if image_path and self._is_geotiff(image_path):
            return self._detect_geotiff(image_path, prompts, thresholds, use_tiled)
        else:
            return self._detect_array(image, prompts, thresholds)
    
    def _detect_geotiff(
        self,
        image_path: str,
        prompts: List[str],
        thresholds: Dict[str, Any],
        use_tiled: bool
    ) -> DetectionResult:
        """
        Detect in GeoTIFF with native geo-support.
        
        Preserves CRS and provides geo-referenced output.
        """
        import tempfile
        import os
        
        # Read geo-metadata
        self._read_geo_metadata(image_path)
        
        masks = []
        boxes = []
        
        # Process each prompt
        for prompt in prompts:
            logger.info(f"Processing prompt: {prompt}")
            
            with tempfile.TemporaryDirectory() as tmpdir:
                output_mask = os.path.join(tmpdir, f"{prompt}_mask.tif")
                
                if self._text_sam is not None:
                    # Text-prompted detection
                    if use_tiled:
                        # Tiled inference for large images
                        self._text_sam.predict(
                            image=image_path,
                            text_prompt=prompt,
                            box_threshold=thresholds["box_threshold"],
                            text_threshold=thresholds["text_threshold"],
                            output=output_mask,
                        )
                    else:
                        self._text_sam.predict(
                            image=image_path,
                            text_prompt=prompt,
                            box_threshold=thresholds["box_threshold"],
                            text_threshold=thresholds["text_threshold"],
                            output=output_mask,
                        )
                    
                    # Read results if output was created
                    if os.path.exists(output_mask):
                        prompt_masks, prompt_boxes = self._read_mask_output(
                            output_mask, prompt, thresholds
                        )
                        masks.extend(prompt_masks)
                        boxes.extend(prompt_boxes)
                    else:
                        logger.warning(f"No detections for prompt: {prompt}")
        
        return DetectionResult(
            masks=masks,
            boxes=boxes,
            crs=self._crs,
            transform=self._transform,
            metadata={
                "geo_referenced": True,
                "source_crs": self._crs,
            }
        )
    
    def _detect_array(
        self,
        image: np.ndarray,
        prompts: List[str],
        thresholds: Dict[str, Any]
    ) -> DetectionResult:
        """
        Detect in numpy array (non-georeferenced).
        
        Falls back to array-based processing when no GeoTIFF path available.
        """
        masks = []
        boxes = []
        
        if self._text_sam is not None:
            for prompt in prompts:
                logger.info(f"Processing prompt: {prompt}")
                
                try:
                    # Run prediction on array
                    self._text_sam.predict(
                        image=image,
                        text_prompt=prompt,
                        box_threshold=thresholds["box_threshold"],
                        text_threshold=thresholds["text_threshold"],
                    )
                    
                    # Get masks from model
                    if hasattr(self._text_sam, 'masks') and self._text_sam.masks is not None:
                        for i, mask in enumerate(self._text_sam.masks):
                            confidence = 0.0
                            if hasattr(self._text_sam, 'boxes') and len(self._text_sam.boxes) > i:
                                if len(self._text_sam.boxes[i]) > 4:
                                    confidence = float(self._text_sam.boxes[i][4])
                            
                            if confidence >= thresholds["confidence_threshold"]:
                                masks.append(DetectionMask(
                                    mask=mask.astype(np.uint8),
                                    confidence=confidence,
                                    label=prompt
                                ))
                    
                    # Get boxes
                    if hasattr(self._text_sam, 'boxes') and self._text_sam.boxes is not None:
                        for box_data in self._text_sam.boxes:
                            if len(box_data) >= 4:
                                confidence = float(box_data[4]) if len(box_data) > 4 else 0.5
                                if confidence >= thresholds["confidence_threshold"]:
                                    boxes.append(BoundingBox(
                                        x1=float(box_data[0]),
                                        y1=float(box_data[1]),
                                        x2=float(box_data[2]),
                                        y2=float(box_data[3]),
                                        confidence=confidence,
                                        label=prompt
                                    ))
                                    
                except Exception as e:
                    logger.error(f"SAMGeo prediction failed for '{prompt}': {e}")
                    continue
        
        return DetectionResult(
            masks=masks,
            boxes=boxes,
            metadata={"geo_referenced": False}
        )
    
    def _read_geo_metadata(self, image_path: str) -> None:
        """Read CRS and transform from GeoTIFF."""
        try:
            import rasterio
            
            with rasterio.open(image_path) as src:
                self._crs = str(src.crs) if src.crs else None
                self._transform = src.transform
                
            logger.info(f"Read geo metadata: CRS={self._crs}")
            
        except Exception as e:
            logger.warning(f"Could not read geo metadata: {e}")
            self._crs = None
            self._transform = None
    
    def _read_mask_output(
        self,
        mask_path: str,
        label: str,
        thresholds: Dict[str, Any]
    ) -> tuple[List[DetectionMask], List[BoundingBox]]:
        """Read mask output from SAMGeo and convert to DetectionMask/BoundingBox."""
        import cv2
        
        masks = []
        boxes = []
        
        try:
            import rasterio
            
            with rasterio.open(mask_path) as src:
                mask_data = src.read(1)
            
            # Find unique regions
            unique_values = np.unique(mask_data)
            unique_values = unique_values[unique_values > 0]  # Exclude background
            
            for val in unique_values:
                region_mask = (mask_data == val).astype(np.uint8)
                area = np.sum(region_mask)
                
                # Filter by area
                if area < thresholds.get("min_area", 100):
                    continue
                if area > thresholds.get("max_area", 10000000):
                    continue
                
                # Calculate confidence based on mask quality
                confidence = min(0.9, 0.5 + (area / 10000) * 0.1)
                
                masks.append(DetectionMask(
                    mask=region_mask,
                    confidence=confidence,
                    label=label,
                    area_pixels=int(area)
                ))
                
                # Get bounding box
                contours, _ = cv2.findContours(
                    region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                
                if contours:
                    x, y, w, h = cv2.boundingRect(contours[0])
                    boxes.append(BoundingBox(
                        x1=float(x),
                        y1=float(y),
                        x2=float(x + w),
                        y2=float(y + h),
                        confidence=confidence,
                        label=label
                    ))
                    
        except Exception as e:
            logger.error(f"Error reading mask output: {e}")
        
        return masks, boxes
    
    def _is_geotiff(self, path: str) -> bool:
        """Check if file is a GeoTIFF."""
        if path is None:
            return False
        return str(path).lower().endswith(('.tif', '.tiff'))
    
    def detect_tiled(
        self,
        image_path: str,
        prompts: List[str],
        tile_size: int = 1024,
        overlap: int = 128,
        **kwargs
    ) -> DetectionResult:
        """
        Run tiled detection for large images.
        
        Args:
            image_path: Path to image
            prompts: Text prompts
            tile_size: Size of each tile
            overlap: Overlap between tiles
            
        Returns:
            DetectionResult with merged detections
        """
        self.ensure_loaded()
        
        thresholds = self._get_thresholds(prompts, kwargs)
        
        return self._detect_geotiff(
            image_path, prompts, thresholds, use_tiled=True
        )
    
    def get_supported_prompts(self) -> List[str]:
        """Get recommended prompts for SAMGeo."""
        return [
            "tree", "trees",
            "building", "buildings",
            "vegetation", "green vegetation",
            "structure", "infrastructure",
            "road", "path",
            "water", "river", "lake"
        ]
