# -*- coding: utf-8 -*-
"""
Model-Specific Configuration

Configuration classes for each detection strategy (SAMGeo, YOLO, LangSAM, etc.)
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from enum import Enum


class SAMModelType(Enum):
    """SAM model variants available in SAMGeo."""
    SAM_VIT_H = "vit_h"
    SAM_VIT_L = "vit_l"
    SAM_VIT_B = "vit_b"
    SAM2_LARGE = "sam2-hiera-large"
    SAM2_BASE = "sam2-hiera-base-plus"
    SAM2_SMALL = "sam2-hiera-small"
    SAM2_TINY = "sam2-hiera-tiny"


class YOLOModelSize(Enum):
    """YOLOv8 model sizes."""
    NANO = "yolov8n"      # Fastest, least accurate
    SMALL = "yolov8s"
    MEDIUM = "yolov8m"
    LARGE = "yolov8l"
    XLARGE = "yolov8x"    # Slowest, most accurate
    
    # Segmentation variants
    NANO_SEG = "yolov8n-seg"
    SMALL_SEG = "yolov8s-seg"
    MEDIUM_SEG = "yolov8m-seg"
    LARGE_SEG = "yolov8l-seg"
    XLARGE_SEG = "yolov8x-seg"


@dataclass
class SAMGeoConfig:
    """
    SAMGeo-specific configuration.
    
    SAMGeo wraps SAM with native geospatial support including:
    - GeoTIFF input/output
    - CRS preservation
    - Tiled inference for large images
    - Text-prompted segmentation via LangSAM/GroundingDINO
    """
    
    # Model selection
    model_type: SAMModelType = SAMModelType.SAM2_LARGE
    use_text_prompts: bool = True  # Enable GroundingDINO for text prompts
    
    # Checkpoint paths (None = auto-download)
    sam_checkpoint: Optional[str] = None
    grounding_dino_checkpoint: Optional[str] = None
    
    # Inference settings
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    
    # Tiled inference for large images
    enable_tiled: bool = True
    tile_size: int = 1024
    tile_overlap: int = 128
    
    # Post-processing
    min_mask_region_area: int = 200  # Minimum area in pixels
    erosion_kernel_size: int = 3
    
    # GeoJSON output
    simplify_tolerance: float = 1.0
    output_crs: Optional[str] = None  # None = preserve original CRS
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_type": self.model_type.value,
            "use_text_prompts": self.use_text_prompts,
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "enable_tiled": self.enable_tiled,
            "tile_size": self.tile_size,
            "tile_overlap": self.tile_overlap,
            "min_mask_region_area": self.min_mask_region_area,
        }


@dataclass
class YOLOConfig:
    """
    YOLOv8-specific configuration.
    
    YOLOv8 provides fast object detection with optional segmentation.
    Recommended for quick scans and known object classes.
    """
    
    # Model selection
    model_size: YOLOModelSize = YOLOModelSize.MEDIUM_SEG
    custom_model_path: Optional[str] = None  # For fine-tuned models
    
    # Inference settings
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.5  # For NMS
    max_detections: int = 300
    
    # Class filtering (None = all classes)
    classes: Optional[List[int]] = None  # COCO class IDs to detect
    
    # Image preprocessing
    imgsz: int = 640  # Input image size
    half_precision: bool = True  # FP16 for faster inference
    
    # Augmentation during inference
    augment: bool = False
    
    # Tracking (for video)
    enable_tracking: bool = False
    tracker_type: str = "bytetrack"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_size": self.model_size.value,
            "custom_model_path": self.custom_model_path,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "max_detections": self.max_detections,
            "imgsz": self.imgsz,
            "half_precision": self.half_precision,
        }


@dataclass
class LangSAMConfig:
    """
    LangSAM-specific configuration.
    
    LangSAM combines GroundingDINO for text-prompted detection
    with SAM for segmentation. Legacy support for existing pipeline.
    """
    
    # Model paths
    sam_checkpoint: Optional[str] = None
    grounding_dino_config: Optional[str] = None
    grounding_dino_checkpoint: Optional[str] = None
    
    # Detection thresholds (raised from 0.24 for better precision)
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    
    # SAM settings
    sam_model_type: str = "vit_h"
    
    # Processing
    device: str = "auto"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "sam_model_type": self.sam_model_type,
            "device": self.device,
        }


@dataclass  
class SAHIConfig:
    """
    SAHI (Slicing Aided Hyper Inference) configuration.
    
    SAHI improves small object detection in large images by
    slicing into overlapping tiles and merging results.
    """
    
    # Slicing parameters
    slice_height: int = 512
    slice_width: int = 512
    overlap_height_ratio: float = 0.2
    overlap_width_ratio: float = 0.2
    
    # Post-processing
    postprocess_type: str = "NMS"  # "NMS", "NMM", or "GREEDYNMM"
    postprocess_match_threshold: float = 0.5
    postprocess_match_metric: str = "IOU"
    
    # Performance
    auto_slice_resolution: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "slice_height": self.slice_height,
            "slice_width": self.slice_width,
            "overlap_height_ratio": self.overlap_height_ratio,
            "overlap_width_ratio": self.overlap_width_ratio,
            "postprocess_type": self.postprocess_type,
            "postprocess_match_threshold": self.postprocess_match_threshold,
        }


@dataclass
class EnsembleConfig:
    """
    Ensemble strategy configuration.
    
    Combines multiple detection strategies with weighted fusion.
    """
    
    # Strategies to combine
    strategies: List[str] = field(default_factory=lambda: ["samgeo", "yolo"])
    
    # Weights for each strategy (must match strategies length)
    weights: List[float] = field(default_factory=lambda: [0.6, 0.4])
    
    # Fusion method
    fusion_method: str = "weighted_nms"  # "weighted_nms", "union", "intersection", "voting"
    
    # NMS settings for fusion
    fusion_iou_threshold: float = 0.5
    min_votes: int = 1  # Minimum strategies that must detect an object
    
    # Performance
    parallel_inference: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategies": self.strategies,
            "weights": self.weights,
            "fusion_method": self.fusion_method,
            "fusion_iou_threshold": self.fusion_iou_threshold,
            "min_votes": self.min_votes,
            "parallel_inference": self.parallel_inference,
        }
    
    def validate(self) -> bool:
        """Validate configuration."""
        if len(self.strategies) != len(self.weights):
            raise ValueError("Number of strategies must match number of weights")
        if abs(sum(self.weights) - 1.0) > 0.01:
            raise ValueError("Weights must sum to 1.0")
        return True


# Config registry
_model_configs: Dict[str, Any] = {
    "samgeo": SAMGeoConfig,
    "yolo": YOLOConfig,
    "langsam": LangSAMConfig,
    "sahi": SAHIConfig,
    "ensemble": EnsembleConfig,
}


def get_model_config(strategy_name: str, **overrides) -> Any:
    """
    Get model configuration for a strategy.
    
    Args:
        strategy_name: Name of the strategy
        **overrides: Override default values
        
    Returns:
        Configuration dataclass instance
    """
    if strategy_name not in _model_configs:
        raise KeyError(f"Unknown strategy: {strategy_name}. Available: {list(_model_configs.keys())}")
    
    config_class = _model_configs[strategy_name]
    return config_class(**overrides)
