# -*- coding: utf-8 -*-
"""
Default Detection Configuration

Central configuration for all detection parameters with sensible defaults.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from enum import Enum
import os


class StrategyType(Enum):
    """Available detection strategies."""
    SAMGEO = "samgeo"
    YOLO = "yolo"
    LANGSAM = "langsam"
    SAHI = "sahi"
    ENSEMBLE = "ensemble"


@dataclass
class DetectionConfig:
    """
    Main detection configuration.
    
    Attributes:
        default_strategy: Strategy to use when none specified
        confidence_threshold: Minimum confidence for detections (0.0-1.0)
        nms_threshold: IoU threshold for NMS (0.0-1.0)
        max_detections: Maximum number of detections per image
        min_area_pixels: Minimum detection area in pixels
        enable_postprocessing: Whether to run post-processing pipeline
        enable_morphology: Whether to apply morphological operations
        tile_size: Size of tiles for SAHI/tiled inference
        tile_overlap: Overlap between tiles (pixels)
        batch_size: Batch size for inference
        device: Device for inference ('cuda', 'cpu', 'auto')
    """
    
    # Strategy selection
    default_strategy: StrategyType = StrategyType.SAMGEO
    fallback_strategy: StrategyType = StrategyType.LANGSAM
    
    # Detection thresholds
    confidence_threshold: float = 0.35  # Raised from 0.24 for fewer false positives
    nms_threshold: float = 0.5
    box_threshold: float = 0.35  # For GroundingDINO
    text_threshold: float = 0.25  # For GroundingDINO
    
    # Detection limits
    max_detections: int = 500
    min_area_pixels: int = 100
    max_area_pixels: int = 10000000  # 10M pixels
    
    # Post-processing
    enable_postprocessing: bool = True
    enable_morphology: bool = True
    enable_nms: bool = True
    simplify_tolerance: float = 1.0  # For polygon simplification
    
    # Tiled inference (SAHI)
    tile_size: int = 1024
    tile_overlap: int = 128
    
    # Performance
    batch_size: int = 1
    device: str = "auto"  # 'cuda', 'cpu', or 'auto'
    num_workers: int = 4
    
    # Caching
    enable_model_cache: bool = True
    cache_timeout_seconds: int = 3600
    
    # Prompts
    default_prompts: List[str] = field(default_factory=lambda: ["tree", "building"])
    
    # Paths
    model_cache_dir: str = field(default_factory=lambda: os.environ.get(
        "MODEL_CACHE_DIR", "./models/cache"
    ))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "default_strategy": self.default_strategy.value,
            "fallback_strategy": self.fallback_strategy.value,
            "confidence_threshold": self.confidence_threshold,
            "nms_threshold": self.nms_threshold,
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "max_detections": self.max_detections,
            "min_area_pixels": self.min_area_pixels,
            "max_area_pixels": self.max_area_pixels,
            "enable_postprocessing": self.enable_postprocessing,
            "enable_morphology": self.enable_morphology,
            "enable_nms": self.enable_nms,
            "simplify_tolerance": self.simplify_tolerance,
            "tile_size": self.tile_size,
            "tile_overlap": self.tile_overlap,
            "batch_size": self.batch_size,
            "device": self.device,
            "num_workers": self.num_workers,
            "enable_model_cache": self.enable_model_cache,
            "default_prompts": self.default_prompts,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DetectionConfig":
        """Create from dictionary."""
        if "default_strategy" in data:
            data["default_strategy"] = StrategyType(data["default_strategy"])
        if "fallback_strategy" in data:
            data["fallback_strategy"] = StrategyType(data["fallback_strategy"])
        return cls(**data)
    
    @classmethod
    def from_env(cls) -> "DetectionConfig":
        """Create from environment variables."""
        return cls(
            confidence_threshold=float(os.environ.get("DETECTION_CONFIDENCE", 0.35)),
            nms_threshold=float(os.environ.get("DETECTION_NMS_THRESHOLD", 0.5)),
            device=os.environ.get("DETECTION_DEVICE", "auto"),
            tile_size=int(os.environ.get("DETECTION_TILE_SIZE", 1024)),
            enable_postprocessing=os.environ.get("DETECTION_POSTPROCESS", "true").lower() == "true",
        )


# Global default configuration
_default_config: Optional[DetectionConfig] = None


def get_default_config() -> DetectionConfig:
    """Get the global default configuration."""
    global _default_config
    if _default_config is None:
        _default_config = DetectionConfig()
    return _default_config


def set_default_config(config: DetectionConfig) -> None:
    """Set the global default configuration."""
    global _default_config
    _default_config = config
