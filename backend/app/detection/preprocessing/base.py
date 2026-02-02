# -*- coding: utf-8 -*-
"""
Base Preprocessor Classes

Abstract base class and configuration for all preprocessing steps.
Follows the same Pipeline Pattern as post-processing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import logging
import time

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """
    Configuration for preprocessing pipeline.
    
    Controls which preprocessing steps are enabled and their parameters.
    """
    
    # Global enable/disable
    enabled: bool = True
    
    # Individual step enables
    enable_clahe: bool = True
    enable_gamma_correction: bool = False
    enable_shadow_removal: bool = True
    enable_hsv_enhancement: bool = True
    enable_noise_reduction: bool = False
    enable_edge_enhancement: bool = False
    enable_color_normalization: bool = True
    
    # CLAHE parameters
    clahe_clip_limit: float = 2.0
    clahe_tile_size: Tuple[int, int] = (8, 8)
    
    # Gamma correction
    gamma_value: float = 1.0  # 1.0 = no change, <1 = brighter, >1 = darker
    auto_gamma: bool = True   # Auto-detect optimal gamma
    
    # Shadow removal
    shadow_method: str = "adaptive"  # "adaptive", "lab", "retinex"
    shadow_threshold: float = 0.3
    
    # HSV enhancement
    saturation_scale: float = 1.2
    value_scale: float = 1.1
    
    # Noise reduction
    denoise_strength: int = 10
    denoise_method: str = "bilateral"  # "bilateral", "gaussian", "median"
    
    # Edge enhancement
    edge_strength: float = 1.5
    
    # Performance
    max_image_size: int = 4096  # Max dimension before downscaling
    preserve_original: bool = False  # Keep copy of original
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "enable_clahe": self.enable_clahe,
            "enable_gamma_correction": self.enable_gamma_correction,
            "enable_shadow_removal": self.enable_shadow_removal,
            "enable_hsv_enhancement": self.enable_hsv_enhancement,
            "enable_noise_reduction": self.enable_noise_reduction,
            "enable_edge_enhancement": self.enable_edge_enhancement,
            "clahe_clip_limit": self.clahe_clip_limit,
            "clahe_tile_size": self.clahe_tile_size,
            "shadow_method": self.shadow_method,
            "saturation_scale": self.saturation_scale,
        }
    
    @classmethod
    def for_obstacle_detection(cls) -> "PreprocessingConfig":
        """Optimized config for obstacle detection."""
        return cls(
            enabled=True,
            enable_clahe=True,
            enable_shadow_removal=True,
            enable_hsv_enhancement=True,
            enable_edge_enhancement=True,
            clahe_clip_limit=2.5,
            saturation_scale=1.3,
            edge_strength=1.8,
        )
    
    @classmethod
    def for_vegetation_detection(cls) -> "PreprocessingConfig":
        """Optimized config for tree/vegetation detection."""
        return cls(
            enabled=True,
            enable_clahe=True,
            enable_shadow_removal=True,
            enable_hsv_enhancement=True,
            saturation_scale=1.4,  # Boost green saturation
            value_scale=1.0,
        )
    
    @classmethod
    def for_building_detection(cls) -> "PreprocessingConfig":
        """Optimized config for building/structure detection."""
        return cls(
            enabled=True,
            enable_clahe=True,
            enable_shadow_removal=True,
            enable_edge_enhancement=True,
            clahe_clip_limit=3.0,
            edge_strength=2.0,
        )
    
    @classmethod
    def minimal(cls) -> "PreprocessingConfig":
        """Minimal preprocessing - just color normalization."""
        return cls(
            enabled=True,
            enable_clahe=False,
            enable_shadow_removal=False,
            enable_hsv_enhancement=False,
            enable_color_normalization=True,
        )
    
    @classmethod
    def disabled(cls) -> "PreprocessingConfig":
        """Disable all preprocessing."""
        return cls(enabled=False)


@dataclass
class PreprocessingResult:
    """Result from preprocessing pipeline."""
    
    image: np.ndarray  # Preprocessed image
    original_image: Optional[np.ndarray] = None  # Original if preserved
    
    # Metadata
    steps_applied: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0
    
    # Per-step timing
    step_timings: Dict[str, float] = field(default_factory=dict)
    
    # Image info
    original_shape: Tuple[int, ...] = (0, 0, 0)
    final_shape: Tuple[int, ...] = (0, 0, 0)
    
    # Quality metrics (optional)
    contrast_improvement: Optional[float] = None
    brightness_change: Optional[float] = None


class PreProcessor(ABC):
    """
    Abstract base class for all preprocessing steps.
    
    Each preprocessor performs exactly ONE transformation,
    following the Single Responsibility Principle.
    
    Usage:
        class MyCLAHE(PreProcessor):
            def process(self, image):
                # Apply CLAHE
                return enhanced_image
    """
    
    def __init__(
        self,
        name: str = "base",
        enabled: bool = True,
        config: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.enabled = enabled
        self.config = config or {}
        self._last_processing_time_ms = 0.0
    
    @abstractmethod
    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Apply preprocessing to image.
        
        Args:
            image: Input image as numpy array (H, W, C) in RGB format
            
        Returns:
            Processed image as numpy array
        """
        pass
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Allow calling preprocessor as function."""
        if not self.enabled:
            return image
        
        start_time = time.perf_counter()
        result = self.process(image)
        self._last_processing_time_ms = (time.perf_counter() - start_time) * 1000
        
        return result
    
    @property
    def last_processing_time_ms(self) -> float:
        """Get timing from last process() call."""
        return self._last_processing_time_ms
    
    def validate_image(self, image: np.ndarray) -> bool:
        """Validate input image format."""
        if image is None:
            logger.error("Image is None")
            return False
        
        if not isinstance(image, np.ndarray):
            logger.error(f"Expected numpy array, got {type(image)}")
            return False
        
        if len(image.shape) < 2:
            logger.error(f"Invalid image shape: {image.shape}")
            return False
        
        return True
    
    def ensure_uint8(self, image: np.ndarray) -> np.ndarray:
        """Ensure image is uint8 format."""
        if image.dtype == np.uint8:
            return image
        
        if image.dtype in [np.float32, np.float64]:
            if image.max() <= 1.0:
                return (image * 255).astype(np.uint8)
            return image.astype(np.uint8)
        
        return image.astype(np.uint8)
    
    def ensure_rgb(self, image: np.ndarray) -> np.ndarray:
        """Ensure image is RGB format (not BGR)."""
        # If grayscale, convert to RGB
        if len(image.shape) == 2:
            return np.stack([image] * 3, axis=-1)
        
        return image
    
    def get_name(self) -> str:
        """Get preprocessor name."""
        return self.name
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', enabled={self.enabled})"
