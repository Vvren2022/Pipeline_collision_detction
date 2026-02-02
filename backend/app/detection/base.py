# -*- coding: utf-8 -*-
"""
Core Abstractions for Detection Engine

IMPORTANT ARCHITECTURE PRINCIPLE:
---------------------------------
The Detection Engine is ONLY responsible for detecting objects.
It outputs: bounding boxes, segmentation masks, confidence scores, labels.

The Detection Engine does NOT:
- Assess risk levels
- Calculate collisions/intersections
- Make clearance decisions
- Determine safety scores

Risk assessment and spatial analysis are handled by separate modules
using DETERMINISTIC spatial logic (not AI), as per architecture guidelines.

Contains:
- DetectionStrategy: Abstract base class for all detection strategies
- DetectionResult: Standardized result format (detection only, no risk)
- ModelRegistry: Singleton registry for managing detection strategies
- BoundingBox: Data class for bounding box representation
- DetectionMask: Data class for segmentation mask representation
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Type, Union
from enum import Enum
import numpy as np
from datetime import datetime
import threading
import logging

logger = logging.getLogger(__name__)


class ObjectType(Enum):
    """Supported object types for detection."""
    TREE = "tree"
    BUILDING = "building"
    VEGETATION = "vegetation"
    STRUCTURE = "structure"
    UNKNOWN = "unknown"


@dataclass
class BoundingBox:
    """Bounding box representation with coordinates and metadata."""
    x1: float  # Top-left x
    y1: float  # Top-left y
    x2: float  # Bottom-right x
    y2: float  # Bottom-right y
    confidence: float = 0.0
    label: str = ""
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    def to_list(self) -> List[float]:
        """Convert to [x1, y1, x2, y2] format."""
        return [self.x1, self.y1, self.x2, self.y2]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "x1": self.x1, "y1": self.y1,
            "x2": self.x2, "y2": self.y2,
            "confidence": self.confidence,
            "label": self.label,
            "width": self.width,
            "height": self.height,
            "area": self.area,
            "center": self.center
        }
    
    @classmethod
    def from_list(cls, coords: List[float], confidence: float = 0.0, label: str = "") -> "BoundingBox":
        """Create from [x1, y1, x2, y2] format."""
        return cls(x1=coords[0], y1=coords[1], x2=coords[2], y2=coords[3],
                   confidence=confidence, label=label)


@dataclass
class DetectionMask:
    """Segmentation mask representation."""
    mask: np.ndarray  # Binary mask (H, W)
    confidence: float = 0.0
    label: str = ""
    area_pixels: int = 0
    
    def __post_init__(self):
        if self.area_pixels == 0 and self.mask is not None:
            self.area_pixels = int(np.sum(self.mask > 0))
    
    def to_polygon(self, simplify_tolerance: float = 1.0) -> List[List[float]]:
        """Convert mask to polygon coordinates."""
        import cv2
        
        mask_uint8 = (self.mask > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return []
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Simplify if tolerance > 0
        if simplify_tolerance > 0:
            epsilon = simplify_tolerance * cv2.arcLength(largest_contour, True)
            largest_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        # Convert to list of [x, y] coordinates
        return largest_contour.squeeze().tolist()


@dataclass
class DetectionResult:
    """
    Standardized detection result format.
    
    All detection strategies return results in this format for consistency.
    """
    # Core detection data
    masks: List[DetectionMask] = field(default_factory=list)
    boxes: List[BoundingBox] = field(default_factory=list)
    
    # Metadata
    strategy_name: str = ""
    prompts_used: List[str] = field(default_factory=list)
    inference_time_ms: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # Image info
    image_width: int = 0
    image_height: int = 0
    image_path: Optional[str] = None
    
    # Geo-reference info (for SAMGeo)
    crs: Optional[str] = None  # Coordinate Reference System
    transform: Optional[Any] = None  # Affine transform
    
    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def num_detections(self) -> int:
        return max(len(self.masks), len(self.boxes))
    
    @property
    def labels(self) -> List[str]:
        """Get all unique labels from detections."""
        labels = set()
        for mask in self.masks:
            if mask.label:
                labels.add(mask.label)
        for box in self.boxes:
            if box.label:
                labels.add(box.label)
        return list(labels)
    
    @property
    def confidences(self) -> List[float]:
        """Get all confidence scores."""
        scores = []
        for mask in self.masks:
            scores.append(mask.confidence)
        for box in self.boxes:
            if box not in [m for m in self.masks]:  # Avoid duplicates
                scores.append(box.confidence)
        return scores
    
    @property
    def mean_confidence(self) -> float:
        """Calculate mean confidence score."""
        scores = self.confidences
        return sum(scores) / len(scores) if scores else 0.0
    
    def filter_by_confidence(self, min_confidence: float) -> "DetectionResult":
        """Return new result with only detections above threshold."""
        filtered_masks = [m for m in self.masks if m.confidence >= min_confidence]
        filtered_boxes = [b for b in self.boxes if b.confidence >= min_confidence]
        
        return DetectionResult(
            masks=filtered_masks,
            boxes=filtered_boxes,
            strategy_name=self.strategy_name,
            prompts_used=self.prompts_used,
            inference_time_ms=self.inference_time_ms,
            timestamp=self.timestamp,
            image_width=self.image_width,
            image_height=self.image_height,
            image_path=self.image_path,
            crs=self.crs,
            transform=self.transform,
            metadata={**self.metadata, "filtered_min_confidence": min_confidence}
        )
    
    def filter_by_label(self, labels: List[str]) -> "DetectionResult":
        """Return new result with only specified labels."""
        filtered_masks = [m for m in self.masks if m.label in labels]
        filtered_boxes = [b for b in self.boxes if b.label in labels]
        
        return DetectionResult(
            masks=filtered_masks,
            boxes=filtered_boxes,
            strategy_name=self.strategy_name,
            prompts_used=self.prompts_used,
            inference_time_ms=self.inference_time_ms,
            timestamp=self.timestamp,
            image_width=self.image_width,
            image_height=self.image_height,
            image_path=self.image_path,
            crs=self.crs,
            transform=self.transform,
            metadata={**self.metadata, "filtered_labels": labels}
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "strategy_name": self.strategy_name,
            "num_detections": self.num_detections,
            "prompts_used": self.prompts_used,
            "inference_time_ms": self.inference_time_ms,
            "timestamp": self.timestamp,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "image_path": self.image_path,
            "crs": self.crs,
            "mean_confidence": self.mean_confidence,
            "labels": self.labels,
            "boxes": [b.to_dict() for b in self.boxes],
            "metadata": self.metadata
        }
    
    def to_geojson(self, simplify_tolerance: float = 1.0) -> Dict[str, Any]:
        """Convert detections to GeoJSON format."""
        features = []
        
        for i, mask in enumerate(self.masks):
            polygon = mask.to_polygon(simplify_tolerance)
            if polygon:
                feature = {
                    "type": "Feature",
                    "id": i,
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [polygon]
                    },
                    "properties": {
                        "label": mask.label,
                        "confidence": mask.confidence,
                        "area_pixels": mask.area_pixels,
                        "strategy": self.strategy_name
                    }
                }
                features.append(feature)
        
        return {
            "type": "FeatureCollection",
            "features": features,
            "properties": {
                "crs": self.crs,
                "strategy": self.strategy_name,
                "timestamp": self.timestamp,
                "prompts": self.prompts_used
            }
        }


class DetectionStrategy(ABC):
    """
    Abstract base class for all detection strategies.
    
    Implements the Strategy Pattern - each concrete strategy provides
    a different detection algorithm (SAMGeo, YOLOv8, LangSAM, etc.)
    
    Usage:
        class MySAMGeoStrategy(DetectionStrategy):
            def detect(self, image, prompts, **kwargs):
                # Implementation
                return DetectionResult(...)
    """
    
    def __init__(self, name: str = "base", config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}
        self._model = None
        self._is_loaded = False
        self._load_lock = threading.Lock()
    
    @abstractmethod
    def detect(
        self,
        image: Union[str, np.ndarray],
        prompts: List[str],
        **kwargs
    ) -> DetectionResult:
        """
        Run detection on an image.
        
        Args:
            image: Path to image file or numpy array
            prompts: List of text prompts (e.g., ["tree", "building"])
            **kwargs: Strategy-specific parameters
            
        Returns:
            DetectionResult with masks, boxes, and metadata
        """
        pass
    
    @abstractmethod
    def load_model(self) -> None:
        """Load the underlying ML model into memory."""
        pass
    
    def unload_model(self) -> None:
        """Unload model from memory to free resources."""
        self._model = None
        self._is_loaded = False
        logger.info(f"Model unloaded for strategy: {self.name}")
    
    def ensure_loaded(self) -> None:
        """Ensure model is loaded (thread-safe)."""
        if not self._is_loaded:
            with self._load_lock:
                if not self._is_loaded:
                    self.load_model()
                    self._is_loaded = True
    
    @property
    def is_loaded(self) -> bool:
        return self._is_loaded
    
    def get_name(self) -> str:
        """Get strategy name."""
        return self.name
    
    def get_supported_prompts(self) -> List[str]:
        """Get list of recommended prompts for this strategy."""
        return ["tree", "building", "vegetation", "structure"]
    
    def get_default_config(self) -> Dict[str, Any]:
        """Get default configuration for this strategy."""
        return {
            "confidence_threshold": 0.35,
            "nms_threshold": 0.5,
            "max_detections": 500
        }
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """Validate configuration parameters."""
        required_keys = ["confidence_threshold"]
        for key in required_keys:
            if key not in config:
                logger.warning(f"Missing required config key: {key}")
                return False
        return True
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', loaded={self._is_loaded})"


class ModelRegistry:
    """
    Singleton registry for managing detection strategies.
    
    Provides central management of all detection models/strategies,
    supporting lazy loading and caching.
    
    Usage:
        registry = ModelRegistry()
        registry.register("samgeo", SAMGeoStrategy())
        
        strategy = registry.get("samgeo")
        result = strategy.detect(image, prompts)
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._strategies: Dict[str, DetectionStrategy] = {}
                    cls._instance._default_strategy: Optional[str] = None
                    cls._instance._initialized = True
        return cls._instance
    
    def register(
        self,
        name: str,
        strategy: DetectionStrategy,
        set_default: bool = False
    ) -> None:
        """
        Register a detection strategy.
        
        Args:
            name: Unique identifier for the strategy
            strategy: DetectionStrategy instance
            set_default: If True, set as default strategy
        """
        if not isinstance(strategy, DetectionStrategy):
            raise TypeError(f"Strategy must be DetectionStrategy, got {type(strategy)}")
        
        self._strategies[name] = strategy
        logger.info(f"Registered strategy: {name}")
        
        if set_default or self._default_strategy is None:
            self._default_strategy = name
            logger.info(f"Set default strategy: {name}")
    
    def unregister(self, name: str) -> bool:
        """Remove a strategy from registry."""
        if name in self._strategies:
            self._strategies[name].unload_model()
            del self._strategies[name]
            
            if self._default_strategy == name:
                self._default_strategy = next(iter(self._strategies), None)
            
            logger.info(f"Unregistered strategy: {name}")
            return True
        return False
    
    def get(self, name: Optional[str] = None) -> DetectionStrategy:
        """
        Get a strategy by name.
        
        Args:
            name: Strategy name. If None, returns default strategy.
            
        Returns:
            DetectionStrategy instance
            
        Raises:
            KeyError: If strategy not found
        """
        if name is None:
            name = self._default_strategy
        
        if name is None:
            raise KeyError("No strategies registered")
        
        if name not in self._strategies:
            available = list(self._strategies.keys())
            raise KeyError(f"Strategy '{name}' not found. Available: {available}")
        
        return self._strategies[name]
    
    def get_or_default(self, name: Optional[str] = None) -> DetectionStrategy:
        """Get strategy by name, falling back to default if not found."""
        try:
            return self.get(name)
        except KeyError:
            if self._default_strategy:
                return self.get(self._default_strategy)
            raise
    
    def set_default(self, name: str) -> None:
        """Set the default strategy."""
        if name not in self._strategies:
            raise KeyError(f"Strategy '{name}' not registered")
        self._default_strategy = name
        logger.info(f"Default strategy set to: {name}")
    
    def list_strategies(self) -> List[str]:
        """List all registered strategy names."""
        return list(self._strategies.keys())
    
    def list_loaded_strategies(self) -> List[str]:
        """List strategies with loaded models."""
        return [name for name, s in self._strategies.items() if s.is_loaded]
    
    def get_default_name(self) -> Optional[str]:
        """Get name of default strategy."""
        return self._default_strategy
    
    def clear(self) -> None:
        """Clear all strategies and unload models."""
        for name in list(self._strategies.keys()):
            self.unregister(name)
        self._default_strategy = None
        logger.info("Registry cleared")
    
    def __contains__(self, name: str) -> bool:
        return name in self._strategies
    
    def __len__(self) -> int:
        return len(self._strategies)
    
    def __repr__(self) -> str:
        strategies = ", ".join(self._strategies.keys())
        return f"ModelRegistry(strategies=[{strategies}], default='{self._default_strategy}')"
