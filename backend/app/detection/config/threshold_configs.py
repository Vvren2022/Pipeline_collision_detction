# -*- coding: utf-8 -*-
"""
Adaptive Threshold Configuration

Different thresholds optimized per object type to reduce false positives.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
from enum import Enum


class ObjectCategory(Enum):
    """Object categories with different threshold requirements."""
    TREE = "tree"
    BUILDING = "building"
    VEGETATION = "vegetation"
    STRUCTURE = "structure"
    VEHICLE = "vehicle"
    OBSTACLE = "obstacle"
    WATER = "water"
    ROAD = "road"
    DEFAULT = "default"


@dataclass
class ThresholdConfig:
    """
    Threshold configuration for a specific object type.
    
    Different objects require different confidence thresholds
    for optimal precision/recall balance.
    """
    
    # Detection thresholds
    confidence_threshold: float = 0.35
    box_threshold: float = 0.35  # For GroundingDINO
    text_threshold: float = 0.25  # For GroundingDINO
    
    # NMS settings
    nms_threshold: float = 0.5
    
    # Size constraints
    min_area_pixels: int = 100
    max_area_pixels: int = 5000000
    min_aspect_ratio: float = 0.1
    max_aspect_ratio: float = 10.0
    
    # Buffer for intersection calculation
    buffer_meters: float = 2.5  # Default buffer size
    adaptive_buffer: bool = True  # Adjust based on object size
    buffer_scale_factor: float = 0.15  # Buffer as fraction of object size
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "confidence_threshold": self.confidence_threshold,
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "nms_threshold": self.nms_threshold,
            "min_area_pixels": self.min_area_pixels,
            "max_area_pixels": self.max_area_pixels,
            "buffer_meters": self.buffer_meters,
            "adaptive_buffer": self.adaptive_buffer,
        }


# Optimized thresholds per object type
# These were tuned based on typical detection patterns

TREE_THRESHOLDS = ThresholdConfig(
    confidence_threshold=0.40,  # Higher for trees due to texture similarity
    box_threshold=0.38,
    text_threshold=0.25,
    nms_threshold=0.45,  # Lower to reduce duplicate tree detections
    min_area_pixels=150,  # Trees should have minimum canopy size
    max_area_pixels=2000000,
    min_aspect_ratio=0.3,  # Tree canopies are roughly circular
    max_aspect_ratio=3.0,
    buffer_meters=2.0,  # Smaller buffer for trees
    adaptive_buffer=True,
    buffer_scale_factor=0.12,  # 12% of tree canopy diameter
)

BUILDING_THRESHOLDS = ThresholdConfig(
    confidence_threshold=0.35,
    box_threshold=0.35,
    text_threshold=0.25,
    nms_threshold=0.5,
    min_area_pixels=500,  # Buildings are larger
    max_area_pixels=10000000,
    min_aspect_ratio=0.2,
    max_aspect_ratio=5.0,
    buffer_meters=3.0,  # Larger buffer for buildings
    adaptive_buffer=True,
    buffer_scale_factor=0.10,
)

VEGETATION_THRESHOLDS = ThresholdConfig(
    confidence_threshold=0.30,  # Lower threshold, vegetation is broad category
    box_threshold=0.30,
    text_threshold=0.20,
    nms_threshold=0.4,
    min_area_pixels=100,
    max_area_pixels=5000000,
    buffer_meters=1.5,
    adaptive_buffer=True,
)

STRUCTURE_THRESHOLDS = ThresholdConfig(
    confidence_threshold=0.38,
    box_threshold=0.38,
    text_threshold=0.25,
    nms_threshold=0.5,
    min_area_pixels=200,
    max_area_pixels=8000000,
    buffer_meters=2.5,
    adaptive_buffer=True,
)

VEHICLE_THRESHOLDS = ThresholdConfig(
    confidence_threshold=0.45,  # Higher threshold for vehicles
    box_threshold=0.40,
    text_threshold=0.30,
    nms_threshold=0.4,  # Lower to reduce duplicate detections
    min_area_pixels=50,  # Vehicles can be small in aerial imagery
    max_area_pixels=500000,
    min_aspect_ratio=0.3,
    max_aspect_ratio=4.0,
    buffer_meters=1.5,
    adaptive_buffer=True,
    buffer_scale_factor=0.10,
)

OBSTACLE_THRESHOLDS = ThresholdConfig(
    confidence_threshold=0.30,  # Lower for obstacles - better to over-detect
    box_threshold=0.30,
    text_threshold=0.20,
    nms_threshold=0.5,
    min_area_pixels=50,
    max_area_pixels=2000000,
    min_aspect_ratio=0.1,
    max_aspect_ratio=10.0,
    buffer_meters=3.0,  # Larger buffer for safety
    adaptive_buffer=True,
    buffer_scale_factor=0.20,
)

DEFAULT_THRESHOLDS = ThresholdConfig(
    confidence_threshold=0.35,
    box_threshold=0.35,
    text_threshold=0.25,
    nms_threshold=0.5,
    min_area_pixels=100,
    max_area_pixels=5000000,
    buffer_meters=2.5,
    adaptive_buffer=True,
)


# Threshold registry
_threshold_registry: Dict[ObjectCategory, ThresholdConfig] = {
    ObjectCategory.TREE: TREE_THRESHOLDS,
    ObjectCategory.BUILDING: BUILDING_THRESHOLDS,
    ObjectCategory.VEGETATION: VEGETATION_THRESHOLDS,
    ObjectCategory.STRUCTURE: STRUCTURE_THRESHOLDS,
    ObjectCategory.VEHICLE: VEHICLE_THRESHOLDS,
    ObjectCategory.DEFAULT: DEFAULT_THRESHOLDS,
}


def get_threshold_for_object(
    object_type: str,
    override_confidence: Optional[float] = None
) -> ThresholdConfig:
    """
    Get threshold configuration for an object type.
    
    Args:
        object_type: Object type string (e.g., "tree", "building")
        override_confidence: Optional confidence override
        
    Returns:
        ThresholdConfig for the object type
    """
    # Normalize object type
    object_type_lower = object_type.lower().strip()
    
    # Map common synonyms
    type_mapping = {
        "tree": ObjectCategory.TREE,
        "trees": ObjectCategory.TREE,
        "baum": ObjectCategory.TREE,
        "bäume": ObjectCategory.TREE,
        "building": ObjectCategory.BUILDING,
        "buildings": ObjectCategory.BUILDING,
        "gebäude": ObjectCategory.BUILDING,
        "house": ObjectCategory.BUILDING,
        "structure": ObjectCategory.STRUCTURE,
        "structures": ObjectCategory.STRUCTURE,
        "vegetation": ObjectCategory.VEGETATION,
        "green": ObjectCategory.VEGETATION,
        "plants": ObjectCategory.VEGETATION,
    }
    
    category = type_mapping.get(object_type_lower, ObjectCategory.DEFAULT)
    config = _threshold_registry.get(category, DEFAULT_THRESHOLDS)
    
    # Apply override if provided
    if override_confidence is not None:
        return ThresholdConfig(
            confidence_threshold=override_confidence,
            box_threshold=config.box_threshold,
            text_threshold=config.text_threshold,
            nms_threshold=config.nms_threshold,
            min_area_pixels=config.min_area_pixels,
            max_area_pixels=config.max_area_pixels,
            min_aspect_ratio=config.min_aspect_ratio,
            max_aspect_ratio=config.max_aspect_ratio,
            buffer_meters=config.buffer_meters,
            adaptive_buffer=config.adaptive_buffer,
            buffer_scale_factor=config.buffer_scale_factor,
        )
    
    return config


def register_threshold(
    category: ObjectCategory,
    config: ThresholdConfig
) -> None:
    """Register custom threshold configuration for an object category."""
    _threshold_registry[category] = config


def calculate_adaptive_buffer(
    object_area_sqm: float,
    object_type: str = "default"
) -> float:
    """
    Calculate adaptive buffer size based on object area.
    
    Args:
        object_area_sqm: Object area in square meters
        object_type: Type of object
        
    Returns:
        Buffer size in meters
    """
    config = get_threshold_for_object(object_type)
    
    if not config.adaptive_buffer:
        return config.buffer_meters
    
    # Calculate object "diameter" assuming roughly circular
    import math
    diameter = 2 * math.sqrt(object_area_sqm / math.pi)
    
    # Buffer is fraction of diameter, clamped to reasonable range
    adaptive_buffer = diameter * config.buffer_scale_factor
    
    # Clamp between 0.5m and 5m
    return max(0.5, min(5.0, adaptive_buffer))
