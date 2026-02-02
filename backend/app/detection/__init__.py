# -*- coding: utf-8 -*-
"""
Detection Engine Module - Project Charta V2

This module provides a modular, extensible detection system using the Strategy Pattern.
Supports multiple detection backends: SAMGeo, YOLOv8, LangSAM, SAHI, and Ensemble methods.

Usage:
    from detection import ModelRegistry, DetectionConfig
    from detection.strategies import register_all_strategies
    from detection.postprocessing import EnhancedPostProcessor
    
    # Register all strategies
    register_all_strategies()
    
    # Get strategy
    registry = ModelRegistry()
    strategy = registry.get("samgeo")()
    
    # Run detection
    result = strategy.detect("image.tif", prompts=["tree", "building"])
    
    # Post-process
    processor = EnhancedPostProcessor.for_trees()
    processed = processor.process(result)
"""

from .base import (
    DetectionStrategy,
    DetectionResult,
    ModelRegistry,
    BoundingBox,
    DetectionMask,
    ObjectType,
)

from .config import (
    DetectionConfig,
    SAMGeoConfig,
    YOLOConfig,
    LangSAMConfig,
    SAHIConfig,
    EnsembleConfig,
    FeatureFlags,
    TREE_THRESHOLDS,
    BUILDING_THRESHOLDS,
    VEHICLE_THRESHOLDS,
    OBSTACLE_THRESHOLDS,
)

__all__ = [
    # Base classes
    "DetectionStrategy",
    "DetectionResult", 
    "ModelRegistry",
    "BoundingBox",
    "DetectionMask",
    "ObjectType",
    
    # Configuration
    "DetectionConfig",
    "SAMGeoConfig",
    "YOLOConfig",
    "LangSAMConfig",
    "SAHIConfig",
    "EnsembleConfig",
    "FeatureFlags",
    
    # Threshold presets
    "TREE_THRESHOLDS",
    "BUILDING_THRESHOLDS",
    "VEHICLE_THRESHOLDS",
    "OBSTACLE_THRESHOLDS",
]

__version__ = "2.0.0"
