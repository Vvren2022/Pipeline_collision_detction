# -*- coding: utf-8 -*-
"""
Detection Configuration Module

Provides configuration management for detection strategies including:
- Default parameters
- Model-specific configurations
- Adaptive thresholds per object type
"""

from .default_config import DetectionConfig, get_default_config
from .model_configs import (
    SAMGeoConfig,
    YOLOConfig,
    LangSAMConfig,
    SAHIConfig,
    EnsembleConfig,
    get_model_config,
)
from .threshold_configs import (
    ThresholdConfig,
    get_threshold_for_object,
    TREE_THRESHOLDS,
    BUILDING_THRESHOLDS,
    VEHICLE_THRESHOLDS,
    OBSTACLE_THRESHOLDS,
)
from .feature_flags import FeatureFlags, get_feature_flags

__all__ = [
    "DetectionConfig",
    "get_default_config",
    "SAMGeoConfig",
    "YOLOConfig", 
    "LangSAMConfig",
    "SAHIConfig",
    "EnsembleConfig",
    "get_model_config",
    "ThresholdConfig",
    "get_threshold_for_object",
    "TREE_THRESHOLDS",
    "BUILDING_THRESHOLDS",
    "VEHICLE_THRESHOLDS",
    "OBSTACLE_THRESHOLDS",
    "FeatureFlags",
    "get_feature_flags",
]
