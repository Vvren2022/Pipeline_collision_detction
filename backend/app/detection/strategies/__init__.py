# -*- coding: utf-8 -*-
"""
Detection Strategies Module

Provides multiple detection strategy implementations:
- SAMGeoStrategy: Native geospatial detection with SAMGeo
- YOLOStrategy: Fast YOLOv8-based detection  
- LangSAMStrategy: Legacy LangSAM support
- SAHIStrategy: Tiled inference for large images
- EnsembleStrategy: Multi-model combination
- SegmentationStrategy: Fine-tuned segmentation for tree/building/fence (Viren's module)
"""

from .base_strategy import BaseStrategy
from .samgeo_strategy import SAMGeoStrategy
from .yolo_strategy import YOLOStrategy
from .langsam_strategy import LangSAMStrategy
from .sahi_strategy import SAHIStrategy
from .ensemble_strategy import EnsembleStrategy
from .segmentation_strategy import SegmentationStrategy
from .register import register_all_strategies, get_strategy

__all__ = [
    "BaseStrategy",
    "SAMGeoStrategy",
    "YOLOStrategy",
    "LangSAMStrategy",
    "SAHIStrategy",
    "EnsembleStrategy",
    "SegmentationStrategy",
    "register_all_strategies",
    "get_strategy",
]
