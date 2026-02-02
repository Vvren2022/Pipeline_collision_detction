# -*- coding: utf-8 -*-
"""
Segmentation Model Module (Viren's Module)

Purpose: Train and run segmentation-based object detection for:
- Trees
- Buildings  
- Fences (if available)

IMPORTANT SCOPE CONSTRAINTS:
- Model learns ONLY object appearance
- Model does NOT learn:
  - Tree trunks
  - Building foundations
  - Pipeline proximity
  - Collision logic

Output is designed to work independently of whether pipelines are real or pseudo.
Intersection calculations are handled by the spatial module (Shavari's module).
"""

from .model_config import SegmentationModelConfig, SUPPORTED_CLASSES
from .inference import SegmentationInference
from .output_formatter import format_detection_output, DetectedObject
from .trainer import SegmentationTrainer

__all__ = [
    "SegmentationModelConfig",
    "SegmentationInference",
    "SegmentationTrainer",
    "format_detection_output",
    "DetectedObject",
    "SUPPORTED_CLASSES",
]
