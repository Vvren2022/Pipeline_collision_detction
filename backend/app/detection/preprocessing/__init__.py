# -*- coding: utf-8 -*-
"""
Preprocessing Module for Detection Engine

Image preprocessing pipeline to enhance detection accuracy.
Applies techniques like:
- Contrast enhancement (CLAHE)
- Shadow compensation
- Color space optimization
- Noise reduction
- Edge enhancement

All preprocessing follows the Pipeline Pattern from ARCHITECTURE.
"""

from .base import PreProcessor, PreprocessingConfig
from .pipeline import PreprocessingPipeline, AerialPreprocessingPipeline
from .enhancement import (
    CLAHEEnhancer,
    GammaCorrection,
    ContrastBrightnessAdjuster,
    UnsharpMask,
)
from .color_enhancement import (
    HSVEnhancer,
    VegetationEnhancer,
    ColorNormalizer,
    WhiteBalanceCorrector,
)
from .shadow_correction import (
    ShadowDetector,
    ShadowRemover,
    IlluminationNormalizer,
    RetinexEnhancer,
)
from .noise_reduction import (
    BilateralFilter,
    GaussianBlur,
    MedianFilter,
    MorphologicalDenoiser,
    NonLocalMeansDenoiser,
    AdaptiveDenoiser,
)
from .obstacle_specific import (
    ObstaclePreprocessor,
    EdgeEnhancer,
    StructureEnhancer,
    SmallObjectEnhancer,
    ContourEnhancer,
    VegetationObstaclePreprocessor,
)

__all__ = [
    # Base
    "PreProcessor",
    "PreprocessingConfig",
    "PreprocessingPipeline",
    "AerialPreprocessingPipeline",
    
    # Enhancement
    "CLAHEEnhancer",
    "GammaCorrection",
    "ContrastBrightnessAdjuster",
    "UnsharpMask",
    
    # Color
    "HSVEnhancer",
    "VegetationEnhancer",
    "ColorNormalizer",
    "WhiteBalanceCorrector",
    
    # Shadow
    "ShadowDetector",
    "ShadowRemover",
    "IlluminationNormalizer",
    "RetinexEnhancer",
    
    # Noise
    "BilateralFilter",
    "GaussianBlur",
    "MedianFilter",
    "MorphologicalDenoiser",
    "NonLocalMeansDenoiser",
    "AdaptiveDenoiser",
    
    # Obstacle-specific
    "ObstaclePreprocessor",
    "EdgeEnhancer",
    "StructureEnhancer",
    "SmallObjectEnhancer",
    "ContourEnhancer",
    "VegetationObstaclePreprocessor",
]
