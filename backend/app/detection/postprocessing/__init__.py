# -*- coding: utf-8 -*-
"""
Post-Processing Pipeline Module

Provides post-processing steps for detection results:
- Confidence filtering
- Non-Maximum Suppression (NMS)
- Morphological operations
- Shape refinement
- Multi-scale merge
"""

from .base import PostProcessor
from .filter import (
    ConfidenceFilter, 
    AreaFilter, 
    AspectRatioFilter,
    LabelFilter,
    CompositeFilter
)
from .nms import (
    NMSProcessor, 
    SoftNMSProcessor,
    ClassAwareNMSProcessor
)
from .morphology import (
    MorphologyProcessor,
    HoleFillProcessor,
    NoiseRemovalProcessor
)
from .refinement import (
    ShapeRefinementProcessor,
    BoundaryRefinementProcessor,
    PolygonExtractor
)
from .pipeline import (
    PostProcessingPipeline, 
    EnhancedPostProcessor,
    PostProcessorRegistry
)

__all__ = [
    # Base
    "PostProcessor",
    
    # Filters
    "ConfidenceFilter",
    "AreaFilter",
    "AspectRatioFilter",
    "LabelFilter",
    "CompositeFilter",
    
    # NMS
    "NMSProcessor",
    "SoftNMSProcessor",
    "ClassAwareNMSProcessor",
    
    # Morphology
    "MorphologyProcessor",
    "HoleFillProcessor",
    "NoiseRemovalProcessor",
    
    # Refinement
    "ShapeRefinementProcessor",
    "BoundaryRefinementProcessor",
    "PolygonExtractor",
    
    # Pipeline
    "PostProcessingPipeline",
    "EnhancedPostProcessor",
    "PostProcessorRegistry",
]
