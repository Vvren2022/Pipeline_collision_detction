# -*- coding: utf-8 -*-
"""
Post-Processing Pipeline

Orchestrates multiple post-processors in a configurable pipeline.
"""

from typing import Dict, Any, Optional, List, Type
import logging
import time

from .base import PostProcessor
from .filter import (
    ConfidenceFilter, 
    AreaFilter, 
    AspectRatioFilter,
    LabelFilter,
    CompositeFilter
)
from .nms import NMSProcessor, SoftNMSProcessor, ClassAwareNMSProcessor
from .morphology import (
    MorphologyProcessor, 
    HoleFillProcessor, 
    NoiseRemovalProcessor
)
from .refinement import ShapeRefinementProcessor, BoundaryRefinementProcessor
from ..base import DetectionResult

logger = logging.getLogger(__name__)


class PostProcessingPipeline(PostProcessor):
    """
    Configurable pipeline of post-processors.
    
    Applies processors in sequence, passing results through each stage.
    """
    
    def __init__(
        self,
        processors: Optional[List[PostProcessor]] = None,
        name: str = "pipeline",
        config: Optional[Dict[str, Any]] = None
    ):
        super().__init__(name=name, config=config)
        self.processors: List[PostProcessor] = processors or []
    
    def add(self, processor: PostProcessor) -> "PostProcessingPipeline":
        """Add a processor to the pipeline. Returns self for chaining."""
        self.processors.append(processor)
        return self
    
    def remove(self, name: str) -> "PostProcessingPipeline":
        """Remove a processor by name. Returns self for chaining."""
        self.processors = [p for p in self.processors if p.name != name]
        return self
    
    def clear(self) -> "PostProcessingPipeline":
        """Remove all processors. Returns self for chaining."""
        self.processors = []
        return self
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Apply all processors in sequence."""
        
        current = result
        pipeline_stats = {
            "stages": [],
            "total_time_ms": 0
        }
        
        for processor in self.processors:
            start_time = time.time()
            
            try:
                current = processor.process(current)
                elapsed_ms = (time.time() - start_time) * 1000
                
                pipeline_stats["stages"].append({
                    "name": processor.name,
                    "time_ms": elapsed_ms,
                    "masks_count": len(current.masks)
                })
                pipeline_stats["total_time_ms"] += elapsed_ms
                
            except Exception as e:
                logger.error(f"Error in processor {processor.name}: {e}")
                # Continue with current result
                pipeline_stats["stages"].append({
                    "name": processor.name,
                    "error": str(e)
                })
        
        # Add pipeline stats to metadata
        return DetectionResult(
            masks=current.masks,
            boxes=current.boxes,
            strategy_name=current.strategy_name,
            prompts_used=current.prompts_used,
            inference_time_ms=current.inference_time_ms,
            timestamp=current.timestamp,
            image_width=current.image_width,
            image_height=current.image_height,
            image_path=current.image_path,
            crs=current.crs,
            transform=current.transform,
            metadata={
                **current.metadata,
                "postprocessing_pipeline": pipeline_stats
            }
        )


class EnhancedPostProcessor:
    """
    Pre-configured enhanced post-processing pipeline.
    
    Combines optimal post-processing for geospatial obstacle detection:
    1. Confidence filtering
    2. NMS for overlapping detections
    3. Morphological cleanup
    4. Noise removal
    5. Shape refinement
    """
    
    # Default configurations per object type
    DEFAULT_CONFIGS = {
        "tree": {
            "confidence_threshold": 0.35,
            "min_area": 25,
            "max_area": 50000,
            "nms_iou_threshold": 0.45,
            "morphology_kernel": 3,
            "simplify_epsilon": 1.5
        },
        "building": {
            "confidence_threshold": 0.40,
            "min_area": 100,
            "max_area": 200000,
            "nms_iou_threshold": 0.50,
            "morphology_kernel": 5,
            "simplify_epsilon": 2.0
        },
        "vehicle": {
            "confidence_threshold": 0.45,
            "min_area": 20,
            "max_area": 5000,
            "nms_iou_threshold": 0.40,
            "morphology_kernel": 3,
            "simplify_epsilon": 1.0
        },
        "obstacle": {
            "confidence_threshold": 0.30,
            "min_area": 10,
            "max_area": 100000,
            "nms_iou_threshold": 0.45,
            "morphology_kernel": 3,
            "simplify_epsilon": 1.5
        },
        "default": {
            "confidence_threshold": 0.35,
            "min_area": 25,
            "max_area": 100000,
            "nms_iou_threshold": 0.45,
            "morphology_kernel": 3,
            "simplify_epsilon": 1.5
        }
    }
    
    def __init__(
        self,
        object_type: str = "default",
        custom_config: Optional[Dict[str, Any]] = None,
        enable_nms: bool = True,
        enable_morphology: bool = True,
        enable_refinement: bool = True,
        use_class_aware_nms: bool = False
    ):
        self.object_type = object_type
        self.config = {
            **self.DEFAULT_CONFIGS.get(object_type, self.DEFAULT_CONFIGS["default"]),
            **(custom_config or {})
        }
        self.enable_nms = enable_nms
        self.enable_morphology = enable_morphology
        self.enable_refinement = enable_refinement
        self.use_class_aware_nms = use_class_aware_nms
        
        self._pipeline = self._build_pipeline()
    
    def _build_pipeline(self) -> PostProcessingPipeline:
        """Build the post-processing pipeline."""
        
        pipeline = PostProcessingPipeline(name=f"enhanced_{self.object_type}")
        
        # 1. Confidence filter
        pipeline.add(ConfidenceFilter(
            min_confidence=self.config["confidence_threshold"]
        ))
        
        # 2. Area filter
        pipeline.add(AreaFilter(
            min_area=self.config["min_area"],
            max_area=self.config["max_area"]
        ))
        
        # 3. NMS
        if self.enable_nms:
            if self.use_class_aware_nms:
                pipeline.add(ClassAwareNMSProcessor(
                    iou_threshold=self.config["nms_iou_threshold"]
                ))
            else:
                pipeline.add(SoftNMSProcessor(
                    iou_threshold=self.config["nms_iou_threshold"],
                    sigma=0.5
                ))
        
        # 4. Morphological cleanup
        if self.enable_morphology:
            pipeline.add(MorphologyProcessor(
                operations=["close", "open"],
                kernel_size=self.config["morphology_kernel"],
                iterations=1
            ))
            
            pipeline.add(HoleFillProcessor(
                min_hole_area=10
            ))
            
            pipeline.add(NoiseRemovalProcessor(
                min_component_area=self.config["min_area"]
            ))
        
        # 5. Shape refinement
        if self.enable_refinement:
            pipeline.add(ShapeRefinementProcessor(
                simplify_epsilon=self.config["simplify_epsilon"],
                smooth_kernel_size=0,  # No smoothing by default
                use_convex_hull=False
            ))
        
        return pipeline
    
    def process(self, result: DetectionResult) -> DetectionResult:
        """Process detection result through the pipeline."""
        return self._pipeline.process(result)
    
    def get_pipeline(self) -> PostProcessingPipeline:
        """Get the underlying pipeline for customization."""
        return self._pipeline
    
    @classmethod
    def for_trees(cls, **kwargs) -> "EnhancedPostProcessor":
        """Create processor optimized for tree detection."""
        return cls(object_type="tree", **kwargs)
    
    @classmethod
    def for_buildings(cls, **kwargs) -> "EnhancedPostProcessor":
        """Create processor optimized for building detection."""
        return cls(object_type="building", **kwargs)
    
    @classmethod
    def for_vehicles(cls, **kwargs) -> "EnhancedPostProcessor":
        """Create processor optimized for vehicle detection."""
        return cls(object_type="vehicle", **kwargs)
    
    @classmethod
    def for_obstacles(cls, **kwargs) -> "EnhancedPostProcessor":
        """Create processor optimized for general obstacle detection."""
        return cls(object_type="obstacle", **kwargs)


class PostProcessorRegistry:
    """
    Registry for available post-processor types.
    
    Allows creating processors by name for configuration-driven pipelines.
    """
    
    _registry: Dict[str, Type[PostProcessor]] = {}
    
    @classmethod
    def register(cls, name: str, processor_class: Type[PostProcessor]):
        """Register a processor class."""
        cls._registry[name] = processor_class
    
    @classmethod
    def create(cls, name: str, **kwargs) -> PostProcessor:
        """Create a processor instance by name."""
        if name not in cls._registry:
            raise ValueError(f"Unknown processor: {name}")
        return cls._registry[name](**kwargs)
    
    @classmethod
    def list_available(cls) -> List[str]:
        """List available processor names."""
        return list(cls._registry.keys())
    
    @classmethod
    def from_config(
        cls, 
        config: List[Dict[str, Any]]
    ) -> PostProcessingPipeline:
        """
        Create a pipeline from configuration.
        
        Config format:
        [
            {"name": "confidence_filter", "min_confidence": 0.35},
            {"name": "nms", "iou_threshold": 0.45},
            ...
        ]
        """
        pipeline = PostProcessingPipeline()
        
        for item in config:
            name = item.pop("name")
            processor = cls.create(name, **item)
            pipeline.add(processor)
        
        return pipeline


# Register all built-in processors
def _register_default_processors():
    """Register all built-in processors."""
    
    PostProcessorRegistry.register("confidence_filter", ConfidenceFilter)
    PostProcessorRegistry.register("area_filter", AreaFilter)
    PostProcessorRegistry.register("aspect_ratio_filter", AspectRatioFilter)
    PostProcessorRegistry.register("label_filter", LabelFilter)
    PostProcessorRegistry.register("composite_filter", CompositeFilter)
    
    PostProcessorRegistry.register("nms", NMSProcessor)
    PostProcessorRegistry.register("soft_nms", SoftNMSProcessor)
    PostProcessorRegistry.register("class_aware_nms", ClassAwareNMSProcessor)
    
    PostProcessorRegistry.register("morphology", MorphologyProcessor)
    PostProcessorRegistry.register("hole_fill", HoleFillProcessor)
    PostProcessorRegistry.register("noise_removal", NoiseRemovalProcessor)
    
    PostProcessorRegistry.register("shape_refinement", ShapeRefinementProcessor)
    PostProcessorRegistry.register("boundary_refinement", BoundaryRefinementProcessor)


# Auto-register on import
_register_default_processors()
