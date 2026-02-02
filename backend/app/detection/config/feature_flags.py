# -*- coding: utf-8 -*-
"""
Feature Flags for Detection Pipeline

Controls switching between old (LangSAM) and new (enhanced) detection pipelines.
Enables gradual rollout and A/B testing.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import os
import logging

logger = logging.getLogger(__name__)


@dataclass
class FeatureFlags:
    """
    Feature flags for controlling detection behavior.
    
    Enables gradual migration from old to new pipeline with fallback support.
    """
    
    # Pipeline selection
    use_enhanced_pipeline: bool = True  # Use new Strategy Pattern architecture
    use_legacy_langsam: bool = False    # Force legacy LangSAM (deprecated)
    
    # Strategy defaults
    default_strategy: str = "samgeo"    # Default: samgeo, yolo, langsam, ensemble
    fallback_strategy: str = "langsam"  # Fallback if default fails
    enable_fallback: bool = True        # Auto-fallback on error
    
    # A/B Testing
    enable_ab_testing: bool = True      # Enable A/B test endpoints
    ab_test_sample_rate: float = 0.1    # 10% of requests for A/B testing
    
    # Post-processing
    enable_postprocessing: bool = True
    enable_nms: bool = True
    enable_morphology: bool = True
    enable_confidence_filter: bool = True
    
    # Enhanced features
    enable_adaptive_thresholds: bool = True   # Per-object-type thresholds
    enable_adaptive_buffer: bool = True       # Size-based buffer calculation
    enable_tiled_inference: bool = True       # SAHI-style tiled processing
    enable_ensemble: bool = True              # Multi-model ensemble
    
    # Geospatial features
    enable_geo_output: bool = True      # Native GeoJSON with CRS
    preserve_crs: bool = True           # Preserve coordinate reference system
    
    # Performance
    enable_model_cache: bool = True     # Cache loaded models
    enable_parallel_ensemble: bool = True  # Parallel strategy execution
    
    # Logging and monitoring
    enable_metrics: bool = True         # Track detection metrics
    enable_timing: bool = True          # Track inference times
    log_level: str = "INFO"
    
    @classmethod
    def from_env(cls) -> "FeatureFlags":
        """Load feature flags from environment variables."""
        
        def str_to_bool(value: str) -> bool:
            return value.lower() in ("true", "1", "yes", "on")
        
        return cls(
            use_enhanced_pipeline=str_to_bool(os.environ.get("DETECTION_ENHANCED_PIPELINE", "true")),
            use_legacy_langsam=str_to_bool(os.environ.get("DETECTION_LEGACY_LANGSAM", "false")),
            default_strategy=os.environ.get("DETECTION_DEFAULT_STRATEGY", "samgeo"),
            fallback_strategy=os.environ.get("DETECTION_FALLBACK_STRATEGY", "langsam"),
            enable_fallback=str_to_bool(os.environ.get("DETECTION_ENABLE_FALLBACK", "true")),
            enable_ab_testing=str_to_bool(os.environ.get("DETECTION_AB_TESTING", "true")),
            ab_test_sample_rate=float(os.environ.get("DETECTION_AB_SAMPLE_RATE", "0.1")),
            enable_postprocessing=str_to_bool(os.environ.get("DETECTION_POSTPROCESSING", "true")),
            enable_nms=str_to_bool(os.environ.get("DETECTION_NMS", "true")),
            enable_morphology=str_to_bool(os.environ.get("DETECTION_MORPHOLOGY", "true")),
            enable_adaptive_thresholds=str_to_bool(os.environ.get("DETECTION_ADAPTIVE_THRESHOLDS", "true")),
            enable_adaptive_buffer=str_to_bool(os.environ.get("DETECTION_ADAPTIVE_BUFFER", "true")),
            enable_tiled_inference=str_to_bool(os.environ.get("DETECTION_TILED", "true")),
            enable_ensemble=str_to_bool(os.environ.get("DETECTION_ENSEMBLE", "true")),
            enable_geo_output=str_to_bool(os.environ.get("DETECTION_GEO_OUTPUT", "true")),
            enable_model_cache=str_to_bool(os.environ.get("DETECTION_MODEL_CACHE", "true")),
            enable_metrics=str_to_bool(os.environ.get("DETECTION_METRICS", "true")),
            log_level=os.environ.get("DETECTION_LOG_LEVEL", "INFO"),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "use_enhanced_pipeline": self.use_enhanced_pipeline,
            "use_legacy_langsam": self.use_legacy_langsam,
            "default_strategy": self.default_strategy,
            "fallback_strategy": self.fallback_strategy,
            "enable_fallback": self.enable_fallback,
            "enable_ab_testing": self.enable_ab_testing,
            "ab_test_sample_rate": self.ab_test_sample_rate,
            "enable_postprocessing": self.enable_postprocessing,
            "enable_nms": self.enable_nms,
            "enable_morphology": self.enable_morphology,
            "enable_adaptive_thresholds": self.enable_adaptive_thresholds,
            "enable_adaptive_buffer": self.enable_adaptive_buffer,
            "enable_tiled_inference": self.enable_tiled_inference,
            "enable_ensemble": self.enable_ensemble,
            "enable_geo_output": self.enable_geo_output,
            "enable_model_cache": self.enable_model_cache,
            "enable_metrics": self.enable_metrics,
        }
    
    def get_effective_strategy(self) -> str:
        """Get the effective strategy based on flags."""
        if self.use_legacy_langsam:
            logger.warning("Using legacy LangSAM pipeline (deprecated)")
            return "langsam"
        
        if not self.use_enhanced_pipeline:
            return "langsam"
        
        return self.default_strategy
    
    def should_run_ab_test(self) -> bool:
        """Determine if request should be A/B tested."""
        if not self.enable_ab_testing:
            return False
        
        import random
        return random.random() < self.ab_test_sample_rate


# Global feature flags instance
_feature_flags: Optional[FeatureFlags] = None


def get_feature_flags() -> FeatureFlags:
    """Get global feature flags instance."""
    global _feature_flags
    if _feature_flags is None:
        _feature_flags = FeatureFlags.from_env()
    return _feature_flags


def set_feature_flags(flags: FeatureFlags) -> None:
    """Set global feature flags."""
    global _feature_flags
    _feature_flags = flags
    logger.info(f"Feature flags updated: {flags.to_dict()}")


def reset_feature_flags() -> None:
    """Reset feature flags to defaults."""
    global _feature_flags
    _feature_flags = None
