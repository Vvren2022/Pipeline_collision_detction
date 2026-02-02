# -*- coding: utf-8 -*-
"""
Strategy Registration Helper

Provides convenient functions to register all strategies with the ModelRegistry.
"""

import logging
from typing import Optional, Dict, Any

from ..base import ModelRegistry, DetectionStrategy

logger = logging.getLogger(__name__)


def register_all_strategies(
    registry: Optional[ModelRegistry] = None,
    load_models: bool = False
) -> ModelRegistry:
    """
    Register all available detection strategies.
    
    Args:
        registry: Optional existing registry. Creates new if None.
        load_models: If True, load models immediately (slow but ready to use).
        
    Returns:
        ModelRegistry with all strategies registered
    """
    if registry is None:
        registry = ModelRegistry()
    
    # Import strategies
    from .samgeo_strategy import SAMGeoStrategy
    from .yolo_strategy import YOLOStrategy
    from .langsam_strategy import LangSAMStrategy
    from .sahi_strategy import SAHIStrategy
    from .ensemble_strategy import EnsembleStrategy
    
    # Register each strategy
    strategies = [
        ("samgeo", SAMGeoStrategy(), True),   # (name, instance, set_default)
        ("yolo", YOLOStrategy(), False),
        ("langsam", LangSAMStrategy(), False),
        ("sahi", SAHIStrategy(), False),
        ("ensemble", EnsembleStrategy(), False),
    ]
    
    for name, strategy, is_default in strategies:
        try:
            registry.register(name, strategy, set_default=is_default)
            logger.info(f"Registered: {name}")
            
            if load_models:
                strategy.load_model()
                logger.info(f"  Loaded: {name}")
                
        except Exception as e:
            logger.warning(f"Could not register {name}: {e}")
    
    return registry


def get_strategy(
    name: str,
    registry: Optional[ModelRegistry] = None,
    auto_load: bool = True,
    **config_overrides
) -> DetectionStrategy:
    """
    Get a strategy by name, creating if necessary.
    
    Args:
        name: Strategy name ('samgeo', 'yolo', 'langsam', 'sahi', 'ensemble')
        registry: Optional registry. Uses global if None.
        auto_load: If True, load model if not already loaded.
        **config_overrides: Override default configuration
        
    Returns:
        DetectionStrategy instance
    """
    if registry is None:
        registry = ModelRegistry()
    
    # Check if already registered
    if name in registry:
        strategy = registry.get(name)
    else:
        # Create new strategy
        strategy = _create_strategy(name, **config_overrides)
        registry.register(name, strategy)
    
    # Load if requested
    if auto_load and not strategy.is_loaded:
        strategy.load_model()
    
    return strategy


def _create_strategy(name: str, **config) -> DetectionStrategy:
    """Create a strategy instance by name."""
    
    if name == "samgeo":
        from .samgeo_strategy import SAMGeoStrategy
        from ..config import SAMGeoConfig
        
        samgeo_config = SAMGeoConfig(**config) if config else None
        return SAMGeoStrategy(config=samgeo_config)
    
    elif name == "yolo":
        from .yolo_strategy import YOLOStrategy
        from ..config import YOLOConfig
        
        yolo_config = YOLOConfig(**config) if config else None
        return YOLOStrategy(config=yolo_config)
    
    elif name == "langsam":
        from .langsam_strategy import LangSAMStrategy
        from ..config import LangSAMConfig
        
        langsam_config = LangSAMConfig(**config) if config else None
        return LangSAMStrategy(config=langsam_config)
    
    elif name == "sahi":
        from .sahi_strategy import SAHIStrategy
        from ..config import SAHIConfig
        
        sahi_config = SAHIConfig(**config) if config else None
        return SAHIStrategy(config=sahi_config)
    
    elif name == "ensemble":
        from .ensemble_strategy import EnsembleStrategy
        from ..config import EnsembleConfig
        
        ensemble_config = EnsembleConfig(**config) if config else None
        return EnsembleStrategy(config=ensemble_config)
    
    else:
        raise ValueError(
            f"Unknown strategy: {name}. "
            f"Available: samgeo, yolo, langsam, sahi, ensemble"
        )


def get_available_strategies() -> Dict[str, Dict[str, Any]]:
    """
    Get information about available strategies.
    
    Returns:
        Dict with strategy info including description and recommended use cases
    """
    return {
        "samgeo": {
            "name": "SAMGeo",
            "description": "Native geospatial detection with SAM. Best for GeoTIFF input.",
            "best_for": ["tree detection", "building detection", "geospatial analysis"],
            "speed": "medium",
            "accuracy": "high",
            "geo_native": True,
        },
        "yolo": {
            "name": "YOLOv8",
            "description": "Fast object detection. Best for quick scans.",
            "best_for": ["fast inference", "known object classes", "real-time"],
            "speed": "fast",
            "accuracy": "medium-high",
            "geo_native": False,
        },
        "langsam": {
            "name": "LangSAM",
            "description": "Text-prompted segmentation. Legacy support.",
            "best_for": ["text prompts", "backward compatibility"],
            "speed": "slow",
            "accuracy": "high",
            "geo_native": False,
        },
        "sahi": {
            "name": "SAHI",
            "description": "Sliced inference for small object detection.",
            "best_for": ["large images", "small objects", "aerial imagery"],
            "speed": "medium",
            "accuracy": "high for small objects",
            "geo_native": False,
        },
        "ensemble": {
            "name": "Ensemble",
            "description": "Combines multiple strategies for highest accuracy.",
            "best_for": ["production", "highest accuracy", "robustness"],
            "speed": "slow",
            "accuracy": "highest",
            "geo_native": True,  # If SAMGeo is included
        },
    }
